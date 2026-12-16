"""Round-1 teacher: the Phase 0 near-shore recipe (portsar.train.nearshore) trained on many AOI parts.

Differences from Phase 0 (DECISIONS 2026-12-14):
- many parts: train = parts of train ports x train period (<= 2023); val (checkpoint selection) = parts of
  val ports x val period (2024). Test / test_geo ports are refused.
- chips are read lazily as 512 x 512 windows (chips are 512-tiled deflate GeoTIFFs), not preloaded.
- labels v2 targets: positives = AIS vessels >= MIN_TARGET_LEN_M that are not moving and not tows;
  ignore discs (no loss) for short/unknown-length vessels (radius 5 px, as Phase 0), moving vessels
  (SOG > 1 kn; radius MOVING_IGNORE_PX, position residual ~100 m) and tugs reporting >= TOW_LEN_M
  (towboats report the length of the whole tow; radius min(L/2, TOW_IGNORE_MAX_M)).
- part sampling weight ~ sqrt(#train passes), so large ports do not dominate.

Checkpoints are compatible with `python -m portsar.train.nearshore infer`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window

from portsar.train.nearshore import (
    IGNORE_RADIUS_PX,
    MIN_TARGET_LEN_M,
    PIX_M,
    SIGMA_PX,
    build_model,
    focal_loss,
    make_input_torch,
    pick_device,
)

MOVING_IGNORE_PX = 10
TOW_LEN_M = 60.0
TOW_IGNORE_MAX_M = 300.0
NODATA = -32768


def target_table(lab: pd.DataFrame) -> pd.DataFrame:
    """row, col, length, kind (pos | ign) and ignore radius in px for one part's labels."""
    L = pd.to_numeric(lab.length, errors="coerce").to_numpy(float)
    moving = lab.moving.fillna(False).to_numpy(bool)
    tow = (lab.category == "tug").to_numpy(bool) & (L >= TOW_LEN_M)
    pos = np.isfinite(L) & (L >= MIN_TARGET_LEN_M) & ~moving & ~tow
    rad = np.full(len(lab), IGNORE_RADIUS_PX, float)
    rad[moving] = MOVING_IGNORE_PX
    rad[tow] = np.minimum(L[tow] / 2, TOW_IGNORE_MAX_M) / PIX_M
    rad[tow & moving] = np.maximum(rad[tow & moving], MOVING_IGNORE_PX)
    return pd.DataFrame({"pass_id": lab.pass_id.to_numpy(), "row": lab.row.to_numpy(float),
                         "col": lab.col.to_numpy(float), "length": L, "pos": pos, "rad": rad})


def render(shape, t: dict, r0: int, c0: int):
    """Heatmap, ignore mask, log-length target (+mask) for one crop. t: arrays row, col, length, pos, rad."""
    H, W = shape
    hm = np.zeros((H, W), np.float32)
    ign = np.zeros((H, W), bool)
    ll = np.zeros((H, W), np.float32)
    llm = np.zeros((H, W), bool)
    for r, c, L, p, rad in zip(t["row"] - r0, t["col"] - c0, t["length"], t["pos"], t["rad"], strict=True):
        R = 12 if p else math.ceil(rad)
        if not (-R <= r < H + R and -R <= c < W + R):
            continue
        rr = np.arange(max(int(r) - R, 0), min(int(r) + R + 1, H))
        cc = np.arange(max(int(c) - R, 0), min(int(c) + R + 1, W))
        if not len(rr) or not len(cc):
            continue
        d2 = (rr[:, None] - r) ** 2 + (cc[None, :] - c) ** 2
        sl = np.s_[rr[0] : rr[-1] + 1, cc[0] : cc[-1] + 1]
        if p:
            hm[sl] = np.maximum(hm[sl], np.exp(-d2 / (2 * SIGMA_PX**2)))
            ri, ci = int(np.rint(r)), int(np.rint(c))
            if 0 <= ri < H and 0 <= ci < W:
                hm[ri, ci] = 1.0
                ll[ri, ci] = math.log1p(L / PIX_M)
                llm[ri, ci] = True
        else:
            ign[sl] |= d2 <= rad**2
    ign &= hm < 0.5  # a real target nearby wins
    return hm, ign, ll, llm


class Part:
    def __init__(self, key: str, root: Path, time_split: str):
        self.key = key
        self.chipdir = root / "chips" / key
        lab = pd.read_parquet(root / "labels" / f"{key}_labels_v2.parquet")
        ps = pd.read_parquet(root / "labels" / f"{key}_labels_v2_passes.parquet")
        if (ps.port_split.isin(["test", "test_geo"])).any():
            raise ValueError(f"{key}: test port refused for training/selection")
        have = {p.stem for p in self.chipdir.glob("*.tif")}
        ps = ps[(ps.time_split == time_split) & ps.pass_id.isin(have)]
        self.pids = ps.pass_id.tolist()
        self.orbit = {p.pass_id: (1.0 if p.orbit_state == "ascending" else -1.0) for p in ps.itertuples()}
        tt = target_table(lab[lab.pass_id.isin(self.pids)])
        self.t = {k: {c: g[c].to_numpy() for c in ("row", "col", "length", "pos", "rad")}
                  for k, g in tt.groupby("pass_id")}
        self.n_pos = int(tt.pos.sum())
        self.n_ign = int((~tt.pos).sum())
        with rasterio.open(root / "zones" / key / f"{key}_zones_v3.tif") as ds:
            z = ds.read(1)
            self.H, self.W = ds.height, ds.width
        br, bc = np.nonzero(z == 1)
        self.berth = np.stack([br, bc], 1)


class MultiCropDS(torch.utils.data.Dataset):
    def __init__(self, parts: list[Part], crop: int, n: int, berth_frac: float, seed: int, use_vh: bool,
                 train: bool):
        self.parts = [p for p in parts if p.pids]
        w = np.sqrt([len(p.pids) for p in self.parts])
        self.w = w / w.sum()
        self.crop, self.n, self.berth_frac, self.seed, self.train = crop, n, berth_frac, seed, train
        self.bands = [1, 2] if use_vh else [1]
        self._h: dict = {}

    def __len__(self):
        return self.n

    def _read(self, part: Part, pid: str, r0: int, c0: int) -> np.ndarray:
        key = (part.key, pid)
        ds = self._h.get(key)
        if ds is None:
            if len(self._h) > 64:
                for v in self._h.values():
                    v.close()
                self._h.clear()
            ds = self._h[key] = rasterio.open(part.chipdir / f"{pid}.tif")
        return ds.read(self.bands, window=Window(c0, r0, self.crop, self.crop), boundless=True,
                       fill_value=NODATA)

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i if not self.train else None)
        part = self.parts[rng.choice(len(self.parts), p=self.w)]
        pid = part.pids[rng.integers(len(part.pids))]
        H, W, C = part.H, part.W, self.crop
        if len(part.berth) and rng.random() < self.berth_frac:
            r, c = part.berth[rng.integers(len(part.berth))]
            r0 = int(np.clip(r - rng.integers(C // 4, 3 * C // 4), 0, max(H - C, 0)))
            c0 = int(np.clip(c - rng.integers(C // 4, 3 * C // 4), 0, max(W - C, 0)))
        else:
            r0, c0 = int(rng.integers(0, max(H - C, 0) + 1)), int(rng.integers(0, max(W - C, 0) + 1))
        w = self._read(part, pid, r0, c0)
        t = part.t.get(pid)
        if t is None:
            t = {k: np.zeros(0) for k in ("row", "col", "length", "pos", "rad")}
        hm, ign, ll, llm = render((C, C), t, r0, c0)
        if self.train and rng.random() < 0.5:  # vertical flip only (layover direction, DECISIONS 2026-12-09)
            w, hm, ign, ll, llm = (v[..., ::-1, :] for v in (w, hm, ign, ll, llm))
        out = tuple(torch.from_numpy(np.ascontiguousarray(v)) for v in (w, hm, ign, ll, llm))
        return (out[0], torch.tensor(part.orbit[pid])) + out[1:]


def _worker_init(_):
    torch.set_num_threads(1)


def _loss(model, batch, dev):
    raw, orb, hm, ign, ll, llm = (v.to(dev, non_blocking=True) for v in batch)
    x = make_input_torch(raw, orb)
    with torch.autocast(dev.type, dtype=torch.bfloat16):
        y = model(x)
    lf = focal_loss(y[:, 0], hm, ign)
    lr_ = F.l1_loss(y[:, 1].float()[llm], ll[llm]) if llm.any() else y.sum() * 0
    return lf, lr_


def train(a) -> None:
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    root = Path(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = [Part(k, root, "train") for k in a.train_parts.split(",")]
    va = [Part(k, root, "val") for k in a.val_parts.split(",")]
    print(json.dumps({"event": "loaded", "sec": round(time.time() - t0),
                      "train": {p.key: [len(p.pids), p.n_pos, p.n_ign] for p in tr},
                      "val": {p.key: [len(p.pids), p.n_pos, p.n_ign] for p in va}}), flush=True)
    use_vh = not a.no_vh
    ds_tr = MultiCropDS(tr, a.crop, a.steps * a.bs, a.berth_frac, a.seed, use_vh, train=True)
    ds_va = MultiCropDS(va, a.crop, a.val_crops, a.berth_frac, a.seed, use_vh, train=False)
    dev = pick_device(a.device)
    pin = dev.type == "cuda"
    kw = {"num_workers": a.workers, "pin_memory": pin, "worker_init_fn": _worker_init}
    dl_tr = torch.utils.data.DataLoader(ds_tr, a.bs, drop_last=True, persistent_workers=True, **kw)
    dl_va = torch.utils.data.DataLoader(ds_va, a.bs, **kw)
    in_ch = (2 if use_vh else 1) + 2
    model = build_model(in_ch, a.encoder).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps, pct_start=0.05)
    start, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(json.dumps({"event": "resumed", "epoch": start}), flush=True)
    cfg = vars(a) | {"in_ch": in_ch, "min_target_len_m": MIN_TARGET_LEN_M, "sigma_px": SIGMA_PX,
                     "moving_ignore_px": MOVING_IGNORE_PX, "tow_len_m": TOW_LEN_M,
                     "tow_ignore_max_m": TOW_IGNORE_MAX_M}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    for ep in range(start, a.epochs):
        model.train()
        t1, tl = time.time(), []
        for batch in dl_tr:
            lf, lr_ = _loss(model, batch, dev)
            loss = lf + 0.5 * lr_
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl.append([lf.item(), lr_.item()])
        model.eval()
        vl = []
        with torch.no_grad():
            for batch in dl_va:
                lf, lr_ = _loss(model, batch, dev)
                vl.append([lf.item(), lr_.item()])
        tl, vl = np.mean(tl, 0), np.mean(vl, 0)
        val = float(vl[0] + 0.5 * vl[1])
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": ep}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best}, out / "last.pt")
        print(json.dumps({"epoch": ep, "train_focal": round(tl[0], 4), "train_len": round(tl[1], 4),
                          "val_focal": round(vl[0], 4), "val_len": round(vl[1], 4), "best": round(best, 4),
                          "sec": round(time.time() - t1),
                          "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if dev.type == "cuda" else None}),
              flush=True)
    print("TRAIN_DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data/phase1 (chips/, labels/, zones/)")
    ap.add_argument("--train-parts", required=True, help="comma-separated AOI part keys (train ports)")
    ap.add_argument("--val-parts", required=True, help="comma-separated AOI part keys (val ports)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--no-vh", action="store_true")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=400, help="steps per epoch")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--val-crops", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--berth-frac", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
