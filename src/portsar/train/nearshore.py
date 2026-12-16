"""Near-shore vessel detector trained on AIS point labels (CenterNet-style heatmap + log-length).

Model: segmentation_models_pytorch U-Net (ImageNet encoder), full-resolution output, 2 channels:
heatmap logit and log(1+length_px). Inputs: VV, [VH], orbit direction (+1 asc / -1 desc), valid.

Labels (portsar.train.build_labels): AIS vessels >= MIN_TARGET_LEN_M are heatmap targets; vessels
shorter or of unknown length get an ignore disc (no loss), because many small AIS craft (marinas)
are not resolvable at 10 m and would teach the model to fire on piers.

Augmentation: vertical flip only. Horizontal flip would reverse the east-west layover direction
relative to the orbit channel (see DECISIONS 2026-12-09, layover offset).

Server usage (inside tmux, one GPU):
  python -m portsar.train.nearshore train --labels ... --chipdir ... --zones ... --out ckpt/<run> [--no-vh]
  python -m portsar.train.nearshore infer --ckpt ckpt/<run>/best.pt --chipdir ... --passes-file ... --outdir ...
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

NODATA = -32768
MIN_TARGET_LEN_M = 25.0
SIGMA_PX = 3.0
IGNORE_RADIUS_PX = 5
PIX_M = 10.0


def norm_db(a_int16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = a_int16 != NODATA
    x = np.where(valid, a_int16.astype(np.float32) / 100.0, -30.0)
    x = np.clip((x + 15.0) / 10.0, -3.0, 3.0)
    return x, valid


def make_input(vv: np.ndarray, vh: np.ndarray | None, orbit: float) -> np.ndarray:
    v, valid = norm_db(vv)
    chans = [v]
    if vh is not None:
        h, valid_h = norm_db(vh)
        chans.append(h)
        valid &= valid_h
    chans.append(np.full_like(v, orbit))
    chans.append(valid.astype(np.float32))
    x = np.stack(chans)
    x[:-2] *= valid  # zero out nodata in signal channels
    return x


def render_targets(shape, pts, r0: int, c0: int):
    """Heatmap (Gaussian peaks), ignore mask, and log-length target at peak pixels.

    pts: DataFrame or dict with arrays row, col, length (chip pixel coordinates)."""
    H, W = shape
    hm = np.zeros((H, W), np.float32)
    ign = np.zeros((H, W), bool)
    ll = np.zeros((H, W), np.float32)
    llm = np.zeros((H, W), bool)
    rows = np.asarray(pts["row"], float) - r0
    cols = np.asarray(pts["col"], float) - c0
    lens = np.asarray(pts["length"], float)
    g = np.arange(-12, 13)
    for r, c, L in zip(rows, cols, lens, strict=True):
        if not (-10 <= r < H + 10 and -10 <= c < W + 10):
            continue
        rr = int(r) + g
        cc = int(c) + g
        rr = rr[(rr >= 0) & (rr < H)]
        cc = cc[(cc >= 0) & (cc < W)]
        if not len(rr) or not len(cc):
            continue
        d2 = (rr[:, None] - r) ** 2 + (cc[None, :] - c) ** 2
        sl = np.s_[rr[0] : rr[-1] + 1, cc[0] : cc[-1] + 1]
        if np.isfinite(L) and L >= MIN_TARGET_LEN_M:
            hm[sl] = np.maximum(hm[sl], np.exp(-d2 / (2 * SIGMA_PX**2)))
            ri, ci = int(np.rint(r)), int(np.rint(c))
            if 0 <= ri < H and 0 <= ci < W:
                hm[ri, ci] = 1.0
                ll[ri, ci] = math.log1p(L / PIX_M)
                llm[ri, ci] = True
        else:
            ign[sl] |= d2 <= IGNORE_RADIUS_PX**2
    ign &= hm < 0.5  # a real target nearby wins
    return hm, ign, ll, llm


def make_input_torch(raw: torch.Tensor, orbit: torch.Tensor) -> torch.Tensor:
    """GPU version of make_input for a batch: raw int16 [B, P, H, W], orbit [B] -> [B, P+2, H, W]."""
    valid = (raw != NODATA).all(1, keepdim=True)
    x = torch.where(
        raw != NODATA,
        raw.float() / 100.0,
        torch.full_like(raw, -30, dtype=torch.float32),
    )
    x = ((x + 15.0) / 10.0).clamp(-3.0, 3.0) * valid
    o = orbit.view(-1, 1, 1, 1).float().expand(-1, 1, *raw.shape[2:])
    return torch.cat([x, o, valid.float()], 1)


def focal_loss(
    logit: torch.Tensor, hm: torch.Tensor, ign: torch.Tensor
) -> torch.Tensor:
    p = torch.sigmoid(logit.float()).clamp(1e-4, 1 - 1e-4)
    pos = hm.eq(1).float()
    neg = (1 - pos) * (~ign).float()
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p**2 * (1 - hm) ** 4 * neg
    n = pos.sum().clamp(min=1)
    return -(pos_l.sum() + neg_l.sum()) / n


def pick_device(name: str = "auto") -> torch.device:
    """cuda > mps > cpu unless named. Results are not bit-identical across devices."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ChipBank:
    """All chips of a split preloaded into RAM as int16 (fork-shared with DataLoader workers)."""

    def __init__(self, chipdir: str, pass_ids: list[str], use_vh: bool):
        self.use_vh = use_vh

        def load(pid):
            with rasterio.open(Path(chipdir) / f"{pid}.tif") as ds:
                return pid, ds.read([1, 2] if use_vh else [1])

        with ThreadPoolExecutor(8) as ex:
            self.arr = dict(ex.map(load, pass_ids))


class CropDS(torch.utils.data.Dataset):
    def __init__(
        self, bank, labels, passes, zones, crop, n, berth_frac, seed, train=True
    ):
        self.bank, self.crop, self.n, self.berth_frac, self.train = (
            bank,
            crop,
            n,
            berth_frac,
            train,
        )
        self.pids = list(bank.arr.keys())
        self.orbit = {
            p.pass_id: (1.0 if p.orbit_state == "ascending" else -1.0)
            for p in passes.itertuples()
        }
        self.lab = {
            k: {c: g[c].to_numpy(float) for c in ("row", "col", "length")}
            for k, g in labels.groupby("pass_id")
        }
        br, bc = np.nonzero(zones == 1)
        self.berth = np.stack([br, bc], 1)
        self.seed = seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(
            self.seed * 1_000_003 + i if not self.train else None
        )
        pid = self.pids[rng.integers(len(self.pids))]
        a = self.bank.arr[pid]
        H, W = a.shape[1:]
        C = self.crop
        if rng.random() < self.berth_frac:
            r, c = self.berth[rng.integers(len(self.berth))]
            r0 = int(np.clip(r - rng.integers(C // 4, 3 * C // 4), 0, H - C))
            c0 = int(np.clip(c - rng.integers(C // 4, 3 * C // 4), 0, W - C))
        else:
            r0, c0 = int(rng.integers(0, H - C + 1)), int(rng.integers(0, W - C + 1))
        w = a[:, r0 : r0 + C, c0 : c0 + C]
        lab = self.lab.get(pid)
        if lab is None:
            pts = {"row": [], "col": [], "length": []}
        else:
            k = (
                (lab["row"] >= r0 - 12)
                & (lab["row"] < r0 + C + 12)
                & (lab["col"] >= c0 - 12)
                & (lab["col"] < c0 + C + 12)
            )
            pts = {c: v[k] for c, v in lab.items()}
        hm, ign, ll, llm = render_targets((C, C), pts, r0, c0)
        if (
            self.train and rng.random() < 0.5
        ):  # vertical flip only (see module docstring)
            w, hm, ign, ll, llm = (v[..., ::-1, :] for v in (w, hm, ign, ll, llm))
        out = tuple(
            torch.from_numpy(np.ascontiguousarray(v)) for v in (w, hm, ign, ll, llm)
        )
        return (out[0], torch.tensor(self.orbit[pid])) + out[1:]


def _worker_init(_):
    torch.set_num_threads(1)


def build_model(in_ch: int, encoder: str, pretrained: bool = True):
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=in_ch,
        classes=2,
    )


def train(a) -> None:
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = pd.read_parquet(a.labels)
    passes = pd.read_parquet(a.labels.replace(".parquet", "_passes.parquet"))
    with rasterio.open(a.zones) as ds:
        zones = ds.read(1)
    have = {p.stem for p in Path(a.chipdir).glob("*.tif")}
    tr_ids = [p for p in passes[passes.split == "train"].pass_id if p in have]
    va_ids = [p for p in passes[passes.split == "val"].pass_id if p in have]
    use_vh = not a.no_vh
    t0 = time.time()
    bank_tr = ChipBank(a.chipdir, tr_ids, use_vh)
    bank_va = ChipBank(a.chipdir, va_ids, use_vh)
    print(
        json.dumps(
            {
                "event": "loaded",
                "train": len(tr_ids),
                "val": len(va_ids),
                "sec": round(time.time() - t0),
            }
        ),
        flush=True,
    )
    ds_tr = CropDS(
        bank_tr,
        labels,
        passes,
        zones,
        a.crop,
        a.steps * a.bs,
        a.berth_frac,
        a.seed,
        train=True,
    )
    ds_va = CropDS(
        bank_va, labels, passes, zones, a.crop, 600, a.berth_frac, a.seed, train=False
    )
    dev = pick_device(a.device)
    pin = dev.type == "cuda"
    # fork (Linux default) so workers share the preloaded ChipBank; macOS defaults to spawn,
    # which would copy the whole bank into every worker
    mpctx = "fork" if a.workers > 0 else None
    dl_tr = torch.utils.data.DataLoader(
        ds_tr,
        a.bs,
        num_workers=a.workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=True,
        worker_init_fn=_worker_init,
        multiprocessing_context=mpctx,
    )
    dl_va = torch.utils.data.DataLoader(
        ds_va,
        a.bs,
        num_workers=a.workers,
        pin_memory=pin,
        worker_init_fn=_worker_init,
        multiprocessing_context=mpctx,
    )
    in_ch = (2 if use_vh else 1) + 2
    model = build_model(in_ch, a.encoder).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * a.steps, pct_start=0.05
    )
    start, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(json.dumps({"event": "resumed", "epoch": start}), flush=True)
    (out / "config.json").write_text(
        json.dumps(
            vars(a)
            | {
                "in_ch": in_ch,
                "min_target_len_m": MIN_TARGET_LEN_M,
                "sigma_px": SIGMA_PX,
            },
            indent=1,
        )
    )
    for ep in range(start, a.epochs):
        model.train()
        t0, tl = time.time(), []
        for raw, orb, hm, ign, ll, llm in dl_tr:
            raw, orb, hm, ign, ll, llm = (
                v.to(dev, non_blocking=True) for v in (raw, orb, hm, ign, ll, llm)
            )
            x = make_input_torch(raw, orb)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                y = model(x)
            lf = focal_loss(y[:, 0], hm, ign)
            lr_ = F.l1_loss(y[:, 1].float()[llm], ll[llm]) if llm.any() else y.sum() * 0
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
            for raw, orb, hm, ign, ll, llm in dl_va:
                raw, orb, hm, ign, ll, llm = (
                    v.to(dev, non_blocking=True) for v in (raw, orb, hm, ign, ll, llm)
                )
                x = make_input_torch(raw, orb)
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    y = model(x)
                lf = focal_loss(y[:, 0], hm, ign)
                lr_ = (
                    F.l1_loss(y[:, 1].float()[llm], ll[llm])
                    if llm.any()
                    else torch.zeros((), device=dev)
                )
                vl.append([lf.item(), lr_.item()])
        tl, vl = np.mean(tl, 0), np.mean(vl, 0)
        val = float(vl[0] + 0.5 * vl[1])
        if val < best:
            best = val
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": vars(a) | {"in_ch": in_ch},
                    "epoch": ep,
                },
                out / "best.pt",
            )
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep,
                "best": best,
            },
            out / "last.pt",
        )
        print(
            json.dumps(
                {
                    "epoch": ep,
                    "train_focal": round(tl[0], 4),
                    "train_len": round(tl[1], 4),
                    "val_focal": round(vl[0], 4),
                    "val_len": round(vl[1], 4),
                    "best": round(best, 4),
                    "sec": round(time.time() - t0),
                    "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)
                    if dev.type == "cuda"
                    else None,
                    "device": dev.type,
                }
            ),
            flush=True,
        )
    print("TRAIN_DONE", flush=True)


def _forward(model, x: np.ndarray, dev) -> torch.Tensor:
    """Model output [C, H, W] (float32, on dev) for one input [C, H, W], zero-padded to /32."""
    H, W = x.shape[1:]
    Hp, Wp = math.ceil(H / 32) * 32, math.ceil(W / 32) * 32
    xt = F.pad(torch.from_numpy(x)[None], (0, Wp - W, 0, Hp - H)).to(dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
        return model(xt).float()[0, :, :H, :W]


def predict_maps(model, x: np.ndarray, dev, tile: int = 0, margin: int = 128) -> torch.Tensor:
    """Full-scene output maps; tile > 0 runs overlapping tile x tile windows and keeps each window's
    core (>= margin-31 px trimmed on inner edges) so large scenes fit next to other users' GPU jobs."""
    H, W = x.shape[1:]
    if tile <= 0 or (H <= tile and W <= tile):
        return _forward(model, x, dev)
    step = tile - 2 * margin
    out = None
    for r0 in range(0, H, step):
        for c0 in range(0, W, step):
            r1, c1 = min(r0 + step, H), min(c0 + step, W)
            # window origins on the stride-32 grid of the full scene: the U-Net is not shift-equivariant,
            # and an off-grid origin changed scores by up to 0.3 far from any seam (LA/LB test check)
            wr0, wc0 = max(r0 - margin, 0) // 32 * 32, max(c0 - margin, 0) // 32 * 32
            wr1, wc1 = min(H, wr0 + tile), min(W, wc0 + tile)
            y = _forward(model, np.ascontiguousarray(x[:, wr0:wr1, wc0:wc1]), dev)
            if out is None:
                out = torch.zeros((y.shape[0], H, W), dtype=torch.float32, device=dev)
            out[:, r0:r1, c0:c1] = y[:, r0 - wr0 : r1 - wr0, c0 - wc0 : c1 - wc0]
    return out


@torch.no_grad()
def infer(a) -> None:
    dev = pick_device(a.device)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck["config"]
    use_vh = not cfg["no_vh"]
    model = build_model(cfg["in_ch"], cfg["encoder"], pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    passes = pd.read_parquet(a.passes_file)
    if a.splits:
        passes = passes[passes.split.isin(a.splits.split(","))]
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    for p in passes.itertuples():
        f = Path(a.chipdir) / f"{p.pass_id}.tif"
        if not f.exists():
            missing += 1
            continue
        with rasterio.open(f) as ds:
            arr = ds.read([1, 2] if use_vh else [1])
            tr = ds.transform
        x = make_input(
            arr[0],
            arr[1] if use_vh else None,
            1.0 if p.orbit_state == "ascending" else -1.0,
        )
        y = predict_maps(model, x, dev, a.tile, a.margin)
        hmap = torch.sigmoid(y[0])
        peak = (hmap == F.max_pool2d(hmap[None, None], 9, 1, 4)[0, 0]) & (
            hmap >= a.min_score
        )
        r, c = torch.nonzero(peak, as_tuple=True)
        s = hmap[r, c]
        length = torch.expm1(y[1, r, c].clamp(min=0)) * PIX_M
        r, c, s, length = (v.cpu().numpy() for v in (r, c, s, length))
        rows.append(
            pd.DataFrame(
                {
                    "pass_id": p.pass_id,
                    "row": r,
                    "col": c,
                    "score": s,
                    "length_m": length,
                    "x": tr.c + (c + 0.5) * tr.a,
                    "y": tr.f + (r + 0.5) * tr.e,
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(out / "detections.parquet", index=False)
    print(f"INFER_DONE {len(rows)} passes {len(df)} dets ({missing} without chip)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--labels", required=True)
    t.add_argument("--chipdir", required=True)
    t.add_argument("--zones", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--encoder", default="resnet34")
    t.add_argument("--no-vh", action="store_true")
    t.add_argument("--crop", type=int, default=512)
    t.add_argument("--bs", type=int, default=12)
    t.add_argument("--steps", type=int, default=250, help="steps per epoch")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--berth-frac", type=float, default=0.5)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    i = sub.add_parser("infer")
    i.add_argument("--ckpt", required=True)
    i.add_argument("--chipdir", required=True)
    i.add_argument("--passes-file", required=True)
    i.add_argument("--splits", default="val,test")
    i.add_argument("--outdir", required=True)
    i.add_argument("--min-score", type=float, default=0.05)
    i.add_argument("--tile", type=int, default=0, help="0 = whole scene (Phase 0); else tile size px")
    i.add_argument("--margin", type=int, default=128)
    i.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else infer(a)


if __name__ == "__main__":
    main()
