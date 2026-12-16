"""Off-the-shelf xView3 1st-place ensemble (Khvedchenya/BloodAxe; traced TorchScript release asset
`traced_ensemble.jit` = 12-model ensemble with sigmoid + left-right flip TTA baked in) on PortSAR chips.

The original repo (2021) does not import with current timm/toolbelt, so the small amount of glue is
re-implemented here, following the repo's logic exactly:
- inputs [vh, vv] dB, SigmoidNormalization(midpoint=-20, temperature=0.18) (from checkpoint config);
- overlapping tiles merged with pyramid weights at output stride 2;
- CenterNet heatmap NMS (3×3 max-pool), top-K, sub-pixel offsets, length = exp(relu(x)) - 1 px × 10 m.
Our only deviation: NaN (swath edge) pixels are set to 0 after normalization.

Variant --sigma0: subtract 10·log10(1/cos θ) (θ = --inc-deg) to approximate sigma0 from RTC gamma0.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

NODATA = -32768
STRIDE = 2
K_OBJ = "CENTERNET_OUTPUT_OBJECTNESS_MAP"
K_VES = "CENTERNET_OUTPUT_VESSEL_MAP"
K_FSH = "CENTERNET_OUTPUT_FISHING_MAP"
K_SIZE = "CENTERNET_OUTPUT_SIZE"
K_OFF = "CENTERNET_OUTPUT_OFFSET"


def load_chip(path: Path):
    with rasterio.open(path) as ds:
        a = ds.read().astype(np.float32)
        tr = ds.transform
    a[a == NODATA] = np.nan
    a /= 100.0
    return a[0], a[1], tr  # vv, vh (dB), affine


def sigmoid_norm(x: np.ndarray, midpoint: float = -20.0, temperature: float = 0.18) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(x - midpoint) * temperature))


def tile_starts(n: int, tile: int, step: int) -> list[int]:
    if n <= tile:
        return [0]
    s = list(range(0, n - tile, step))
    s.append(n - tile)
    return sorted(set(s))


def pyramid_weight(size: int) -> torch.Tensor:
    r = torch.arange(size, dtype=torch.float32)
    d = torch.minimum(r, size - 1 - r) + 1
    w = torch.minimum(d[:, None], d[None, :])
    return w / w.max()


@torch.no_grad()
def tiled_predict(
    model, img: np.ndarray, tile: int, step: int, dev: str = "cuda"
) -> dict[str, torch.Tensor]:
    """img: H×W×C float32 normalized. Returns maps at stride 2 on CPU, shape [C, H/2, W/2]."""
    h, w, _ = img.shape
    ph, pw = max(h, tile), max(w, tile)
    ph, pw = int(np.ceil(ph / 32) * 32), int(np.ceil(pw / 32) * 32)
    x = np.zeros((ph, pw, img.shape[2]), np.float32)
    x[:h, :w] = img
    xt = torch.from_numpy(x).permute(2, 0, 1)[None]
    oh, ow = ph // STRIDE, pw // STRIDE
    to = tile // STRIDE
    wt = pyramid_weight(to)
    acc: dict[str, torch.Tensor] = {}
    norm = torch.zeros(oh, ow)
    for r0 in tile_starts(ph, tile, step):
        for c0 in tile_starts(pw, tile, step):
            t = xt[:, :, r0 : r0 + tile, c0 : c0 + tile].to(dev)
            out = model(t)  # fp32: benchmarked faster than autocast for this traced model
            ro, co = r0 // STRIDE, c0 // STRIDE
            for k, v in out.items():
                v = v.float().cpu()[0]
                if k not in acc:
                    acc[k] = torch.zeros(v.shape[0], oh, ow)
                acc[k][:, ro : ro + to, co : co + to] += v * wt
            norm[ro : ro + to, co : co + to] += wt
    return {k: v / norm.clamp_min(1e-6) for k, v in acc.items()}


def decode(maps: dict[str, torch.Tensor], max_objects: int = 2048) -> pd.DataFrame:
    obj = torch.nan_to_num(maps[K_OBJ][None], nan=0.0)
    hmax = F.max_pool2d(obj, 3, stride=1, padding=1)
    obj = obj * (hmax == obj).float()
    _, _, hh, ww = obj.shape
    k = min(max_objects, hh * ww)
    scores, inds = torch.topk(obj.view(-1), k)
    ys = torch.div(inds, ww, rounding_mode="trunc").float()
    xs = (inds % ww).float()

    def gather(m):
        return m.reshape(m.shape[0], -1)[:, inds]

    if K_OFF in maps:
        off = gather(maps[K_OFF])
        xs, ys = xs + off[0], ys + off[1]
    else:
        xs, ys = xs + 0.5, ys + 0.5
    length_px = torch.exp(F.relu(gather(maps[K_SIZE])[0])) - 1
    return pd.DataFrame(
        {
            "col": (xs * STRIDE).numpy(),
            "row": (ys * STRIDE).numpy(),
            "score": scores.numpy(),
            "is_vessel_p": gather(maps[K_VES]).max(0).values.numpy(),
            "is_fishing_p": gather(maps[K_FSH]).max(0).values.numpy(),
            "length_m": (length_px * 10.0).numpy(),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jit", required=True)
    ap.add_argument("--chipdir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sigma0", action="store_true")
    ap.add_argument("--inc-deg", type=float, default=37.0)
    ap.add_argument("--tile", type=int, default=2048)  # traced with 2048 (fixed)
    ap.add_argument("--step", type=int, default=1536)
    ap.add_argument("--min-score", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--only", nargs="*", default=None, help="pass_ids to process")
    ap.add_argument("--follow", default=None, help="chip log; keep polling for new chips until it says CHIP_DONE")
    a = ap.parse_args()
    # Legacy traced model: the profiling executor makes the first calls take minutes each.
    dev = a.device if a.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    if dev == "cuda":  # the legacy executor's graph fuser does not support MPS
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_set_profiling_mode(False)
        torch.backends.cudnn.benchmark = True
    model = torch.jit.load(a.jit, map_location=dev).eval()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    offset_db = 10 * np.log10(1 / np.cos(np.deg2rad(a.inc_deg))) if a.sigma0 else 0.0
    while True:
        done_flag = a.follow is not None and "CHIP_DONE" in Path(a.follow).read_text()
        paths = sorted(p for p in Path(a.chipdir).glob("*.tif") if not p.name.endswith(".tmp.tif"))
        if a.only:
            paths = [p for p in paths if p.stem in set(a.only)]
        if a.limit:
            paths = paths[: a.limit]
        todo = [p for p in paths if not (out / f"{p.stem}.parquet").exists()]
        for p in todo:
            f = out / f"{p.stem}.parquet"
            if f.exists():
                continue
            t0 = time.time()
            vv, vh, tr = load_chip(p)
            img = np.dstack([sigmoid_norm(vh - offset_db), sigmoid_norm(vv - offset_db)])
            img = np.nan_to_num(img, nan=0.0).astype(np.float32)
            maps = tiled_predict(model, img, a.tile, a.step, dev)
            df = decode(maps)
            df = df[(df.score >= a.min_score) & (df.row < vv.shape[0]) & (df.col < vv.shape[1])]
            df.insert(0, "pass_id", p.stem)
            df["x"] = tr.c + df.col * tr.a  # centers are continuous pixel coords (corner origin)
            df["y"] = tr.f + df.row * tr.e
            df.to_parquet(f, index=False)
            print(
                json.dumps(
                    {"pass": p.stem, "n": len(df), "n_05": int((df.score >= 0.5).sum()),
                     "sec": round(time.time() - t0, 1),
                     "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                     if dev == "cuda" else None, "device": dev}
                ),
                flush=True,
            )

        if a.follow is None or (done_flag and not todo):
            break
        if not todo:
            time.sleep(60)
    print("XV3_DONE", flush=True)


if __name__ == "__main__":
    main()
