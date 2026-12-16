"""Image-free location-prior baseline (leakage control for detectors trained on the same port).

Density of AIS vessels (>= 25 m, i.e. the training targets) over the TRAIN passes, Gaussian-smoothed
(sigma 3 px), divided by the number of train passes. Local maxima (9x9 NMS) become "detections" with
score = density, emitted identically for every val/test pass. A detector that has only memorised
where ships usually are cannot beat this on per-pass variation.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from portsar.train.nearshore import MIN_TARGET_LEN_M


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = pd.read_parquet(a.labels)
    sp = pd.read_parquet(a.labels.replace(".parquet", "_passes.parquet"))
    with rasterio.open(a.zones) as ds:
        H, W = ds.shape
        tr = ds.transform
    trn = lab[(lab.split == "train") & (lab.length >= MIN_TARGET_LEN_M)]
    n_train = sp[sp.split == "train"].pass_id.nunique()
    dens = np.zeros((H, W), np.float64)
    np.add.at(
        dens,
        (trn.row.clip(0, H - 1).to_numpy(), trn.col.clip(0, W - 1).to_numpy()),
        1.0,
    )
    dens = (
        ndimage.gaussian_filter(dens, 3.0) * (2 * np.pi * 9) / n_train
    )  # ~ P(vessel within ~3 px)
    peak = (dens == ndimage.maximum_filter(dens, 9)) & (dens > 1e-3)
    r, c = np.nonzero(peak)
    base = pd.DataFrame(
        {
            "row": r,
            "col": c,
            "score": dens[r, c],
            "x": tr.c + (c + 0.5) * tr.a,
            "y": tr.f + (r + 0.5) * tr.e,
        }
    )
    ev = sp[sp.split.isin(["val", "test"])].pass_id
    out = pd.concat([base.assign(pass_id=p) for p in ev], ignore_index=True)
    out.to_parquet(a.out, index=False)
    print(f"PRIOR {len(base)} peaks x {len(ev)} passes; train passes {n_train}")


if __name__ == "__main__":
    main()
