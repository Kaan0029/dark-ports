"""Qualitative comparison on one test pass: AIS vs detectors at their val-chosen thresholds."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import rasterio

from portsar.label.eval_vs_ais import xy_to_rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--det", nargs="+", required=True)
    ap.add_argument("--window", nargs=4, type=int, default=[400, 900, 900, 1500], help="r0 r1 c0 c1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with rasterio.open(a.chip) as ds:
        vv = ds.read(1).astype(float) / 100.0
        tr = ds.transform
    pid = a.chip.rsplit("/", 1)[-1][:-4]
    thr = pd.read_csv(a.thresholds).drop_duplicates("detector").set_index("detector").thr_from_val
    lab = pd.read_parquet(a.labels)
    lab = lab[(lab.pass_id == pid) & (lab.length >= 50)]
    r0, r1, c0, c1 = a.window
    n = len(a.det)
    fig, ax = plt.subplots(1, n, figsize=(5.2 * n, 5))
    for k, spec in enumerate(a.det):
        name, rest = spec.split("=", 1)
        path, _, scol = rest.partition(":")
        d = pd.read_parquet(path)
        d = d[(d.pass_id == pid) & (d[scol or "score"] >= thr[name])]
        ax[k].imshow(vv[r0:r1, c0:c1], cmap="gray", vmin=-25, vmax=5)
        rr, cc = xy_to_rc(lab.x, lab.y, tr)
        ax[k].scatter(cc - c0, rr - r0, s=40, facecolors="none", edgecolors="#ffb000", lw=1.2, label="AIS ≥50 m")
        rr, cc = xy_to_rc(d.x, d.y, tr)
        ax[k].scatter(cc - c0, rr - r0, s=10, c="#00e0ff", marker="x", label="detection")
        ax[k].set_xlim(0, c1 - c0)
        ax[k].set_ylim(r1 - r0, 0)
        ax[k].set_title(f"{name} (thr {thr[name]:.3g})", fontsize=10)
        ax[k].set_xticks([])
        ax[k].set_yticks([])
    ax[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Test pass {pid} — VV dB, LA/LB terminals", fontsize=11)
    plt.tight_layout()
    plt.savefig(a.out, dpi=90)


if __name__ == "__main__":
    main()
