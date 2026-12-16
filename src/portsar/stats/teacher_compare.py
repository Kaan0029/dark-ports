"""Compare teacher detectors on held-out ports against AIS (DECISIONS 2026-12-14).

AIS recall is computed on the training-target definition (multiport.target_table: >= 25 m, stationary, not a tow),
by zone and length bin, with the refine matcher (Hungarian, 150 m gate, length-ratio check). Detections left
unmatched after matching against *all* AIS labels of the pass (incl. moving vessels and tows) are counted per pass
by zone: an upper bound on false positives that also contains non-AIS ("dark") vessels.

This is an AIS-referenced proxy, not the verified evaluation: AIS position error, missing AIS and the
matcher's gate all enter. The verified evaluation uses the hand-labelled verification set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from portsar.label.refine import match_pass
from portsar.train.multiport import target_table

ZONE_NAMES = {1: "berth", 2: "nearshore", 3: "open"}
LEN_BINS = [(25, 100, "25-100"), (100, 1e9, ">=100")]


def _zone_at(zpath: Path, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    with rasterio.open(zpath) as ds:
        z = ds.read(1)
    r = np.clip(np.round(row).astype(int), 0, z.shape[0] - 1)
    c = np.clip(np.round(col).astype(int), 0, z.shape[1] - 1)
    return z[r, c]


def compare_part(lab: pd.DataFrame, det: pd.DataFrame, zpath: Path, thr: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-label match table (targets only) and per-detection table with matched flag, for one threshold."""
    t = target_table(lab)
    lab = lab.assign(_pos=t.pos.to_numpy(), _len=t.length.to_numpy())
    det = det[det.score >= thr].copy()
    det["zone"] = _zone_at(zpath, det.row.to_numpy(float), det.col.to_numpy(float)) if len(det) else []
    labs, dets = [], []
    for pid, d in det.groupby("pass_id"):
        g = lab[lab.pass_id == pid]
        m, un = match_pass(g, d)
        labs.append(m[m._pos])
        d = d.assign(matched=~d.index.isin(un.index))
        dets.append(d)
    # passes with AIS but no detection at this threshold: every target is a miss
    seen = set(det.pass_id.unique())
    rest = lab[~lab.pass_id.isin(seen) & lab._pos].assign(match="ais_only")
    labs.append(rest)
    L = pd.concat(labs, ignore_index=True) if labs else lab.iloc[:0]
    D = pd.concat(dets, ignore_index=True) if dets else det.assign(matched=[])
    return L, D


def summarise(L: pd.DataFrame, D: pd.DataFrame, n_pass: int) -> list[dict]:
    rows = []
    for z, zn in ZONE_NAMES.items():
        for lo, hi, bn in LEN_BINS:
            s = L[(L.zone == z) & (L._len >= lo) & (L._len < hi)]
            rows.append({"zone": zn, "len_bin": bn, "n_ais": len(s),
                         "recall": round(float((s.match == "matched").mean()), 4) if len(s) else np.nan})
        u = D[(D.zone == z) & ~D.matched]
        rows.append({"zone": zn, "len_bin": "unmatched_det_per_pass", "n_ais": np.nan,
                     "recall": round(len(u) / max(n_pass, 1), 2)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data/phase1")
    ap.add_argument("--parts", required=True, help="comma-separated part keys")
    ap.add_argument("--runs", required=True, help="comma-separated teacher runs (det/teacher0_<run>)")
    ap.add_argument("--thr", default="0.1,0.15,0.255,0.4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    out = []
    for k in a.parts.split(","):
        lab = pd.read_parquet(root / "labels" / f"{k}_labels_v2.parquet")
        ps_ = pd.read_parquet(root / "labels" / f"{k}_labels_v2_passes.parquet")
        ok = ps_.pass_id[pd.to_datetime(ps_.t, utc=True) < pd.Timestamp("2025-07-01", tz="UTC")]  # holdout guard
        lab = lab[lab.pass_id.isin(set(ok))]
        zpath = root / "zones" / k / f"{k}_zones_v3.tif"
        for run in a.runs.split(","):
            det = pd.read_parquet(root / "det" / f"teacher0_{run}" / k / "detections.parquet")
            common = sorted(set(det.pass_id) & set(lab.pass_id))  # same passes for every run
            for period in ("all", "test"):
                lp = lab[lab.pass_id.isin(common)]
                if period == "test":
                    lp = lp[lp.time_split == "test"]
                ps = set(lp.pass_id)
                dp = det[det.pass_id.isin(ps)]
                for thr in map(float, a.thr.split(",")):
                    L, D = compare_part(lp, dp, zpath, thr)
                    for r in summarise(L, D, len(ps)):
                        out.append({"part": k, "run": run, "period": period, "n_pass": len(ps), "thr": thr, **r})
            print("done", k, run, flush=True)
    df = pd.DataFrame(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[(df.thr == 0.15) & (df.period == "all")].to_string(index=False))


if __name__ == "__main__":
    main()
