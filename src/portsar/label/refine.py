"""Label-noise step (i): match AIS labels (labels v2) to bright SAR blobs, per pass.

Blobs are candidate returns, not detections. Phase 1 (with --teacher): teacher peaks with score >=
TEACHER_MIN_SCORE inside berth zones (CFAR matched only 22-43 % of >=100 m berthed AIS ships in the LA/LB
sanity check, memos/phase1_notes.md), CFAR blobs in nearshore/open zones. Without --teacher: CFAR only. One-to-one Hungarian assignment with cost

    cost = d / GATE + LEN_W * |log(len_blob / len_ais)|        (length term only if both >= MIN_LEN_CMP)

subject to d <= GATE_M (GATE_MOVING_M for AIS SOG > 1 kn, whose position carries the Doppler model's
error) and, when lengths are comparable, len ratio within [1/MAX_LEN_RATIO, MAX_LEN_RATIO].

Outputs
- labels with `match` in {matched, ais_only} and, if matched, blob_row/blob_col/blob_len_m/match_d_m;
- unmatched blobs (`<out>_blobs_unmatched.parquet`): bright returns no AIS explains — non-AIS vessels,
  or clutter. Training masks them out of the loss (unknown), it does not call them background.
Noise rates on the verified subset are computed later (portsar.label.verify_score).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

RES = 10.0
GATE_M = 150.0
GATE_MOVING_M = 250.0
LEN_W = 0.5
MIN_LEN_CMP = 30.0
MAX_LEN_RATIO = 3.0
BIG = 1e9
TEACHER_MIN_SCORE = 0.15  # permissive: below the Phase 0 val-F1 threshold of nsA (0.255)
BERTH, NEARSHORE, OPEN = 1, 2, 3


def combine_blobs(cfar: pd.DataFrame, teacher: pd.DataFrame | None, zones) -> pd.DataFrame:
    """CFAR blobs outside berths + teacher peaks inside berths (zone looked up on the zones raster)."""
    c = cfar[cfar.zone.isin([NEARSHORE, OPEN])].assign(src="cfar")
    if teacher is None:
        return cfar.assign(src="cfar")
    t = teacher[teacher.score >= TEACHER_MIN_SCORE].copy()
    t["zone"] = zones[t.row.to_numpy(int), t.col.to_numpy(int)]
    t = t[t.zone == BERTH].assign(src="teacher")
    cols = ["pass_id", "row", "col", "length_m", "zone", "src"]
    return pd.concat([c[cols], t[cols]], ignore_index=True)


def match_pass(lab: pd.DataFrame, blobs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lab = lab.copy()
    lab["match"] = "ais_only"
    for c in ("blob_row", "blob_col", "blob_len_m", "match_d_m"):
        lab[c] = np.nan
    if lab.empty or blobs.empty:
        return lab, blobs.copy()
    lr, lc = lab.row.to_numpy(float), lab.col.to_numpy(float)
    br, bc = blobs.row.to_numpy(float), blobs.col.to_numpy(float)
    d = np.hypot(lr[:, None] - br[None], lc[:, None] - bc[None]) * RES
    moving = lab.get("moving", pd.Series(False, index=lab.index)).fillna(False).to_numpy(bool)
    gate = np.where(moving, GATE_MOVING_M, GATE_M)[:, None]
    la = pd.to_numeric(lab.length, errors="coerce").to_numpy(float)[:, None]
    lb = blobs.length_m.to_numpy(float)[None]
    cmp_ = (la >= MIN_LEN_CMP) & (lb >= MIN_LEN_CMP)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_ = np.abs(np.log(lb / la))
    ok = (d <= gate) & ~(cmp_ & (lr_ > np.log(MAX_LEN_RATIO)))
    cost = np.where(ok, d / gate + LEN_W * np.where(cmp_, lr_, 0.0), BIG)
    r, c = linear_sum_assignment(cost)
    keep = cost[r, c] < BIG
    r, c = r[keep], c[keep]
    idx = lab.index[r]
    lab.loc[idx, "match"] = "matched"
    lab.loc[idx, "blob_row"] = br[c]
    lab.loc[idx, "blob_col"] = bc[c]
    lab.loc[idx, "blob_len_m"] = blobs.length_m.to_numpy(float)[c]
    lab.loc[idx, "match_d_m"] = d[r, c]
    un = blobs.drop(blobs.index[c])
    return lab, un


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="labels v2 parquet (one part)")
    ap.add_argument("--blobs", required=True, help="CFAR parquet (same part)")
    ap.add_argument("--teacher", help="teacher detections.parquet (same part); needs --zones")
    ap.add_argument("--zones", help="zones v3 raster of the part (same grid as the chips)")
    ap.add_argument("--out", required=True, help="output labels parquet")
    a = ap.parse_args()
    L = pd.read_parquet(a.labels)
    B = pd.read_parquet(a.blobs)
    if a.teacher:
        import rasterio

        with rasterio.open(a.zones) as ds:
            Z = ds.read(1)
        B = combine_blobs(B, pd.read_parquet(a.teacher), Z)
        print("blobs by source:", B.src.value_counts().to_dict(), flush=True)
    outs, uns = [], []
    for pid, g in L.groupby("pass_id"):
        lab, un = match_pass(g, B[B.pass_id == pid])
        outs.append(lab)
        uns.append(un)
    seen = set(L.pass_id)
    uns.append(B[~B.pass_id.isin(seen)])  # passes with blobs but no AIS labels
    out = pd.concat(outs, ignore_index=True)
    out.to_parquet(a.out, index=False)
    un = pd.concat(uns, ignore_index=True)
    un.to_parquet(a.out.replace(".parquet", "_blobs_unmatched.parquet"), index=False)
    big = pd.to_numeric(out.length, errors="coerce") >= 100
    print(out.groupby(["zone", "match"]).size().unstack(fill_value=0).to_string())
    print(f"matched share, AIS >= 100 m: {(out[big].match == 'matched').mean():.3f}; "
          f"unmatched blobs {len(un)}")
    print("REFINE_DONE", flush=True)


if __name__ == "__main__":
    main()
