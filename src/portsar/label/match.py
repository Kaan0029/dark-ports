"""Match detections to AIS reference vessels (Hungarian assignment with a distance gate)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

MATCH_DIST_M = 200.0  # xView3 used 20 px = 200 m


def match(ref_xy: np.ndarray, det_xy: np.ndarray, max_dist: float = MATCH_DIST_M):
    """Return (ref_idx, det_idx, dist) arrays of accepted one-to-one matches."""
    if len(ref_xy) == 0 or len(det_xy) == 0:
        return np.array([], int), np.array([], int), np.array([])
    d = cdist(ref_xy, det_xy)
    big = 1e9
    cost = np.where(d <= max_dist, d, big)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < big
    return r[ok], c[ok], d[r[ok], c[ok]]


def evaluate(
    ref: pd.DataFrame, det: pd.DataFrame, max_dist: float = MATCH_DIST_M
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annotate ref with `matched`/`det_idx` and det with `matched`/`ref_idx`."""
    ref = ref.copy()
    det = det.copy()
    ref["matched"] = False
    det["matched"] = False
    ref["det_idx"] = -1
    det["ref_idx"] = -1
    ri, di, dist = match(
        ref[["x", "y"]].to_numpy(), det[["x", "y"]].to_numpy(), max_dist
    )
    ref.iloc[ri, ref.columns.get_loc("matched")] = True
    ref.iloc[ri, ref.columns.get_loc("det_idx")] = det.index.to_numpy()[di]
    det.iloc[di, det.columns.get_loc("matched")] = True
    det.iloc[di, det.columns.get_loc("ref_idx")] = ref.index.to_numpy()[ri]
    ref["match_dist"] = np.nan
    ref.iloc[ri, ref.columns.get_loc("match_dist")] = dist
    return ref, det
