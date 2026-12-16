"""Two-parameter CFAR ship detector (classical baseline).

For each water pixel x (linear VV intensity), estimate background mean mu and std sigma over a square
ring (outer window B, guard window G, both odd, in pixels), excluding land pixels from the ring.
Detect if (x - mu) / sigma > k. Detected pixels are grouped into 8-connected components; each component
is one detection with centroid, peak, pixel count and a length estimate from second moments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

RES = 10.0


def _box_sum(a: np.ndarray, size: int) -> np.ndarray:
    # uniform_filter returns the mean; multiply back to a sum. mode="constant" → zero padding.
    return ndi.uniform_filter(a, size=size, mode="constant") * (size * size)


def cfar_map(
    vv_lin: np.ndarray,
    water: np.ndarray,
    outer: int = 61,
    guard: int = 21,
) -> np.ndarray:
    """Return the CFAR statistic (x - mu) / sigma; NaN outside water/valid pixels."""
    if outer % 2 == 0 or guard % 2 == 0 or guard >= outer:
        raise ValueError("outer and guard must be odd with guard < outer")
    x = np.where(water & np.isfinite(vv_lin), vv_lin, 0.0).astype(np.float64)
    m = (water & np.isfinite(vv_lin)).astype(np.float64)
    s1 = _box_sum(x, outer) - _box_sum(x, guard)
    s2 = _box_sum(x * x, outer) - _box_sum(x * x, guard)
    n = _box_sum(m, outer) - _box_sum(m, guard)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = s1 / n
        var = np.maximum(s2 / n - mu * mu, 1e-12)
        z = (x - mu) / np.sqrt(var)
    z[(m == 0) | (n < 0.25 * (outer * outer - guard * guard))] = np.nan
    return z.astype(np.float32)


def components(det: np.ndarray, vv_lin: np.ndarray, min_px: int = 2) -> pd.DataFrame:
    lab, n = ndi.label(det, structure=np.ones((3, 3)))
    if n == 0:
        return pd.DataFrame(columns=["row", "col", "n_px", "peak_db", "length_m"])
    idx = np.arange(1, n + 1)
    npx = ndi.sum(det, lab, idx)
    objs = ndi.find_objects(lab)
    rows = []
    for i, (sl, k) in enumerate(zip(objs, npx, strict=True), start=1):
        if k < min_px:
            continue
        rr, cc = np.nonzero(lab[sl] == i)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        w = vv_lin[rr, cc]
        w = np.where(np.isfinite(w), w, 0)
        r0, c0 = np.average(rr, weights=w + 1e-9), np.average(cc, weights=w + 1e-9)
        if len(rr) >= 2:
            cov = np.cov(np.vstack([rr, cc]))
            lam = np.linalg.eigvalsh(cov)[-1]
            length = (
                4.0 * np.sqrt(max(lam, 0.0)) + 1.0
            ) * RES  # ~full extent of a uniform bar
        else:
            length = RES
        rows.append(
            {
                "row": float(r0),
                "col": float(c0),
                "n_px": int(k),
                "peak_db": float(10 * np.log10(max(w.max(), 1e-9))),
                "length_m": float(length),
            }
        )
    return pd.DataFrame(rows)


def detect(
    vv_db: np.ndarray,
    water: np.ndarray,
    k: float = 5.0,
    outer: int = 61,
    guard: int = 21,
    min_px: int = 2,
) -> pd.DataFrame:
    vv_lin = np.power(10.0, vv_db / 10.0)
    z = cfar_map(vv_lin, water, outer, guard)
    det = np.nan_to_num(z, nan=-np.inf) > k
    df = components(det, vv_lin, min_px=min_px)
    if len(df):
        r = np.clip(df.row.round().astype(int), 0, z.shape[0] - 1)
        c = np.clip(df.col.round().astype(int), 0, z.shape[1] - 1)
        df["cfar_z"] = z[r, c]
    return df
