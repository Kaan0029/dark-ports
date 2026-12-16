"""Align AIS to a Sentinel-1 sensing time.

Rules:
- For each MMSI, take the last report at or before t and the first report after t.
- If both exist and each is within ±MAX_GAP of t → linear interpolation in projected coordinates.
- Else, if the nearest report is within ±STATIC_GAP and its SOG < STATIC_SOG_KN → vessel is fixed
  at that position.
- Else, if the nearest single report is within ±MAX_GAP → dead-reckon from it using SOG/COG.
- Otherwise the vessel is dropped (position too uncertain).
Static attributes (length, width, type) are the per-MMSI mode over the window; implausible values
are set to NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer

MAX_GAP = pd.Timedelta(minutes=10)
STATIC_GAP = pd.Timedelta(minutes=30)
STATIC_SOG_KN = 0.5
KN_TO_MS = 0.514444


def _mode(s: pd.Series):
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else np.nan


def align(ais: pd.DataFrame, t: pd.Timestamp, epsg: int) -> pd.DataFrame:
    """Return one row per vessel with interpolated UTM x/y at time t."""
    if ais.empty:
        return pd.DataFrame()
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    df = ais.copy()
    df["BaseDateTime"] = pd.to_datetime(df["BaseDateTime"], utc=True)
    # 2024 GeoParquet uses nullable dtypes (pd.NA); make numerics plain float
    for col in ("LAT", "LON", "SOG", "COG", "Heading", "Length", "Width", "VesselType", "Status",
                "A", "B", "C", "D"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df = df[(df.BaseDateTime >= t - STATIC_GAP) & (df.BaseDateTime <= t + STATIC_GAP)]
    if df.empty:
        return pd.DataFrame()
    df["x"], df["y"] = tr.transform(df.LON.values, df.LAT.values)
    df = df.sort_values(["MMSI", "BaseDateTime"])
    out = []
    for mmsi, g in df.groupby("MMSI", sort=False):
        before = g[g.BaseDateTime <= t]
        after = g[g.BaseDateTime > t]
        b = before.iloc[-1] if len(before) else None
        a = after.iloc[0] if len(after) else None
        dtb = (t - b.BaseDateTime) if b is not None else None
        dta = (a.BaseDateTime - t) if a is not None else None
        method = None
        if b is not None and a is not None and dtb <= MAX_GAP and dta <= MAX_GAP:
            span = (a.BaseDateTime - b.BaseDateTime).total_seconds()
            w = 0.0 if span == 0 else dtb.total_seconds() / span
            x = b.x + w * (a.x - b.x)
            y = b.y + w * (a.y - b.y)
            sog = np.nanmean([b.SOG, a.SOG])
            cog = b.COG
            method = "interp"
        else:
            cands = [(dtb, b), (dta, a)]
            cands = [(d, r) for d, r in cands if r is not None]
            d, r = min(cands, key=lambda z: z[0])
            sog, cog = r.SOG, r.COG
            if d <= STATIC_GAP and np.isfinite(sog) and sog < STATIC_SOG_KN:
                x, y, method = r.x, r.y, "static"
            elif d <= MAX_GAP and np.isfinite(sog) and np.isfinite(cog):
                sign = 1.0 if r.BaseDateTime <= t else -1.0
                dist = sign * sog * KN_TO_MS * d.total_seconds()
                x = r.x + dist * np.sin(np.deg2rad(cog))
                y = r.y + dist * np.cos(np.deg2rad(cog))
                method = "deadreckon"
        if method is None:
            continue
        length = _mode(g.Length) if "Length" in g else np.nan
        width = _mode(g.Width) if "Width" in g else np.nan
        if not (5 <= (length if np.isfinite(length) else 0) <= 500):
            length = np.nan
        if not (1 <= (width if np.isfinite(width) else 0) <= 80):
            width = np.nan
        out.append(
            {
                "MMSI": mmsi,
                "x": x,
                "y": y,
                "sog": sog,
                "cog": cog,
                "heading": _mode(g.Heading) if "Heading" in g else np.nan,
                "length": length,
                "width": width,
                "vessel_type": _mode(g.VesselType) if "VesselType" in g else np.nan,
                "status": _mode(g.Status) if "Status" in g else np.nan,
                "transceiver": _mode(g.TransceiverClass)
                if "TransceiverClass" in g
                else np.nan,
                "method": method,
                **{k: _mode(g[k]) for k in ("A", "B", "C", "D") if k in g},
            }
        )
    return pd.DataFrame(out)


def vessel_category(vtype) -> str:
    """AIS ship-type code → coarse class (ITU-R M.1371 + USCG extended codes 1001–1025)."""
    try:
        v = int(vtype)
    except (TypeError, ValueError):
        return "unknown"
    if 70 <= v <= 79 or v in (1003, 1004, 1016):
        return "cargo"
    if 80 <= v <= 89 or v in (1017, 1024):
        return "tanker"
    if 60 <= v <= 69 or v == 1012:
        return "passenger"
    if v in (30, 1001, 1002):
        return "fishing"
    if v in (31, 32, 52, 1023, 1025):
        return "tug"
    if v in (36, 37, 1019):
        return "pleasure"
    return "other"
