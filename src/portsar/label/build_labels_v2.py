"""PortSAR labels v2 (Phase 1): AIS vessels per Sentinel-1 pass, placed where the radar sees them.

Per pass and vessel (AIS aligned to the pass mid-time with portsar.label.ais_align.align):
1. GPS-antenna offset → hull centre, where the antenna offsets A/B/C/D exist (DMA). The centre is
   (A−B)/2 towards the bow and (D−C)/2 towards starboard from the antenna. US data lack A–D: the
   antenna can sit up to ~L/2 from the centre, recorded as `antenna_corrected = False`.
2. Moving-target azimuth (Doppler) shift (portsar.label.doppler; verified P1-doppler-check) for
   SOG ≥ 0.5 kn: the label is moved to where the ship appears in the image.
3. Orientation: true heading if valid, else COG if SOG ≥ 1 kn, else unknown → oriented box
   (length, width, angle) when length/width/angle are known.
4. Flags: `moving` (SOG > 1 kn; positions less certain, ~100 m residual), `zone` (1 berth,
   2 nearshore, 3 open), vessel category.
Splits: time (train ≤ 2023, val 2024, test 2025-01-01…06-30; holdout ≥ 2025-07-01 skipped) and
port split from configs/phase1/ports.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portsar.label.ais_align import align, vessel_category
from portsar.label.doppler import azimuth_shift
from portsar.label.eval_vs_ais import load_zone, xy_to_rc
from portsar.train.build_labels import HOLDOUT_START


def time_split(t: pd.Timestamp) -> str:
    if t >= HOLDOUT_START:
        return "holdout"
    if t.year <= 2023:
        return "train"
    if t.year == 2024:
        return "val"
    return "test"


def orientation(heading, cog, sog) -> np.ndarray:
    h = np.asarray(heading, float)
    ok = np.isfinite(h) & (h >= 0) & (h < 360)  # 511 = not available
    c = np.asarray(cog, float)
    v = np.asarray(sog, float)
    alt = np.isfinite(c) & (c >= 0) & (c < 360) & np.isfinite(v) & (v >= 1.0)
    return np.where(ok, h, np.where(alt, c, np.nan))


def antenna_to_centre(x, y, ang, A, B, C, D):
    """Shift antenna position to hull centre. Returns x, y, corrected flag."""
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    A, B, C, D = (np.asarray(v, float) for v in (A, B, C, D))
    ok = np.isfinite(ang) & np.isfinite(A) & np.isfinite(B) & np.isfinite(C) & np.isfinite(D)
    ok &= (A + B > 0) & (C + D > 0)
    a = np.deg2rad(np.where(ok, ang, 0.0))
    along = (A - B) / 2.0  # towards bow
    across = (D - C) / 2.0  # towards starboard
    bx, by = np.sin(a), np.cos(a)
    sx, sy = np.cos(a), -np.sin(a)
    x[ok] += (along * bx + across * sx)[ok]
    y[ok] += (along * by + across * sy)[ok]
    return x, y, ok


def label_pass(ais: pd.DataFrame, t: pd.Timestamp, epsg: int, ascending: bool, lat: float,
               inc_deg: float = 37.0) -> pd.DataFrame:
    ref = align(ais, t, epsg)
    if ref.empty:
        return ref
    ang = orientation(ref.heading, ref.cog, ref.sog)
    ref["angle_deg"] = ang
    nan = np.full(len(ref), np.nan)
    x, y, ok = antenna_to_centre(ref.x, ref.y, ang, *(ref[k] if k in ref else nan for k in "ABCD"))
    ref["x_ais"], ref["y_ais"] = ref.x, ref.y
    ref["antenna_corrected"] = ok
    sog = ref.sog.fillna(0).to_numpy()
    cog = ref.cog.fillna(0).to_numpy()
    dx, dy = azimuth_shift(sog, cog, ascending, lat, inc_deg)
    mv = sog >= 0.5
    ref["dx_doppler"], ref["dy_doppler"] = np.where(mv, dx, 0.0), np.where(mv, dy, 0.0)
    ref["x"], ref["y"] = x + ref.dx_doppler, y + ref.dy_doppler
    ref["moving"] = sog > 1.0
    ref["category"] = ref.vessel_type.map(vessel_category)
    return ref


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--port-split", required=True, help="train / val / test / test_geo")
    ap.add_argument("--passes", required=True, help="s1_search passes parquet")
    ap.add_argument("--ais-dir", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--epsg", type=int, required=True)
    ap.add_argument("--lat", type=float, required=True, help="port latitude (track heading)")
    ap.add_argument("--chips", required=True, help="text file of available chip pass_ids")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    passes = pd.read_parquet(a.passes)
    passes = passes[passes.pass_id.isin(set(Path(a.chips).read_text().split()))]
    z, tr = load_zone(a.zones)
    rows, meta = [], []
    for p in passes.itertuples():
        t = p.sensing_start + (p.sensing_end - p.sensing_start) / 2
        sp = time_split(t)
        if sp == "holdout":
            continue
        days = sorted({(t - pd.Timedelta(minutes=30)).strftime("%Y-%m-%d"),
                       (t + pd.Timedelta(minutes=30)).strftime("%Y-%m-%d")})
        # AIS is fetched per pass day (±WINDOW inside it); passes near midnight use the neighbouring day
        # when it happens to exist, else only the pass day (stationary class A reports every <= 3 min)
        if not (Path(a.ais_dir) / f"ais_{t:%Y-%m-%d}.parquet").exists():
            continue
        files = [f for f in (Path(a.ais_dir) / f"ais_{d}.parquet" for d in days) if f.exists()]
        ais = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        ref = label_pass(ais, t, a.epsg, p.orbit_state == "ascending", a.lat)
        meta.append({"port": a.port, "pass_id": p.pass_id, "t": t, "time_split": sp,
                     "port_split": a.port_split, "orbit_state": p.orbit_state, "platform": p.platform,
                     "n_ais": len(ref)})
        if ref.empty:
            continue
        r, c = xy_to_rc(ref.x, ref.y, tr)
        ok = (r >= 0) & (r < z.shape[0]) & (c >= 0) & (c < z.shape[1])
        ref = ref[ok].copy()
        ref["row"], ref["col"] = r[ok], c[ok]
        ref["zone"] = z[ref.row, ref.col]
        ref = ref[ref.zone.isin([1, 2, 3])]
        ref["port"], ref["pass_id"], ref["time_split"], ref["port_split"] = a.port, p.pass_id, sp, a.port_split
        rows.append(ref)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lab = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    lab.to_parquet(out, index=False)
    m = pd.DataFrame(meta)
    m.to_parquet(out.with_name(out.stem + "_passes.parquet"), index=False)
    print(json.dumps({"port": a.port, "n_labels": len(lab),
                      "passes_by_split": m.time_split.value_counts().to_dict() if len(m) else {},
                      "antenna_corrected_frac": float(lab.antenna_corrected.mean()) if len(lab) else None,
                      "moving_frac": float(lab.moving.mean()) if len(lab) else None}))
    print("LABELS_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
