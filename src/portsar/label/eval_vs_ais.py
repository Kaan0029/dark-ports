"""Phase 0 evaluation of detectors against AIS at LA/Long Beach.

For each pass: align AIS to sensing mid-time, keep vessels inside the chip's valid water area, assign
zone from the zone raster, match detections (score >= threshold) to AIS vessels within 200 m.
Recall is computed for AIS vessels with known length, by zone × length bin (>=50, >=100, >=150 m).
"AIS-precision" = share of detections (in a zone, with predicted length >= L) matched to any AIS vessel;
it is a lower bound on true precision because non-AIS (dark/small) vessels count as false positives.
95% CIs: bootstrap over passes (scenes), not over vessels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from portsar.label.ais_align import align, vessel_category
from portsar.label.match import evaluate

ZONE_NAMES = {1: "berth", 2: "nearshore", 3: "open"}
LEN_BINS = [50, 100, 150]


def load_zone(path: str):
    with rasterio.open(path) as ds:
        return ds.read(1), ds.transform


def xy_to_rc(x, y, tr):
    c = ((np.asarray(x) - tr.c) / tr.a).astype(int)
    r = ((np.asarray(y) - tr.f) / tr.e).astype(int)
    return r, c


LAND_AIS: list[int] = []  # AIS positions that fall on the land mask (dropped)


def per_pass(passes: pd.DataFrame, ais_dir: Path, det: pd.DataFrame, zones, tr, epsg: int, thr: float):
    refs, dets = [], []
    det = det[det.score >= thr] if "score" in det else det
    for p in passes.itertuples():
        t = p.sensing_start + (p.sensing_end - p.sensing_start) / 2
        days = {(t - pd.Timedelta(minutes=30)).strftime("%Y-%m-%d"), (t + pd.Timedelta(minutes=30)).strftime("%Y-%m-%d")}
        files = [ais_dir / f"ais_{d}.parquet" for d in days]
        if not all(f.exists() for f in files):
            continue
        ais = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        ref = align(ais, t, epsg)
        if ref.empty:
            continue
        r, c = xy_to_rc(ref.x, ref.y, tr)
        inside = (r >= 0) & (r < zones.shape[0]) & (c >= 0) & (c < zones.shape[1])
        ref = ref[inside].copy()
        r, c = r[inside], c[inside]
        ref["zone"] = zones[r, c]
        LAND_AIS.append(int((ref.zone == 0).sum()))
        ref = ref[ref.zone.isin([1, 2, 3])]
        d = det[det.pass_id == p.pass_id].copy()
        if "zone" not in d:
            rr, cc = xy_to_rc(d.x, d.y, tr)
            ok = (rr >= 0) & (rr < zones.shape[0]) & (cc >= 0) & (cc < zones.shape[1])
            d = d[ok]
            d["zone"] = zones[rr[ok], cc[ok]]
        d = d[d.zone.isin([1, 2, 3])]
        ref, d = evaluate(ref.reset_index(drop=True), d.reset_index(drop=True))
        ref["pass_id"] = p.pass_id
        d["pass_id"] = p.pass_id
        refs.append(ref)
        dets.append(d)
    return pd.concat(refs, ignore_index=True), pd.concat(dets, ignore_index=True)


def summarize(
    ref: pd.DataFrame, det: pd.DataFrame, n_boot: int = 1000, seed: int = 0, det_len_filter: bool = False
) -> pd.DataFrame:
    """Recall is binned by AIS length. Precision uses all detections in the zone unless
    det_len_filter, because off-the-shelf detector lengths are not calibrated."""
    rng = np.random.default_rng(seed)
    passes = ref.pass_id.unique()
    rows = []
    groups = [(zn, zc) for zc, zn in ZONE_NAMES.items()] + [("all", None)]
    for zname, zcode in groups:
        for L in LEN_BINS:
            rsub = ref[(ref.length >= L) & ((ref.zone == zcode) if zcode else True)]
            keep = np.ones(len(det), bool)
            if det_len_filter:
                keep &= (det.length_m >= L).to_numpy()
            if zcode:
                keep &= (det.zone == zcode).to_numpy()
            dsub = det[keep]
            rg = rsub.groupby("pass_id").matched.agg(["sum", "size"]).reindex(passes, fill_value=0)
            dg = dsub.groupby("pass_id").matched.agg(["sum", "size"]).reindex(passes, fill_value=0)
            rec = rg["sum"].sum() / max(rg["size"].sum(), 1)
            prec = dg["sum"].sum() / max(dg["size"].sum(), 1)
            br, bp = [], []
            for _ in range(n_boot):
                idx = rng.integers(0, len(passes), len(passes))
                a, b = rg.iloc[idx], dg.iloc[idx]
                br.append(a["sum"].sum() / max(a["size"].sum(), 1))
                bp.append(b["sum"].sum() / max(b["size"].sum(), 1))
            rows.append(
                {
                    "zone": zname, "min_len_m": L, "n_ais": int(rg["size"].sum()),
                    "recall": rec, "recall_lo": np.percentile(br, 2.5), "recall_hi": np.percentile(br, 97.5),
                    "n_det": int(dg["size"].sum()), "ais_precision": prec,
                    "prec_lo": np.percentile(bp, 2.5), "prec_hi": np.percentile(bp, 97.5),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", required=True)
    ap.add_argument("--ais-dir", required=True)
    ap.add_argument("--det", required=True, help="parquet with pass_id, x, y, length_m[, score, zone]")
    ap.add_argument("--zones", required=True)
    ap.add_argument("--epsg", type=int, default=32611)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    passes = pd.read_parquet(a.passes)
    det = pd.read_parquet(a.det)
    passes = passes[passes.pass_id.isin(det.pass_id.unique())]
    zones, tr = load_zone(a.zones)
    ref, d = per_pass(passes, Path(a.ais_dir), det, zones, tr, a.epsg, a.thr)
    ref["category"] = ref.vessel_type.map(vessel_category)
    s = summarize(ref, d)
    s.insert(0, "detector", a.name)
    s.insert(1, "thr", a.thr)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / f"eval_{a.name}_thr{a.thr}.csv", index=False)
    ref.to_parquet(out / f"ref_{a.name}_thr{a.thr}.parquet", index=False)
    d.to_parquet(out / f"det_{a.name}_thr{a.thr}.parquet", index=False)
    meta = {"n_passes": int(ref.pass_id.nunique()), "n_ais_vessels": len(ref), "n_det": len(d), "n_ais_on_land_mask": int(sum(LAND_AIS))}
    (out / f"eval_{a.name}_thr{a.thr}.json").write_text(json.dumps(meta))
    print(meta)
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
