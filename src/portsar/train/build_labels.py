"""AIS point labels per S1 pass on a port grid, for training/evaluating a near-shore detector.

Each AIS vessel is aligned to the pass mid-time (portsar.label.ais_align.align) and kept if it
falls inside the chip grid on a non-land zone of the given zones raster. Split is by time only:
train <= 2022-12-31 < val <= 2023-12-31 < test (2024). Nothing from >= 2025-07-01 (frozen holdout).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from portsar.label.ais_align import align, vessel_category
from portsar.label.eval_vs_ais import load_zone, xy_to_rc

HOLDOUT_START = pd.Timestamp("2025-07-01", tz="UTC")


def split_of(t: pd.Timestamp) -> str:
    if t >= HOLDOUT_START:
        return "holdout"
    if t.year <= 2022:
        return "train"
    if t.year == 2023:
        return "val"
    return "test"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", required=True)
    ap.add_argument("--ais-dir", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--epsg", type=int, required=True)
    ap.add_argument(
        "--chips",
        required=True,
        help="text file with available chip pass_ids (one per line)",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    passes = pd.read_parquet(a.passes)
    have = set(Path(a.chips).read_text().split())
    passes = passes[passes.pass_id.isin(have)]
    z, tr = load_zone(a.zones)
    rows, meta = [], []
    for p in passes.itertuples():
        t = p.sensing_start + (p.sensing_end - p.sensing_start) / 2
        sp = split_of(t)
        if sp == "holdout":
            continue
        days = sorted(
            {
                (t - pd.Timedelta(minutes=30)).strftime("%Y-%m-%d"),
                (t + pd.Timedelta(minutes=30)).strftime("%Y-%m-%d"),
            }
        )
        files = [Path(a.ais_dir) / f"ais_{d}.parquet" for d in days]
        if not all(f.exists() for f in files):
            continue
        ref = align(
            pd.concat([pd.read_parquet(f) for f in files], ignore_index=True), t, a.epsg
        )
        meta.append(
            {
                "pass_id": p.pass_id,
                "t": t,
                "split": sp,
                "orbit_state": p.orbit_state,
                "n": len(ref),
            }
        )
        if ref.empty:
            continue
        r, c = xy_to_rc(ref.x, ref.y, tr)
        ok = (r >= 0) & (r < z.shape[0]) & (c >= 0) & (c < z.shape[1])
        ref = ref[ok].copy()
        ref["row"], ref["col"] = r[ok], c[ok]
        ref["zone"] = z[ref.row, ref.col]
        ref = ref[ref.zone.isin([1, 2, 3])]
        ref["pass_id"], ref["split"] = p.pass_id, sp
        ref["category"] = ref.vessel_type.map(vessel_category)
        rows.append(ref)
    lab = pd.concat(rows, ignore_index=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lab.to_parquet(out, index=False)
    m = pd.DataFrame(meta)
    m.to_parquet(out.with_name(out.stem + "_passes.parquet"), index=False)
    print(
        json.dumps(
            {"n_labels": len(lab), "passes_by_split": m.split.value_counts().to_dict()}
        )
    )


if __name__ == "__main__":
    main()
