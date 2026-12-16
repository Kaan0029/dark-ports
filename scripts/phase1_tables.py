"""After s1_search: inputs for AIS ingestion and chipping (Phase 1).

Reads configs/aoi/phase1.yaml and <sched>/<key>_passes.parquet; drops any pass at or after the holdout
start (2025-07-01); writes <out>/passes_US.parquet and passes_DK.parquet (port, t = pass mid-time),
<out>/boxes.csv (port, west, south, east, north, epsg, region) and prints per-port pass counts.
"""
import argparse
import zlib
from pathlib import Path

import pandas as pd
import yaml

HOLDOUT = pd.Timestamp("2025-07-01", tz="UTC")
STAGE_A_FROM = pd.Timestamp("2024-01-01", tz="UTC")  # val + test periods: all passes in stage A
STAGE_A_EVERY = 4  # before that: passes with crc32(pass_id) % 4 == 0 (deterministic ~25 % sample)
DK = {"esbjerg", "fredericia", "copenhagen", "aarhus"}

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/aoi/phase1.yaml")
ap.add_argument("--sched", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ports = yaml.safe_load(Path(a.config).read_text())["ports"]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rows, boxes = [], []
for key, p in ports.items():
    ps = pd.read_parquet(Path(a.sched) / f"{key}_passes.parquet")
    n0 = len(ps)
    ps = ps[ps.sensing_start < HOLDOUT]
    t = ps.sensing_start + (ps.sensing_end - ps.sensing_start) / 2
    # download order only (all passes are fetched eventually): stage A first, then stage B
    a_ = (ps.sensing_start >= STAGE_A_FROM) | (ps.pass_id.map(lambda x: zlib.crc32(x.encode()) % STAGE_A_EVERY) == 0)
    (out / "stageA").mkdir(parents=True, exist_ok=True)
    ps[a_].to_parquet(out / "stageA" / f"{key}_passes.parquet", index=False)
    region = "DK" if p.get("port", key) in DK else "US"
    rows.append(pd.DataFrame({"port": key, "t": t, "region": region, "stageA": a_.to_numpy()}))
    w, s, e, n = p["bbox"]
    # first six columns are read positionally by scripts/phase1_server.sh (chips)
    boxes.append({"port": key, "west": w, "south": s, "east": e, "north": n, "epsg": p["utm_epsg"],
                  "port_main": p.get("port", key), "part": p.get("part", "core"), "region": region, "split": p["split"], "n_passes": len(ps), "n_stageA": int(a_.sum()), "n_dropped_holdout": n0 - len(ps),
                  "first": ps.sensing_start.min(), "last": ps.sensing_start.max()})
allp = pd.concat(rows, ignore_index=True)
for r in ("US", "DK"):
    allp[allp.region == r][["port", "t"]].to_parquet(out / f"passes_{r}.parquet", index=False)
    allp[(allp.region == r) & allp.stageA][["port", "t"]].to_parquet(out / f"passes_{r}_stageA.parquet",
                                                                     index=False)
b = pd.DataFrame(boxes)
# chip order: test ports first (verified set), then val, train, Danish geographic-shift test
b = b.sort_values("split", key=lambda x: x.map({"test": 0, "val": 1, "train": 2, "test_geo": 3}), kind="stable")
b.to_csv(out / "boxes.csv", index=False)
print(b.drop(columns=["west", "south", "east", "north"]).to_string(index=False))
print("days US", allp[allp.region == "US"].t.dt.date.nunique(), "DK", allp[allp.region == "DK"].t.dt.date.nunique())
print("TABLES_DONE", flush=True)
