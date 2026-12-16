"""Phase 1 verified test set: manifest on the test ports, test period only (time_split == test, < 2025-07-01).

Candidates (source-blind in the UI): AIS labels v2, round-1 teacher r1_vvvh_r34_s0 >= 0.15 (the refine
threshold), CFAR k=5 blobs outside berths (zones 2/3, as in refine). Then label.verify_manifest.build.
Run on the server: python scripts/phase1_verify_manifest.py <data/phase1> <out_dir>
"""
import sys
from pathlib import Path

import pandas as pd
import rasterio

from portsar.label.refine import combine_blobs
from portsar.label.verify_manifest import build

PARTS = ["houston", "houston_anch1", "houston_anch2", "houston_anch3", "port_everglades", "oakland"]
RUN = "r1_vvvh_r34_s0"
SEED = 20261211
N_TILES = 1500

root, out = Path(sys.argv[1]), Path(sys.argv[2])
L, D, shape, chip = [], [], {}, {}
for k in PARTS:
    lab = pd.read_parquet(root / "labels" / f"{k}_labels_v2.parquet")
    ps = pd.read_parquet(root / "labels" / f"{k}_labels_v2_passes.parquet")
    ps = ps[(ps.time_split == "test") & (pd.to_datetime(ps.t, utc=True) < pd.Timestamp("2025-07-01", tz="UTC"))]
    ok = [p for p in ps.pass_id if (root / "chips" / k / f"{p}.tif").exists()]
    lab = lab[lab.pass_id.isin(ok)]
    cf = pd.read_parquet(root / "det" / "cfar_k5" / f"{k}.parquet")
    te = pd.read_parquet(root / "det" / f"teacher0_{RUN}" / k / "detections.parquet")
    with rasterio.open(root / "zones" / k / f"{k}_zones_v3.tif") as z:
        b = combine_blobs(cf[cf.pass_id.isin(ok)], te[te.pass_id.isin(ok)], z.read(1))
    b = b[b.pass_id.isin(ok)]
    # tile and pass ids are unique across parts: prefix the pass id with the part
    lab = lab.assign(pass_id=k + "/" + lab.pass_id)
    b = b.assign(pass_id=k + "/" + b.pass_id)
    for p in ok:
        f = root / "chips" / k / f"{p}.tif"
        with rasterio.open(f) as s:
            shape[f"{k}/{p}"] = (s.height, s.width)
        chip[f"{k}/{p}"] = f"{k}/{p}.tif"
    L.append(lab)
    D.append(b)
    print(k, "test passes", len(ok), "labels", len(lab), "candidates", len(b), flush=True)
labels, dets = pd.concat(L, ignore_index=True), pd.concat(D, ignore_index=True)
tiles, cands = build(labels, dets, N_TILES, SEED, shape)
tiles["chip"] = tiles.pass_id.map(chip)  # relative to the chips root; the UI machine rewrites it
out.mkdir(parents=True, exist_ok=True)
tiles.to_parquet(out / "tiles.parquet", index=False)
cands.to_parquet(out / "candidates.parquet", index=False)
print(tiles.drop_duplicates("tile_id").stratum.value_counts().to_string())
print(tiles.drop_duplicates("tile_id").pass_id.str.split("/").str[0].value_counts().to_string())
print(f"VERIFY_MANIFEST_DONE {tiles.tile_id.nunique()} tiles ({int(tiles.is_repeat.sum())} repeats), {len(cands)} candidates")
