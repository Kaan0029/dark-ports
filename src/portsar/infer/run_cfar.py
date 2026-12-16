"""Run the CFAR baseline over all chips of a port (server, CPU, parallel)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from portsar.infer.cfar import detect

NODATA = -32768


def _one(args) -> pd.DataFrame:
    path, water_path, k = args
    with rasterio.open(water_path) as ds:
        z = ds.read(1)
    water = (z >= 1) & (z <= 3)
    with rasterio.open(path) as ds:
        vv = ds.read(1).astype(np.float32)
        tr = ds.transform
    vv[vv == NODATA] = np.nan
    vv /= 100.0
    df = detect(vv, water & np.isfinite(vv), k=k)
    if len(df):
        df["x"] = tr.c + (df.col + 0.5) * tr.a
        df["y"] = tr.f + (df.row + 0.5) * tr.e
        r = np.clip(df.row.round().astype(int), 0, z.shape[0] - 1)
        c = np.clip(df.col.round().astype(int), 0, z.shape[1] - 1)
        df["zone"] = z[r, c]
    df.insert(0, "pass_id", Path(path).stem)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chipdir", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    paths = sorted(p for p in Path(a.chipdir).glob("*.tif") if not p.name.endswith(".tmp.tif"))
    with ProcessPoolExecutor(a.workers) as ex:
        dfs = list(ex.map(_one, [(str(p), a.zones, a.k) for p in paths], chunksize=4))
    df = pd.concat(dfs, ignore_index=True)
    df["cfar_k"] = a.k
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"CFAR_DONE {len(paths)} chips, {len(df)} detections", flush=True)


if __name__ == "__main__":
    main()
