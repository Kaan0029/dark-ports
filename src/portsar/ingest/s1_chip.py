"""Chip Sentinel-1 RTC passes onto a fixed per-port 10 m UTM grid (runs on the GPU server).

Output per pass: GeoTIFF, 2 bands (VV, VH), int16 = round(dB * 100), nodata = -32768.
Values are Planetary Computer RTC gamma0 (linear, terrain flattened) converted to dB.
Resumable: existing outputs are skipped. Parallel over passes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

NODATA = -32768
RES = 10.0
ITEM_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/{}"


def port_grid(bbox, epsg: int):
    """Fixed target grid: UTM, 10 m, snapped to a 10 m lattice."""
    w, s, e, n = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bbox)
    w, s = math.floor(w / RES) * RES, math.floor(s / RES) * RES
    e, n = math.ceil(e / RES) * RES, math.ceil(n / RES) * RES
    width, height = int((e - w) / RES), int((n - s) / RES)
    return from_origin(w, n, RES, RES), width, height


def _aligned(src, crs: str, transform) -> bool:
    t = src.transform
    if src.crs is None or src.crs.to_string() != crs or abs(t.a - RES) > 1e-6 or abs(t.e + RES) > 1e-6:
        return False
    if abs(t.b) > 1e-9 or abs(t.d) > 1e-9:
        return False
    ox, oy = (t.c - transform.c) / RES, (t.f - transform.f) / RES
    return abs(ox - round(ox)) < 1e-6 and abs(oy - round(oy)) < 1e-6


def _read_item(
    item_id: str, crs: str, transform, width: int, height: int
) -> np.ndarray:
    for attempt in range(5):
        try:
            item = pc.sign(pystac.Item.from_file(ITEM_URL.format(item_id)))
            out = np.full((2, height, width), np.nan, dtype=np.float32)
            for b, pol in enumerate(["vv", "vh"]):
                if pol not in item.assets:
                    continue
                with rasterio.open(item.assets[pol].href) as src:
                    if _aligned(src, crs, transform):
                        # same CRS and 10 m lattice: a windowed read gives the same pixels as the
                        # warp (checked on Houston, max abs diff 0) at ~25 % less CPU
                        win = from_bounds(transform.c, transform.f - height * RES,
                                          transform.c + width * RES, transform.f, src.transform)
                        win = win.round_offsets().round_lengths()
                        a = src.read(1, window=win, boundless=True, fill_value=0).astype(np.float32)
                        nd = src.nodata if src.nodata is not None else 0
                        a[(a == nd) | (a == 0)] = np.nan
                        out[b] = a[:height, :width]
                        continue
                    with WarpedVRT(
                        src,
                        crs=crs,
                        transform=transform,
                        width=width,
                        height=height,
                        resampling=Resampling.bilinear,
                        src_nodata=src.nodata if src.nodata is not None else 0,
                        nodata=np.nan,
                        dtype="float32",
                    ) as vrt:
                        out[b] = vrt.read(1)
            return out
        except Exception as e:  # noqa: BLE001 - network hiccups / expired tokens
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{item_id}: {last}")


def chip_pass(
    row: dict, epsg: int, transform, width: int, height: int, outdir: str
) -> dict:
    out = Path(outdir) / f"{row['pass_id']}.tif"
    if out.exists():
        return {"pass_id": row["pass_id"], "status": "exists"}
    crs = f"EPSG:{epsg}"
    mosaic = np.full((2, height, width), np.nan, dtype=np.float32)
    for iid in row["item_ids"].split(";"):
        a = _read_item(iid, crs, transform, width, height)
        fill = np.isnan(mosaic) & ~np.isnan(a) & (a > 0)
        mosaic[fill] = a[fill]
    valid = np.isfinite(mosaic) & (mosaic > 0)
    db = np.full(mosaic.shape, NODATA, dtype=np.int16)
    db[valid] = np.clip(
        np.round(10 * np.log10(mosaic[valid]) * 100), -32767, 32767
    ).astype(np.int16)
    frac = float(valid[0].mean())
    tmp = out.with_suffix(".tmp.tif")
    prof = dict(
        driver="GTiff",
        dtype="int16",
        count=2,
        width=width,
        height=height,
        crs=crs,
        transform=transform,
        nodata=NODATA,
        compress="deflate",
        predictor=2,
        tiled=True,
        blockxsize=512,
        blockysize=512,
    )
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(db)
        dst.set_band_description(1, "VV_dB_x100")
        dst.set_band_description(2, "VH_dB_x100")
        dst.update_tags(
            pass_id=row["pass_id"],
            sensing_start=str(row["sensing_start"]),
            platform=row["platform"],
            item_ids=row["item_ids"],
            valid_frac=frac,
        )
    tmp.rename(out)
    return {"pass_id": row["pass_id"], "status": "ok", "valid_frac": frac}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", required=True, help="parquet from s1_search (one port)")
    ap.add_argument("--bbox", required=True, type=float, nargs=4)
    ap.add_argument("--epsg", required=True, type=int)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--min-cover", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    df = pd.read_parquet(a.passes)
    df = df[
        (df.sensing_start >= pd.Timestamp(a.start, tz="UTC"))
        & (df.aoi_cover_frac >= a.min_cover)
    ]
    transform, width, height = port_grid(a.bbox, a.epsg)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} passes; grid {width}x{height}", flush=True)
    log = Path(a.outdir) / "_chip_log.jsonl"
    n = 0
    with ProcessPoolExecutor(a.workers) as ex, log.open("a") as fh:
        futs = [
            ex.submit(chip_pass, r, a.epsg, transform, width, height, a.outdir)
            for r in df.to_dict("records")
        ]
        for f in as_completed(futs):
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                res = {"status": "error", "error": str(e)[:300]}
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            n += 1
            if n % 25 == 0:
                print(f"{n}/{len(df)}", flush=True)
    print("CHIP_DONE", flush=True)


if __name__ == "__main__":
    main()
