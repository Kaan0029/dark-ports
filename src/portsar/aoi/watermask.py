"""Multi-temporal land/water mask and zone rasters from a port's chip stack.

Idea: a low temporal percentile of VV backscatter (p10) is dark wherever the surface is water at
least ~10% of the time (including busy berths, where ships come and go) and bright where the
surface is persistently a strong scatterer (land, quays, cranes, breakwaters). Otsu on p10 → mask.

Zones (pilot definition; refined later with AIS/OSM, see DECISIONS.md):
  berth      = water within BERTH_BUFFER_M of land
  nearshore  = water BERTH_BUFFER_M .. ANCH_MIN_DIST_M from land (basins, channels)
  open       = water >= ANCH_MIN_DIST_M from land (anchorages are a subset; polygons from AIS later)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage as ndi

BERTH_BUFFER_M = 150.0
ANCH_MIN_DIST_M = 1000.0
RES = 10.0
ZONE_CODES = {"land": 0, "berth": 1, "nearshore": 2, "open": 3, "nodata": 255}

BERTH_LAND_M = 150.0  # land-side half of the quay band (v3 zones)

# Otsu on p10 assumes a land/water mixture. Offshore anchorage boxes are ~all water, and Otsu then
# splits calm from rough sea (houston_anch1: -31.5 dB -> 94% "land"). Thresholds on mixed scenes
# were -14.7..-17.6 dB (LA/LB, Ningbo, Rotterdam, Houston, Port Everglades, houston_anch3); outside
# THR_RANGE_DB we treat the scene as single-class and use THR_FALLBACK_DB (median of those).
THR_RANGE_DB = (-19.0, -13.0)
THR_FALLBACK_DB = -15.5


def otsu(x: np.ndarray, nbins: int = 256) -> float:
    x = x[np.isfinite(x)]
    hist, edges = np.histogram(x, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(var)])


def land_water_threshold(p10_db: np.ndarray) -> tuple[float, bool]:
    """(threshold dB, used_fallback)."""
    t = otsu(p10_db)
    if THR_RANGE_DB[0] <= t <= THR_RANGE_DB[1]:
        return t, False
    return THR_FALLBACK_DB, True


def fast_nanpercentile_int16(
    stack: np.ndarray, qs: list[float], nodata: int = -32768, chunk_rows: int = 256
) -> list[np.ndarray]:
    """Per-pixel percentiles (numpy 'linear' method) of an int16 stack [N, H, W] ignoring nodata.

    np.nanpercentile falls back to a per-pixel Python loop when NaNs are present, which took hours on
    partially covered ports; this sorts row chunks instead. Returns float32 arrays in stack units.
    """
    _, H, W = stack.shape
    outs = [np.full((H, W), np.nan, np.float32) for _ in qs]
    for r0 in range(0, H, chunk_rows):
        blk = stack[:, r0 : r0 + chunk_rows].astype(np.float32)
        blk[stack[:, r0 : r0 + chunk_rows] == nodata] = np.inf
        blk.sort(axis=0)
        n = np.isfinite(blk).sum(0)
        for o, q in zip(outs, qs, strict=True):
            pos = (q / 100.0) * np.maximum(n - 1, 0)
            lo = np.floor(pos).astype(np.int64)
            hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
            frac = (pos - lo).astype(np.float32)
            vlo = np.take_along_axis(blk, lo[None], 0)[0]
            vhi = np.take_along_axis(blk, hi[None], 0)[0]
            v = vlo + (vhi - vlo) * frac
            v[n == 0] = np.nan
            o[r0 : r0 + chunk_rows] = v
    return outs


def read_stack(paths: list[Path], band: int = 1) -> np.ndarray:
    arrs = []
    for p in paths:
        with rasterio.open(p) as ds:
            arrs.append(ds.read(band))
    return np.stack(arrs)


def percentile_stack(paths: list[Path], q: float = 10.0, band: int = 1) -> np.ndarray:
    """Per-pixel q-th percentile of VV dB over passes (nodata ignored)."""
    return fast_nanpercentile_int16(read_stack(paths, band), [q])[0] / 100.0


def dark_frequency(
    paths: list[Path], thr_db: float, band: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel fraction of valid passes with VV below thr_db (streamed; memory O(1) in passes)."""
    dark = valid = None
    for p in paths:
        with rasterio.open(p) as ds:
            a = ds.read(band)
        ok = a != -32768
        d = ok & (a < thr_db * 100.0)
        if dark is None:
            dark = np.zeros(a.shape, np.uint32)
            valid = np.zeros(a.shape, np.uint32)
        dark += d
        valid += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = np.where(valid > 0, dark / np.maximum(valid, 1), np.nan).astype(
            np.float32
        )
    return freq, valid


def water_mask(
    p10_db: np.ndarray,
    min_water_px: int = 2000,
    freq: np.ndarray | None = None,
    min_freq: float = 0.05,
) -> tuple[np.ndarray, float]:
    """Water = dark in p10 (v1), or, if freq is given, dark in at least min_freq of all passes (v2).

    v2 exists because berths that are occupied most of the time are bright in p10 and were
    classed as land in v1 (LA/LB: ~19 AIS ships >=100 m per pass fell on the v1 land mask).
    """
    thr, _ = land_water_threshold(p10_db)
    if freq is None:
        water = np.isfinite(p10_db) & (p10_db < thr)
    else:
        water = np.isfinite(freq) & (freq >= min_freq)
    water = ndi.binary_opening(water, iterations=1)
    lab, n = ndi.label(water)
    if n:
        sizes = ndi.sum(water, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes >= min_water_px
        water = keep[lab]
    # small bright specks inside water (e.g. moorings, persistent wrecks) stay water
    land = ~water & np.isfinite(p10_db)
    lab, n = ndi.label(land)
    if n:
        sizes = ndi.sum(land, lab, index=np.arange(1, n + 1))
        small = np.zeros(n + 1, bool)
        small[1:] = sizes < 50
        water |= small[lab]
    return water, thr


def zones(
    water: np.ndarray, valid: np.ndarray, berth_land_m: float = BERTH_LAND_M
) -> np.ndarray:
    """Berth = quay band straddling the shoreline: water <=BERTH_BUFFER_M from land OR land
    <=berth_land_m from water. The land side is needed because always-occupied berths and
    crane/ship layover make berthed hulls look like land in any backscatter mask (LA/LB: 85% of
    AIS ships >=100 m on the v2 land mask lie within 150 m of the water edge)."""
    dist_m = ndi.distance_transform_edt(water) * RES  # distance to nearest land pixel
    land_dist_m = (
        ndi.distance_transform_edt(~water) * RES
    )  # (land px) distance to nearest water
    z = np.full(water.shape, ZONE_CODES["land"], np.uint8)
    z[water & (dist_m <= BERTH_BUFFER_M)] = ZONE_CODES["berth"]
    z[~water & (land_dist_m <= berth_land_m)] = ZONE_CODES["berth"]
    z[water & (dist_m > BERTH_BUFFER_M) & (dist_m < ANCH_MIN_DIST_M)] = ZONE_CODES[
        "nearshore"
    ]
    z[water & (dist_m >= ANCH_MIN_DIST_M)] = ZONE_CODES["open"]
    z[~valid] = ZONE_CODES["nodata"]
    return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chipdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--min-freq", type=float, default=0.05, help="v2 mask; <=0 means v1 (p10 only)"
    )
    ap.add_argument("--end", default="2025-07-01",
                    help="use only chips sensed before this date (holdout rule, DECISIONS 2026-12-10)")
    a = ap.parse_args()
    all_paths = sorted(Path(a.chipdir).glob("*.tif"))
    all_paths = [p for p in all_paths if not p.name.endswith(".tmp.tif")]
    end = np.datetime64(a.end)
    keep = []
    for p in all_paths:
        with rasterio.open(p) as ds:
            t = ds.tags().get("sensing_start", "")
        if t and np.datetime64(t[:19]) < end:
            keep.append(p)
    print(f"{len(keep)}/{len(all_paths)} chips before {a.end}", flush=True)
    all_paths = keep
    paths = list(all_paths)
    random.Random(a.seed).shuffle(paths)
    paths = paths[: a.n]
    p10, p50 = (
        v / 100.0 for v in fast_nanpercentile_int16(read_stack(paths), [10.0, 50.0])
    )
    if a.min_freq > 0:
        freq, _ = dark_frequency(all_paths, land_water_threshold(p10)[0])
    else:
        freq = np.full(p10.shape, np.nan, np.float32)
    water, thr = water_mask(
        p10, freq=freq if a.min_freq > 0 else None, min_freq=a.min_freq
    )
    valid = np.isfinite(p10)
    z = zones(water, valid)
    with rasterio.open(paths[0]) as ds:
        prof = ds.profile
    prof.update(count=4, dtype="float32", nodata=np.nan, predictor=3)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out.with_name(out.stem + "_composite.tif"), "w", **prof) as dst:
        dst.write(np.stack([p10, p50, water.astype(np.float32), freq]))
        dst.set_band_description(1, "VV_dB_p10")
        dst.set_band_description(2, "VV_dB_p50")
        dst.set_band_description(3, "water")
        dst.set_band_description(4, "dark_frequency")
    prof.update(count=1, dtype="uint8", nodata=255, predictor=2)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(z, 1)
        dst.update_tags(
            otsu_threshold_db=thr,
            otsu_raw_db=otsu(p10),
            threshold_fallback=int(land_water_threshold(p10)[1]),
            n_passes=len(paths),
            n_passes_freq=len(all_paths),
            min_water_freq=a.min_freq,
            mask_version="v2_freq" if a.min_freq > 0 else "v1_p10",
            berth_buffer_m=BERTH_BUFFER_M,
            berth_land_m=BERTH_LAND_M,
            anch_min_dist_m=ANCH_MIN_DIST_M,
            codes=str(ZONE_CODES),
        )
    print(
        f"otsu={thr:.2f} dB, water frac={water.mean():.3f}, zones:",
        {k: int((z == v).sum()) for k, v in ZONE_CODES.items()},
    )


if __name__ == "__main__":
    main()
