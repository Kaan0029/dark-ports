"""Recompute zones from an existing watermask composite (band 3 = water) without re-reading chips."""

from __future__ import annotations

import argparse

import numpy as np
import rasterio
from scipy import ndimage as ndi

from portsar.aoi.watermask import (
    ANCH_MIN_DIST_M,
    BERTH_BUFFER_M,
    BERTH_LAND_M,
    ZONE_CODES,
    zones,
)


def keep_main_water(
    water: np.ndarray, min_frac: float = 0.02, bridge_px: int = 30
) -> np.ndarray:
    """Drop water components smaller than min_frac of all water (inland ponds, wet fields).

    Components are labelled on water dilated by bridge_px so that basins cut off in SAR by
    locks, dams or bridges stay connected to the sea; original water pixels are returned.
    """
    grown = (
        ndi.binary_dilation(water, iterations=bridge_px) if bridge_px > 0 else water
    )
    lab, n = ndi.label(grown, structure=np.ones((3, 3), bool))
    if n == 0:
        return water
    sizes = np.bincount(lab[water], minlength=n + 1)
    sizes[0] = 0
    keep = sizes >= min_frac * sizes.sum()
    return water & keep[lab]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--composite", required=True)
    ap.add_argument(
        "--zones-in", required=True, help="zones tif to copy profile/tags from"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--berth-land-m", type=float, default=BERTH_LAND_M)
    ap.add_argument(
        "--min-comp-frac",
        type=float,
        default=0.0,
        help="drop water components < this fraction of all water (0 = keep all)",
    )
    ap.add_argument("--bridge-m", type=float, default=300.0)
    a = ap.parse_args()
    with rasterio.open(a.composite) as ds:
        p10 = ds.read(1)
        water = ds.read(3) > 0.5
    valid = np.isfinite(p10)
    n_before = int(water.sum())
    if a.min_comp_frac > 0:
        water = keep_main_water(water, a.min_comp_frac, int(round(a.bridge_m / 10.0)))
    print(f"water px kept {int(water.sum())}/{n_before}")
    z = zones(water, valid, berth_land_m=a.berth_land_m)
    with rasterio.open(a.zones_in) as src:
        prof, tags = src.profile, src.tags()
    tags.update(
        berth_land_m=a.berth_land_m,
        berth_buffer_m=BERTH_BUFFER_M,
        anch_min_dist_m=ANCH_MIN_DIST_M,
        zones_version="v3_quayband",
        source_composite=a.composite,
        min_comp_frac=a.min_comp_frac,
        bridge_m=a.bridge_m,
    )
    with rasterio.open(a.out, "w", **prof) as dst:
        dst.write(z, 1)
        dst.update_tags(**tags)
    print({k: int((z == v).sum()) for k, v in ZONE_CODES.items()})


if __name__ == "__main__":
    main()
