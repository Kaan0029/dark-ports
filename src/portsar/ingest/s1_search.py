"""Sentinel-1 acquisition search (Microsoft Planetary Computer STAC).

Builds the per-port acquisition-schedule table: one row per STAC item (slice) intersecting the AOI,
plus a pass-level grouping key (platform + absolute orbit + datatake) because one satellite pass can
be split across two adjacent slices that both touch the AOI.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import planetary_computer as pc
import pystac_client
from shapely.geometry import box, shape

from portsar.aoi.config import REPO, load_ports

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def _client() -> pystac_client.Client:
    return pystac_client.Client.open(STAC, modifier=pc.sign_inplace)


def search_port(
    bbox, start: str, end: str, collection: str = "sentinel-1-rtc"
) -> pd.DataFrame:
    """Return one row per STAC item intersecting bbox, searched month by month (robust paging)."""
    cat = _client()
    aoi = box(*bbox)
    rows = []
    months = pd.date_range(
        pd.Timestamp(start).to_period("M").to_timestamp(), end, freq="MS"
    )
    for m0 in months:
        m1 = min(m0 + pd.offsets.MonthBegin(1), pd.Timestamp(end))
        dt = f"{m0:%Y-%m-%d}T00:00:00Z/{(m1 - pd.Timedelta(seconds=1)):%Y-%m-%dT%H:%M:%S}Z"
        for attempt in range(5):
            try:
                items = list(
                    cat.search(collections=[collection], bbox=bbox, datetime=dt).items()
                )
                break
            except Exception:  # noqa: BLE001 - transient API errors
                time.sleep(2 * (attempt + 1))
                cat = _client()
        else:
            raise RuntimeError(f"STAC search failed for {dt}")
        for it in items:
            p = it.properties
            geom = shape(it.geometry)
            rows.append(
                {
                    "item_id": it.id,
                    "collection": collection,
                    "platform": p.get("platform", "").upper().replace("SENTINEL-", "S"),
                    "start_datetime": p.get("start_datetime"),
                    "end_datetime": p.get("end_datetime"),
                    "datetime": p.get("datetime"),
                    "orbit_state": p.get("sat:orbit_state"),
                    "relative_orbit": p.get("sat:relative_orbit"),
                    "absolute_orbit": p.get("sat:absolute_orbit"),
                    "datatake_id": p.get("s1:datatake_id"),
                    "polarizations": ",".join(p.get("sar:polarizations", [])),
                    "instrument_mode": p.get("sar:instrument_mode"),
                    "timeliness": p.get("s1:product_timeliness"),
                    "aoi_cover_frac": geom.intersection(aoi).area / aoi.area,
                    "epsg": p.get("proj:epsg"),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ["start_datetime", "end_datetime", "datetime"]:
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    df["pass_id"] = (
        df["platform"]
        + "_"
        + df["absolute_orbit"].astype(str)
        + "_"
        + df["datatake_id"].astype(str)
    )
    return df.drop_duplicates("item_id").sort_values("datetime").reset_index(drop=True)


def passes(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse slices into satellite passes (the unit of observation)."""
    g = df.groupby("pass_id")
    out = g.agg(
        platform=("platform", "first"),
        sensing_start=("start_datetime", "min"),
        sensing_end=("end_datetime", "max"),
        orbit_state=("orbit_state", "first"),
        relative_orbit=("relative_orbit", "first"),
        polarizations=("polarizations", "first"),
        n_slices=("item_id", "size"),
        aoi_cover_frac=("aoi_cover_frac", "sum"),
        item_ids=("item_id", lambda s: ";".join(s)),
    ).reset_index()
    out["aoi_cover_frac"] = out["aoi_cover_frac"].clip(upper=1.0)
    return out.sort_values("sensing_start").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default=pd.Timestamp.now("UTC").strftime("%Y-%m-%d"))
    ap.add_argument("--ports", nargs="*", default=None)
    ap.add_argument("--out", default=str(REPO / "data/processed/s1_schedule"))
    ap.add_argument("--config", default=str(REPO / "configs/aoi/pilot.yaml"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, port in load_ports(a.config).items():
        if a.ports and key not in a.ports:
            continue
        df = search_port(port.bbox, a.start, a.end)
        df.insert(0, "port", key)
        df.to_parquet(out / f"{key}_items.parquet", index=False)
        ps = passes(df)
        ps.insert(0, "port", key)
        ps.to_parquet(out / f"{key}_passes.parquet", index=False)
        print(key, "items", len(df), "passes", len(ps), flush=True)


if __name__ == "__main__":
    main()
