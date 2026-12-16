"""Global Fishing Watch API v3: low-speed AIS vessel presence in a port's anchorage zones.

Validation series for the SAR anchorage index at ports without MarineCadastre AIS. For each day,
the number of distinct AIS vessel ids with presence at < 2 knots (lowest GFW speed bin; GFW has no
stationary flag) inside our anchorage polygon (zones nearshore + open, vectorised).

- Endpoint: POST https://gateway.api.globalfishingwatch.org/v3/4wings/report (custom GeoJSON
  needs POST), dataset public-global-presence:latest, filters[0] speed, group-by VESSEL_ID,
  spatial-aggregation=true, temporal-resolution DAILY. One report per user at a time.
- Holdout: requests are refused for dates >= 2025-07-01 (pre-specified holdout).
- Token: GFW_API_TOKEN in ~/.config/portsar/.env, read here and never printed or logged.
- Licence: GFW data are CC BY-NC 4.0 (non-commercial, attribution required).

usage: python -m portsar.ingest.gfw --port rotterdam --zones data/processed/zones/rotterdam_zones_v3.tif
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio import features
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

BASE = "https://gateway.api.globalfishingwatch.org/v3"
ENV = Path.home() / ".config/portsar/.env"
HOLDOUT_START = pd.Timestamp("2025-07-01")
DATASET = "public-global-presence:latest"


def load_token(key: str = "GFW_API_TOKEN") -> str:
    for line in ENV.read_text().splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise KeyError(f"{key} not found in {ENV}")


def anchorage_polygon(
    zones_tif: str, codes=(2, 3), coarsen: int = 10, simplify_m: float = 200.0
) -> dict:
    """Vectorise zone codes (2 nearshore, 3 open) to a simplified lon/lat (Multi)Polygon."""
    with rasterio.open(zones_tif) as ds:
        z = ds.read(1)
        tr, crs = ds.transform, ds.crs
    H, W = (z.shape[0] // coarsen) * coarsen, (z.shape[1] // coarsen) * coarsen
    m = np.isin(z[:H, :W], codes).reshape(H // coarsen, coarsen, W // coarsen, coarsen)
    m = (m.mean(axis=(1, 3)) >= 0.5).astype(np.uint8)
    tr_c = tr * tr.scale(coarsen, coarsen)
    polys = [shape(g) for g, v in features.shapes(m, mask=m == 1, transform=tr_c) if v == 1]
    geom = unary_union(polys).simplify(simplify_m, preserve_topology=True)
    return transform_geom(crs, "EPSG:4326", mapping(geom))


def month_chunks(start: str, end: str):
    s = pd.Timestamp(start)
    e = min(pd.Timestamp(end), HOLDOUT_START)
    while s < e:
        n = min(s + pd.offsets.MonthBegin(1), e)
        yield s, n
        s = n


def report(token: str, geom: dict, start, end, speed: str = "<2", tries: int = 8) -> dict:
    """One 4Wings report; end is exclusive. Retries on 429/5xx/524 (then fetches last-report)."""
    if pd.Timestamp(end) > HOLDOUT_START:
        raise ValueError("holdout dates (>= 2025-07-01) are frozen")
    params = {
        "datasets[0]": DATASET,
        "filters[0]": f"speed = '{speed}'",
        "date-range": f"{pd.Timestamp(start):%Y-%m-%d},{pd.Timestamp(end):%Y-%m-%d}",
        "temporal-resolution": "DAILY",
        "group-by": "VESSEL_ID",
        "spatial-aggregation": "true",
        "format": "JSON",
    }
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": geom}]}
    hdr = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    wait = 30
    for k in range(tries):
        r = requests.post(f"{BASE}/4wings/report", params=params, headers=hdr,
                          data=json.dumps({"geojson": fc}), timeout=300)
        if r.status_code == 524:
            for _ in range(20):
                time.sleep(30)
                r = requests.get(f"{BASE}/4wings/last-report", headers=hdr, timeout=300)
                if r.status_code == 200 and "entries" in r.text:
                    return r.json()
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504, 524):
            time.sleep(wait)
            wait = min(wait * 2, 900)
            continue
        raise RuntimeError(f"GFW {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"GFW: gave up after {tries} tries ({r.status_code})")


def to_rows(js: dict) -> pd.DataFrame:
    rows = []
    for e in js.get("entries", []):
        for _ds, recs in e.items():
            rows.extend(recs or [])
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2025-07-01", help="exclusive; clipped to holdout start")
    ap.add_argument("--speed", default="<2")
    ap.add_argument("--out", default="data/raw/gfw")
    ap.add_argument("--limit", type=int, default=0, help="only first N months (testing)")
    a = ap.parse_args()
    out = Path(a.out) / a.port
    out.mkdir(parents=True, exist_ok=True)
    geom = anchorage_polygon(a.zones)
    (out / "anchorage_polygon.geojson").write_text(json.dumps(geom))
    token = load_token()
    for i, (s, e) in enumerate(month_chunks(a.start, a.end)):
        if a.limit and i >= a.limit:
            break
        f = out / f"{s:%Y-%m}.json"
        if f.exists():
            continue
        t0 = time.time()
        js = report(token, geom, s, e, a.speed)
        f.write_text(json.dumps(js))
        print(json.dumps({"month": f"{s:%Y-%m}", "rows": len(to_rows(js)), "sec": round(time.time() - t0, 1)}), flush=True)
    print("GFW_DONE", flush=True)


if __name__ == "__main__":
    main()
