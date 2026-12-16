"""Independent check of the AIS-derived Phase 1 AOIs against GFW slow-vessel presence (runs on the Mac).

For each port: GFW 4Wings public-global-presence, speed < 2 kn, cargo/tanker/carrier vessel types,
0.01 deg cells, one total over the same sample year the AOI used (US 2023, DK 2024), in a square of
+-SQUARE_KM around the PortWatch point. Each cell goes to its nearest selected port (as in
portsar.aoi.ais_aoi); coverage = presence hours inside our box / presence hours assigned to the port
within 40 km and within 80 km. A low value means the box misses where slow ships actually sit.

usage: uv run python scripts/phase1_aoi_gfw_check.py [--boxes configs/phase1/aoi_boxes.csv] [--ports houston ...]
Writes results/phase1/aoi_gfw_coverage.csv. GFW data: CC BY-NC 4.0.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import requests

from portsar.ingest.gfw import BASE, load_token

SQUARE_KM = 90.0

ap = argparse.ArgumentParser()
ap.add_argument("--boxes", default="configs/phase1/aoi_boxes.csv")
ap.add_argument("--ports-csv", default="configs/phase1/ports.csv")
ap.add_argument("--only", nargs="*", default=None, help="portnames substrings")
ap.add_argument("--out", default="results/phase1/aoi_gfw_coverage.csv")
a = ap.parse_args()

tok = load_token()
hdr = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
P = pd.read_csv(a.ports_csv)
B = pd.read_csv(a.boxes).merge(P[["portid", "lat", "lon", "country"]], on="portid")


def km(lat0, dlon, dlat):
    return np.hypot(dlon * 111.32 * np.cos(np.deg2rad(lat0)), dlat * 110.57)


def query(geom, year):
    base = {"datasets[0]": "public-global-presence:latest", "date-range": f"{year}-01-01,{year + 1}-01-01",
            "temporal-resolution": "ENTIRE", "spatial-resolution": "HIGH", "format": "JSON"}
    filt = ["speed = '<2' AND vessel_type in ('cargo','tanker','carrier')", "speed = '<2'"]
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": geom}]}
    for f in filt:
        for k in range(6):
            r = requests.post(f"{BASE}/4wings/report", params={**base, "filters[0]": f}, headers=hdr,
                              data=json.dumps({"geojson": fc}), timeout=600)
            if r.status_code == 200:
                rows = [x for en in r.json()["entries"] for v in en.values() for x in (v or [])]
                return pd.DataFrame(rows), f
            if r.status_code in (429, 500, 502, 503, 504, 524):
                time.sleep(30 * (k + 1))
                continue
            break  # 4xx: filter not accepted -> try the next one
    raise RuntimeError(f"GFW {r.status_code}: {r.text[:200]}")


rows, used_all = [], []
parts = B.groupby("portid")
B = B[B.part == "core"] if "part" in B else B
for b in B.itertuples():
    if a.only and not any(s.lower() in b.portname.lower() for s in a.only):
        continue
    dlat = SQUARE_KM / 110.57
    dlon = SQUARE_KM / (111.32 * np.cos(np.deg2rad(b.lat)))
    w, s, e, n = b.lon - dlon, b.lat - dlat, b.lon + dlon, b.lat + dlat
    geom = {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}
    year = 2023 if b.country == "USA" else 2024
    df, used = query(geom, year)
    used_all.append(used)
    cx, cy = df.lon.to_numpy() + 0.005, df.lat.to_numpy() + 0.005
    # nearest selected port of the same country (as in ais_aoi)
    same = P[P.country == b.country]
    d = np.stack([km(b.lat, cx - q.lon, cy - q.lat) for q in same.itertuples()], 1)
    own = same.portid.to_numpy()[d.argmin(1)] == b.portid
    dist = km(b.lat, cx - b.lon, cy - b.lat)
    inbox = np.zeros(len(cx), bool)
    for q in parts.get_group(b.portid).itertuples():  # union of the port's core + anchorage parts
        inbox |= (cx >= q.west) & (cx <= q.east) & (cy >= q.south) & (cy <= q.north)
    h = df.hours.to_numpy() if "hours" in df else df.iloc[:, 0].to_numpy()
    r40, r80 = own & (dist <= 40), own & (dist <= 80)
    rows.append({"portname": b.portname, "n_parts": len(parts.get_group(b.portid)), "year": year,
                 "hours_r40": h[r40].sum(), "hours_r80": h[r80].sum(),
                 "cov_r40": h[r40 & inbox].sum() / max(h[r40].sum(), 1e-9),
                 "cov_r80": h[r80 & inbox].sum() / max(h[r80].sum(), 1e-9),
                 "hours_in_box_other_port": h[inbox & ~own].sum()})
    print(rows[-1], flush=True)
out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
print(out.round(3).to_string(index=False))
print("filters used:", sorted(set(used_all)))
