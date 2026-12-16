"""How many GFW SAR detections fall in each LA/LB zone in 2024 (test year)? Baseline check."""
import json

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer

from portsar.aoi.config import load_ports
from portsar.ingest.gfw import BASE, load_token

tok = load_token()
hdr = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
w, s, e, n = load_ports()["lalb"].bbox
geom = {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}
fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": geom}]}
rows = []
for q0, q1 in [("2024-01-01", "2024-04-01"), ("2024-04-01", "2024-07-01"), ("2024-07-01", "2024-10-01"),
               ("2024-10-01", "2025-01-01")]:
    p = {"datasets[0]": "public-global-sar-presence:latest", "date-range": f"{q0},{q1}",
         "temporal-resolution": "DAILY", "spatial-resolution": "HIGH", "format": "JSON"}
    r = requests.post(f"{BASE}/4wings/report", params=p, headers=hdr, data=json.dumps({"geojson": fc}), timeout=600)
    r.raise_for_status()
    rows += [x for en in r.json()["entries"] for v in en.values() for x in (v or [])]
df = pd.DataFrame(rows)
with rasterio.open("data/processed/zones/lalb_zones_v3.tif") as z:
    tr = Transformer.from_crs(4326, z.crs, always_xy=True)
    x, y = tr.transform(df.lon.to_numpy() + 0.005, df.lat.to_numpy() + 0.005)  # cell centre
    zone = np.array([v[0] for v in z.sample(zip(x, y))])
df["zone"] = pd.Series(zone).map({0: "land", 1: "berth", 2: "nearshore", 3: "open", 255: "nodata"}).to_numpy()
out = df.groupby("zone").detections.sum().rename("gfw_sar_detections_2024").to_frame()
out["n_days_with_any"] = df.groupby("zone").date.nunique()
out.to_csv("results/phase1/gfw_sar_lalb_2024_by_zone.csv")
print(out)
