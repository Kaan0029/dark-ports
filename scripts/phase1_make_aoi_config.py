"""configs/phase1/aoi_boxes.csv (from portsar.aoi.ais_aoi) → configs/aoi/phase1.yaml.

One AOI per port part: key <slug> for the core box, <slug>_anchN for a separate outer anchorage
(each carries `port` and `part`). Keys are short slugs of the PortWatch name. UTM zone from the box centre. Boxes larger than
MAX_KM on a side are flagged (printed) for a manual look rather than silently cropped.
"""
import re

import numpy as np
import pandas as pd
import yaml

MAX_KM = 60.0
GAP_KM = 2.0  # min gap between boxes of different splits (New Orleans val / South Louisiana train touch)
b = pd.read_csv("configs/phase1/aoi_boxes.csv")


def enforce_gap(b: pd.DataFrame) -> pd.DataFrame:
    """Trim boxes of different splits that are closer than GAP_KM along the axis where they abut
    (each side gives up half the deficit). Only the edge facing the neighbour moves."""
    b = b.copy()
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            p, q = b.iloc[i], b.iloc[j]
            if p.split == q.split:
                continue
            lat = np.deg2rad((p.south + p.north + q.south + q.north) / 4)
            kx, ky = 111.32 * np.cos(lat), 110.57
            gx = max(q.west - p.east, p.west - q.east) * kx  # <0 means overlap in lon
            gy = max(q.south - p.north, p.south - q.north) * ky
            if max(gx, gy) >= GAP_KM:
                continue
            if gx >= gy:  # abut along longitude
                d = (GAP_KM - gx) / 2 / kx
                left, right = (i, j) if p.west < q.west else (j, i)
                b.iloc[left, b.columns.get_loc("east")] -= d
                b.iloc[right, b.columns.get_loc("west")] += d
            else:
                d = (GAP_KM - gy) / 2 / ky
                low, high = (i, j) if p.south < q.south else (j, i)
                b.iloc[low, b.columns.get_loc("north")] -= d
                b.iloc[high, b.columns.get_loc("south")] += d
            print(f"GAP: trimmed {p.portname}/{p.part} / {q.portname}/{q.part} (was {max(gx, gy):.2f} km)")
    return b


b = enforce_gap(b)
ports = {}
for r in b.itertuples():
    key = re.sub(r"[^a-z0-9]+", "_", r.portname.lower().replace("ø", "o").replace("å", "aa")).strip("_")
    key = {"houston_us_tx": "houston", "new_york_new_jersey": "nynj", "los_angeles_long_beach": "lalb",
           "port_of_virginia": "virginia", "kobenhavn": "copenhagen"}.get(key, key)
    lon_c, lat_c = (r.west + r.east) / 2, (r.south + r.north) / 2
    zone = int(np.floor((lon_c + 180) / 6) + 1)
    epsg = (32600 if lat_c >= 0 else 32700) + zone
    port_key = key
    if r.part != "core":
        key = f"{key}_{r.part}"
    ports[key] = {"name": r.portname, "port": port_key, "part": r.part, "portwatch_ids": [r.portid],
                  "bbox": [round(r.west, 4), round(r.south, 4), round(r.east, 4), round(r.north, 4)],
                  "utm_epsg": epsg, "split": r.split}
    if max(r.width_km, r.height_km) > MAX_KM:
        print(f"LARGE: {key} {r.width_km:.0f} x {r.height_km:.0f} km")
with open("configs/aoi/phase1.yaml", "w") as f:
    f.write("# Phase 1 AOIs: extent of stationary cargo/tanker AIS (portsar.aoi.ais_aoi), DECISIONS 2026-12-11\n")
    yaml.safe_dump({"ports": ports}, f, sort_keys=False)
print(pd.DataFrame(ports).T[["bbox", "utm_epsg", "split"]].to_string())
