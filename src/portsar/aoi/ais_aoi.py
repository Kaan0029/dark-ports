"""Data-driven port AOIs from AIS (Phase 1; runs on the server).

Rotterdam lesson (Phase 0): a hand-drawn box missed the offshore anchorages. Here the box is the
extent of where ships actually stop. For each port:
1. take AIS reports on sample days from cargo/tanker vessels (AIS type 70–89) ≥ 50 m long with
   SOG < 0.5 kn, i.e. moored or anchored ships;
2. assign every report to the nearest port point in the list (so neighbouring ports such as
   New Orleans / South Louisiana do not share reports) and keep those within RADIUS_KM;
3. core box = 0.5–99.5 % quantiles of lon/lat of the reports within RADIUS_KM, plus MARGIN_KM;
4. outer anchorages (decided 2026-12-11 before any Phase 1 imagery; Houston/Galveston case): reports
   with nav status "at anchor" RADIUS_KM–ANCHOR_RADIUS_KM away, in CELL_KM cells with ≥ MIN_VESSELS
   distinct vessels; each connected cluster is its own small box ("anchN"), merged into the core if
   within MERGE_GAP_KM. Separate parts keep imagery small (one bounding box would be mostly empty sea).
Outputs a CSV of boxes plus the stationary reports (for later berth/anchorage zone clustering).

US: NOAA OCM daily `ais-YYYY-MM-DD.csv.zst`. DK: DMA daily `aisdk-YYYY-MM-DD.zip` (2024+).
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd
import requests

US_URL = "https://noaaocm.blob.core.windows.net/ais/csv2/csv{y}/ais-{y}-{m:02d}-{d:02d}.csv.zst"
DK_URL = "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/{y}/aisdk-{y}-{m:02d}-{d:02d}.zip"
RADIUS_KM = 40.0  # any stationary cargo/tanker report this close to its nearest selected port
ANCHOR_RADIUS_KM = 80.0  # reports with nav status "at anchor" count out to here (offshore anchorages,
#                         e.g. Galveston fairway for Houston; Phase 0 Rotterdam lesson)
MARGIN_KM = 2.0
CELL_KM = 2.0  # outer anchorage cells
MIN_VESSELS = 5  # distinct at-anchor vessels over the 12 sample days for a cell to count as an anchorage
MERGE_GAP_KM = 5.0  # an anchorage part this close to the core is merged into it
MIN_LEN_M = 50.0


def _get(url: str, path: str) -> None:
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    f.writelines(r.iter_content(1 << 22))
            return
        except Exception:  # noqa: BLE001
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def read_us_day(day: pd.Timestamp, tmp: str) -> pd.DataFrame:
    p = os.path.join(tmp, "us.csv.zst")
    _get(US_URL.format(y=day.year, m=day.month, d=day.day), p)
    cols = ["mmsi", "base_date_time", "longitude", "latitude", "sog", "vessel_type", "status", "length"]
    df = pd.read_csv(p, usecols=cols, compression="zstd")
    os.remove(p)
    return df.rename(columns={"longitude": "lon", "latitude": "lat", "base_date_time": "time"})


DK_TYPES = {"Cargo": 75, "Tanker": 85}


def read_dk_day(day: pd.Timestamp, tmp: str) -> pd.DataFrame:
    from portsar.ingest.ais_dma import STATUS, _open_day

    z, fh, kw = _open_day(day)
    kw.pop("cols")
    df = pd.read_csv(fh, usecols=["# Timestamp", "MMSI", "Latitude", "Longitude", "SOG", "Ship type",
                                  "Navigational status", "Length"], **kw)
    fh.close()
    z.close()
    df = df.rename(columns={"# Timestamp": "time", "MMSI": "mmsi", "Latitude": "lat", "Longitude": "lon",
                            "SOG": "sog", "Length": "length", "Navigational status": "status"})
    df["vessel_type"] = df.pop("Ship type").map(DK_TYPES).fillna(0)
    df["status"] = df.status.map(STATUS)  # DMA gives text; ITU codes as in the US data
    return df


def stationary(df: pd.DataFrame) -> pd.DataFrame:
    vt = pd.to_numeric(df.vessel_type, errors="coerce")
    keep = (vt.between(70, 89)) & (pd.to_numeric(df.length, errors="coerce") >= MIN_LEN_M) & (
        pd.to_numeric(df.sog, errors="coerce") < 0.5
    )
    return df[keep]


def assign(df: pd.DataFrame, ports: pd.DataFrame) -> pd.DataFrame:
    """Nearest port point (equirectangular km); keep within ANCHOR_RADIUS_KM (boxes() applies RADIUS_KM to non-anchored)."""
    lat0 = np.deg2rad(df.lat.to_numpy())[:, None]
    dx = (df.lon.to_numpy()[:, None] - ports.lon.to_numpy()[None]) * 111.32 * np.cos(lat0)
    dy = (df.lat.to_numpy()[:, None] - ports.lat.to_numpy()[None]) * 110.57
    dist = np.hypot(dx, dy)
    j = dist.argmin(1)
    out = df.assign(portid=ports.portid.to_numpy()[j], dist_km=dist[np.arange(len(df)), j])
    return out[out.dist_km <= ANCHOR_RADIUS_KM]


def _box(g: pd.DataFrame, lat: float, q: float) -> tuple:
    mlat, mlon = MARGIN_KM / 110.57, MARGIN_KM / (111.32 * np.cos(np.deg2rad(lat)))
    w, e = g.lon.quantile([q, 1 - q])
    s, n = g.lat.quantile([q, 1 - q])
    return w - mlon, s - mlat, e + mlon, n + mlat


def _km_gap(b1: tuple, b2: tuple, lat: float) -> float:
    gx = max(b2[0] - b1[2], b1[0] - b2[2]) * 111.32 * np.cos(np.deg2rad(lat))
    gy = max(b2[1] - b1[3], b1[1] - b2[3]) * 110.57
    return max(gx, gy, 0.0)


def anchorage_clusters(a: pd.DataFrame, lat: float) -> list[pd.DataFrame]:
    """Recurring outer anchorages: CELL_KM cells visited by >= MIN_VESSELS distinct at-anchor vessels;
    8-connected cells form one cluster. Returns the reports of each cluster."""
    from scipy import ndimage

    if a.empty:
        return []
    cy, cx = CELL_KM / 110.57, CELL_KM / (111.32 * np.cos(np.deg2rad(lat)))
    i = np.floor(a.lat.to_numpy() / cy).astype(int)
    j = np.floor(a.lon.to_numpy() / cx).astype(int)
    a = a.assign(i=i - i.min(), j=j - j.min())
    nv = a.groupby(["i", "j"]).mmsi.nunique()
    nv = nv[nv >= MIN_VESSELS]
    if nv.empty:
        return []
    grid = np.zeros((a.i.max() + 1, a.j.max() + 1), bool)
    grid[nv.index.get_level_values(0), nv.index.get_level_values(1)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    cl = lab[a.i.to_numpy(), a.j.to_numpy()]
    return [a[cl == k] for k in range(1, n + 1)]


def boxes(pts: pd.DataFrame) -> pd.DataFrame:
    """One row per AOI part. part 'core': 0.5-99.5 % extent of all stationary reports <= RADIUS_KM.
    part 'anchN': extent (full) of a recurring at-anchor cluster RADIUS_KM-ANCHOR_RADIUS_KM away; merged
    into the core when within MERGE_GAP_KM of it (or of an already merged part)."""
    st = pd.to_numeric(pts.status.map(lambda v: 1 if v == "At anchor" else v), errors="coerce")
    rows = []
    for pid, g in pts.groupby("portid"):
        core = g[g.dist_km <= RADIUS_KM]
        lat = core.lat.median()
        far = g[(st.loc[g.index] == 1) & (g.dist_km > RADIUS_KM) & (g.dist_km <= ANCHOR_RADIUS_KM)]
        cb = _box(core, lat, 0.005)
        parts, members = [], [core]
        for c in sorted(anchorage_clusters(far, lat), key=len, reverse=True):
            bb = _box(c, lat, 0.0)
            if _km_gap(cb, bb, lat) <= MERGE_GAP_KM:
                cb = (min(cb[0], bb[0]), min(cb[1], bb[1]), max(cb[2], bb[2]), max(cb[3], bb[3]))
                members.append(c)
            else:
                parts.append((bb, c))
        m = pd.concat(members)
        rows.append({"portid": pid, "part": "core", "west": cb[0], "south": cb[1], "east": cb[2],
                     "north": cb[3], "n_reports": len(m), "n_vessels": m.mmsi.nunique(),
                     "n_anchored_reports": int((pd.to_numeric(m.status.map(
                         lambda v: 1 if v == "At anchor" else v), errors="coerce") == 1).sum())})
        for k, (bb, c) in enumerate(parts, 1):
            rows.append({"portid": pid, "part": f"anch{k}", "west": bb[0], "south": bb[1], "east": bb[2],
                         "north": bb[3], "n_reports": len(c), "n_vessels": c.mmsi.nunique(),
                         "n_anchored_reports": len(c)})
    b = pd.DataFrame(rows)
    b["width_km"] = (b.east - b.west) * 111.32 * np.cos(np.deg2rad((b.north + b.south) / 2))
    b["height_km"] = (b.north - b.south) * 110.57
    return b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", required=True, help="configs/phase1/ports.csv")
    ap.add_argument("--year", type=int, default=2023, help="sample year (US); DK uses 2024")
    ap.add_argument("--day", type=int, default=15, help="day of month sampled, every month")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ports = pd.read_csv(a.ports)
    os.makedirs(a.out, exist_ok=True)
    allpts = []
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        for region, reader, year in (("USA", read_us_day, a.year), ("DNK", read_dk_day, 2024)):
            pr = ports[ports.country == region]
            for m in range(1, 13):
                day = pd.Timestamp(year=year, month=m, day=a.day)
                f = os.path.join(a.out, f"stationary_{region}_{day:%Y%m%d}.parquet")
                if not os.path.exists(f):
                    t0 = time.time()
                    assign(stationary(reader(day, tmp)), pr).to_parquet(f, index=False)
                    print(f"{region} {day:%F} {time.time() - t0:.0f}s", flush=True)
                allpts.append(pd.read_parquet(f))
    pts = pd.concat(allpts, ignore_index=True)
    b = boxes(pts).merge(ports[["portid", "portname", "split"]], on="portid")
    b.to_csv(os.path.join(a.out, "aoi_boxes.csv"), index=False)
    print(b.round(3).to_string(index=False))
    print("AOI_DONE", flush=True)


if __name__ == "__main__":
    main()
