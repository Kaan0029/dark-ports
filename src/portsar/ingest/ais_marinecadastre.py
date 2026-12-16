"""NOAA MarineCadastre AIS: download a day, filter to an AOI box (+margin) and to time windows
around Sentinel-1 passes, keep the filtered rows, discard the raw file. Runs on the server.

2015–2023: daily zipped CSV at coast.noaa.gov/htdata/CMSP/AISDataHandler/{Y}/AIS_{Y}_{MM}_{DD}.zip
2024:      daily GeoParquet at ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-2024-MM-DD.parquet
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

CSV_URL = (
    "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{y}/AIS_{y}_{m:02d}_{d:02d}.zip"
)
PQ_URL = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-{y}-{m:02d}-{d:02d}.parquet"
KEEP = [
    "MMSI",
    "BaseDateTime",
    "LAT",
    "LON",
    "SOG",
    "COG",
    "Heading",
    "IMO",
    "VesselType",
    "Status",
    "Length",
    "Width",
    "Draft",
    "Cargo",
    "TransceiverClass",
]
MARGIN_DEG = 0.05
WINDOW = pd.Timedelta(minutes=30)


def _filter(df: pd.DataFrame, bbox, times: list[pd.Timestamp]) -> pd.DataFrame:
    w, s, e, n = bbox
    df = df[
        (df.LON >= w - MARGIN_DEG)
        & (df.LON <= e + MARGIN_DEG)
        & (df.LAT >= s - MARGIN_DEG)
        & (df.LAT <= n + MARGIN_DEG)
    ]
    t = pd.to_datetime(df.BaseDateTime, utc=True)
    keep = pd.Series(False, index=df.index)
    for t0 in times:
        keep |= (t >= t0 - WINDOW) & (t <= t0 + WINDOW)
    out = df[keep].copy()
    out["BaseDateTime"] = t[keep]
    return out


def process_day(day: str, bbox, times: list[str], tmpdir: str, outdir: str) -> dict:
    out = Path(outdir) / f"ais_{day}.parquet"
    if out.exists():
        return {"day": day, "status": "exists"}
    d = pd.Timestamp(day)
    ts = [pd.Timestamp(x) for x in times]
    tmp = Path(tmpdir)
    tmp.mkdir(parents=True, exist_ok=True)
    if d.year <= 2023:
        f = tmp / f"AIS_{day}.zip"
        subprocess.run(
            [
                "curl",
                "-sSfL",
                "--retry",
                "5",
                "-o",
                str(f),
                CSV_URL.format(y=d.year, m=d.month, d=d.day),
            ],
            check=True,
        )
        parts = []
        for ch in pd.read_csv(
            f, compression="zip", chunksize=2_000_000, low_memory=False
        ):
            ch = ch[[c for c in KEEP if c in ch.columns]]
            parts.append(_filter(ch, bbox, ts))
        df = pd.concat(parts, ignore_index=True)
    else:
        f = tmp / f"ais_{day}.parquet"
        subprocess.run(
            [
                "curl",
                "-sSfL",
                "--retry",
                "5",
                "-o",
                str(f),
                PQ_URL.format(y=d.year, m=d.month, d=d.day),
            ],
            check=True,
        )
        raw = pd.read_parquet(f)
        if "geometry" in raw.columns and "LAT" not in raw.columns:
            import shapely

            g = shapely.from_wkb(raw["geometry"].values)
            raw["LON"], raw["LAT"] = shapely.get_x(g), shapely.get_y(g)
        ren = {
            "mmsi": "MMSI",
            "base_date_time": "BaseDateTime",
            "sog": "SOG",
            "cog": "COG",
            "heading": "Heading",
            "imo": "IMO",
            "vessel_type": "VesselType",
            "status": "Status",
            "length": "Length",
            "width": "Width",
            "draft": "Draft",
            "cargo": "Cargo",
            "transceiver": "TransceiverClass",
        }
        raw = raw.rename(columns=ren)
        df = _filter(raw[[c for c in KEEP if c in raw.columns]], bbox, ts)
    f.unlink(missing_ok=True)
    df.to_parquet(out, index=False)
    return {"day": day, "status": "ok", "rows": len(df)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", required=True)
    ap.add_argument("--bbox", required=True, type=float, nargs=4)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tmpdir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    p = pd.read_parquet(a.passes)
    p = p[
        (p.sensing_start >= pd.Timestamp(a.start, tz="UTC"))
        & (p.sensing_start <= pd.Timestamp(a.end, tz="UTC"))
    ]
    # midpoint of the pass as the reference time; windows are ±30 min anyway
    p["t"] = p.sensing_start + (p.sensing_end - p.sensing_start) / 2
    # a UTC window may spill into the neighbouring UTC day
    jobs: dict[str, list[str]] = {}
    for t in p.t:
        for dd in {
            (t - WINDOW).strftime("%Y-%m-%d"),
            (t + WINDOW).strftime("%Y-%m-%d"),
        }:
            jobs.setdefault(dd, []).append(t.isoformat())
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} AIS days", flush=True)
    log = Path(a.outdir) / "_ais_log.jsonl"
    with ProcessPoolExecutor(a.workers) as ex, log.open("a") as fh:
        futs = {
            ex.submit(process_day, d, a.bbox, ts, a.tmpdir, a.outdir): d
            for d, ts in sorted(jobs.items())
        }
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"day": futs[f], "status": "error", "error": str(e)[:300]}
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 10 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("AIS_DONE", flush=True)


if __name__ == "__main__":
    main()
