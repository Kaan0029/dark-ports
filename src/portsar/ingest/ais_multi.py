"""US AIS for many ports at once (Phase 1; runs on the server).

One download per day (NOAA OCM csv2 `ais-YYYY-MM-DD.csv.zst`, 2016–2025, one schema), filtered for
every port whose Sentinel-1 passes fall on that day: AOI box + MARGIN_DEG and ±WINDOW around each
pass time. Output layout matches portsar.ingest.ais_marinecadastre (`<out>/<port>/ais_<day>.parquet`,
MarineCadastre column names) so portsar.train.build_labels reads it unchanged. Resumable.
Never requests days on or after the holdout start.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from portsar.ingest.ais_marinecadastre import KEEP, MARGIN_DEG, WINDOW
from portsar.train.build_labels import HOLDOUT_START

URL = "https://noaaocm.blob.core.windows.net/ais/csv2/csv{y}/ais-{y}-{m:02d}-{d:02d}.csv.zst"
REN = {
    "mmsi": "MMSI", "base_date_time": "BaseDateTime", "longitude": "LON", "latitude": "LAT",
    "sog": "SOG", "cog": "COG", "heading": "Heading", "imo": "IMO", "vessel_type": "VesselType",
    "status": "Status", "length": "Length", "width": "Width", "draft": "Draft", "cargo": "Cargo",
    "transceiver": "TransceiverClass",
}


def process_day(day: str, jobs: list[tuple[str, tuple, list[str]]], tmpdir: str, outdir: str) -> dict:
    """jobs: (port, bbox, pass times) for this day."""
    todo = [j for j in jobs if not (Path(outdir) / j[0] / f"ais_{day}.parquet").exists()]
    if not todo:
        return {"day": day, "status": "exists"}
    d = pd.Timestamp(day)
    if d.tz_localize("UTC") >= HOLDOUT_START:
        raise ValueError(f"{day} is in the frozen holdout")
    f = Path(tmpdir) / f"ais_{day}.csv.zst"
    t0 = time.time()
    subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "20", "-o", str(f),
                    URL.format(y=d.year, m=d.month, d=d.day)], check=True)
    parts: dict[str, list[pd.DataFrame]] = {p: [] for p, _, _ in todo}
    for ch in pd.read_csv(f, compression="zstd", chunksize=2_000_000, low_memory=False):
        ch = ch.rename(columns=REN)
        ch = ch[[c for c in KEEP if c in ch.columns]]
        t = pd.to_datetime(ch.BaseDateTime, utc=True)
        for port, (w, s, e, n), times in todo:
            m = (ch.LON >= w - MARGIN_DEG) & (ch.LON <= e + MARGIN_DEG) & (ch.LAT >= s - MARGIN_DEG) & (
                ch.LAT <= n + MARGIN_DEG)
            if not m.any():
                continue
            tw = pd.Series(False, index=ch.index)
            for x in times:
                x = pd.Timestamp(x)
                tw |= (t >= x - WINDOW) & (t <= x + WINDOW)
            k = m & tw
            if k.any():
                o = ch[k].copy()
                o["BaseDateTime"] = t[k]
                parts[port].append(o)
    f.unlink(missing_ok=True)
    rows = {}
    for port, _, _ in todo:
        out = Path(outdir) / port / f"ais_{day}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.concat(parts[port], ignore_index=True) if parts[port] else pd.DataFrame(columns=KEEP)
        df.to_parquet(out, index=False)
        rows[port] = len(df)
    return {"day": day, "status": "ok", "sec": round(time.time() - t0), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", required=True, help="parquet: port, t (UTC pass mid-time)")
    ap.add_argument("--boxes", required=True, help="csv: port, west, south, east, north")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tmpdir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    P = pd.read_parquet(a.passes)
    P["t"] = pd.to_datetime(P.t, utc=True)
    P = P[P.t < HOLDOUT_START]
    B = pd.read_csv(a.boxes).set_index("port")
    P["day"] = P.t.dt.strftime("%Y-%m-%d")
    days = {}
    for (day, port), g in P.groupby(["day", "port"]):
        days.setdefault(day, []).append(
            (port, tuple(B.loc[port, ["west", "south", "east", "north"]]), [str(x) for x in g.t]))
    os.makedirs(a.tmpdir, exist_ok=True)
    print(f"{len(days)} days, {len(P)} passes, {P.port.nunique()} ports", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process_day, d, j, a.tmpdir, a.outdir): d for d, j in sorted(days.items())}
        for fu in as_completed(futs):
            try:
                print(fu.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print({"day": futs[fu], "status": "error", "err": str(e)[:200]}, flush=True)
    print("AIS_MULTI_DONE", flush=True)


if __name__ == "__main__":
    main()
