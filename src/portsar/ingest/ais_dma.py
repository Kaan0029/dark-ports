"""Danish Maritime Authority AIS for the Danish Phase 1 ports (runs on the server).

Source: http://aisdata.ais.dk (S3 bucket aisdata.ais.dk, eu-central-1). Daily zips from March 2024
(`{Y}/aisdk-{Y}-{MM}-{DD}.zip`); monthly zips up to Feb 2024 (`{Y}/aisdk-{Y}-{MM}.zip`, ~16 GB) that
contain one CSV per day — only that member is read, via HTTP range requests (fsspec), so a monthly
archive is never downloaded whole.

Output matches portsar.ingest.ais_multi (`<out>/<port>/ais_<day>.parquet`, MarineCadastre column
names) plus the GPS-antenna offsets A/B/C/D (metres to bow/stern/port/starboard), which the US data
lack. Text fields are mapped to ITU codes: navigational status and ship type.
"""

from __future__ import annotations

import argparse
import io
import os
import struct
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import requests

from portsar.ingest.ais_marinecadastre import KEEP, MARGIN_DEG, WINDOW
from portsar.train.build_labels import HOLDOUT_START

BASE = "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com"
STATUS = {"Under way using engine": 0, "At anchor": 1, "Not under command": 2,
          "Restricted maneuverability": 3, "Restricted manoeuverability": 3, "Constrained by her draught": 4, "Moored": 5,
          "Aground": 6, "Engaged in fishing": 7, "Under way sailing": 8}
SHIPTYPE = {"Fishing": 30, "Towing": 31, "Towing long/wide": 32, "Dredging": 33, "Diving": 34,
            "Military": 35, "Sailing": 36, "Pleasure": 37, "HSC": 40, "Pilot": 50, "SAR": 51,
            "Tug": 52, "Port tender": 53, "Anti-pollution": 54, "Law enforcement": 55,
            "Medical": 58, "Passenger": 60, "Cargo": 70, "Tanker": 80, "Other": 90}
COLS = {"# Timestamp": "BaseDateTime", "MMSI": "MMSI", "Latitude": "LAT", "Longitude": "LON",
        "SOG": "SOG", "COG": "COG", "Heading": "Heading", "IMO": "IMO", "Ship type": "VesselType",
        "Navigational status": "Status", "Length": "Length", "Width": "Width", "Draught": "Draft",
        "Type of mobile": "TransceiverClass", "A": "A", "B": "B", "C": "C", "D": "D"}


# Archive layout (S3 listing checked 2026-12-11): monthly zips up to 2024-02, named aisdk-YYYY-MM.zip except
# 2017-02..06 (all_sources_2017-MM.zip); 2016-04 is missing; daily zips 2024-03-01 .. 2025-02-26 (last).
# Members: aisdk-YYYY-MM-DD.csv (2019+), aisdk_YYYYMMDD.csv (2016-18, sometimes under FtpRoot/ais_data/).
# CSV: header + "," + decimal point (2017+), or no header + ";" + decimal comma (2016, 22 columns, no A-D).
HEADER = ["# Timestamp", "Type of mobile", "MMSI", "Latitude", "Longitude", "Navigational status", "ROT",
          "SOG", "COG", "Heading", "IMO", "Callsign", "Name", "Ship type", "Cargo type", "Width", "Length",
          "Type of position fixing device", "Draught", "Destination", "ETA", "Data source type",
          "A", "B", "C", "D"]


def _url(day: pd.Timestamp) -> str:
    if day >= pd.Timestamp("2024-03-01"):  # daily zips from March 2024; monthly before
        return f"{BASE}/{day.year}/aisdk-{day:%Y-%m-%d}.zip"
    if day.year == 2017 and 2 <= day.month <= 6:
        return f"{BASE}/2017/all_sources_{day:%Y-%m}.zip"
    return f"{BASE}/{day.year}/aisdk-{day:%Y-%m}.zip"


RANGE_MB = 32  # parallel ranged GETs: one fsspec stream from eu-central-1 gave ~2 MB/s (2019-06-12: 994 s/day)
NCONN = 8


def _get_range(url: str, a: int, b: int, tries: int = 5) -> bytes:
    for i in range(tries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            r.raise_for_status()
            if len(r.content) == b - a + 1:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise OSError(f"range {a}-{b} of {url} failed after {tries} tries")


def fetch_range(url: str, start: int, length: int, dest: Path, nconn: int = NCONN) -> None:
    """Download bytes [start, start+length) of url into dest with nconn parallel ranged GETs."""
    step = RANGE_MB << 20
    with open(dest, "wb") as f:
        f.truncate(length)
    fd = os.open(dest, os.O_WRONLY)
    try:
        def one(off: int) -> None:
            b = min(off + step, length) - 1
            os.pwrite(fd, _get_range(url, start + off, start + b), off)
        with ThreadPoolExecutor(nconn) as ex:
            list(ex.map(one, range(0, length, step)))
    finally:
        os.close(fd)


class _Inflate(io.RawIOBase):
    """Read a zip member's data from a local copy of its bytes (local header + compressed data);
    checks the CRC-32 from the central directory at EOF."""

    def __init__(self, path: Path, info: zipfile.ZipInfo):
        self.f = open(path, "rb")  # noqa: SIM115 (closed in close())
        hdr = self.f.read(30)
        if hdr[:4] != b"PK\x03\x04":
            raise OSError("bad local header")
        n, e = struct.unpack("<HH", hdr[26:30])
        self.f.seek(30 + n + e)
        if info.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
            raise OSError(f"compress_type {info.compress_type} unsupported")
        self.d = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
        self.left = info.compress_size
        self.crc, self.want = 0, info.CRC
        self.buf = b""

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not self.buf:
            if self.left <= 0:
                if self.d is not None and self.d.unconsumed_tail:
                    self.buf = self.d.decompress(self.d.unconsumed_tail, 1 << 22)
                    continue
                if self.crc != self.want:
                    raise OSError("CRC mismatch in zip member")
                return 0
            raw = self.f.read(min(1 << 22, self.left))
            if not raw:
                raise OSError("truncated member")
            self.left -= len(raw)
            self.buf = self.d.decompress(raw) if self.d is not None else raw
        k = min(len(b), len(self.buf))
        b[:k] = self.buf[:k]
        self.buf = self.buf[k:]
        self.crc = zlib.crc32(b[:k], self.crc)
        return k

    def close(self) -> None:
        self.f.close()
        super().close()


class NotArchived(Exception):
    """The DMA archive has no file for this day (distinct from local I/O errors)."""


class _Local:
    """Holds the downloaded member file; close() deletes it."""

    def __init__(self, path: Path):
        self.path = path

    def close(self) -> None:
        self.path.unlink(missing_ok=True)


def _open_day(day: pd.Timestamp, dl_dir: str | None = None):
    """(closer, member handle, read_csv kwargs + "cols": the file's columns); NotArchived if the
    archive has no file for the day. Only the zip's central directory is read remotely (fsspec); the member's
    compressed bytes are fetched with parallel ranged GETs into dl_dir and inflated locally."""
    url = _url(day)
    try:
        f = fsspec.open(url, "rb", block_size=1 << 20).open()
    except FileNotFoundError as e:  # 404: the month/day zip is not in the archive
        raise NotArchived(f"{url} not found") from e
    with f:
        z = zipfile.ZipFile(f)
        infos = [i for i in z.infolist()
                 if i.filename.endswith((f"aisdk-{day:%Y-%m-%d}.csv", f"aisdk_{day:%Y%m%d}.csv"))]
    if not infos:
        raise NotArchived(f"no member for {day:%F} in {url}")
    info = infos[0]
    span = 30 + len(info.filename.encode()) + 64 * 1024 + info.compress_size  # extra field <= 64 KiB
    span = min(span, _size(url) - info.header_offset)
    if dl_dir:
        os.makedirs(dl_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".zipmember", dir=dl_dir)
    os.close(fd)
    tmp = Path(tmp)
    try:
        fetch_range(url, info.header_offset, span, tmp)
        first = _Inflate(tmp, info)
        line = io.BufferedReader(first).readline().decode("utf-8", "replace")
        first.close()
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    fh = io.BufferedReader(_Inflate(tmp, info), buffer_size=1 << 22)
    if "Timestamp" in line:
        kw = {"sep": ",", "cols": [c.strip() for c in line.strip().split(",")]}
    else:
        n = len(line.split(";"))
        kw = {"sep": ";", "decimal": ",", "header": None, "names": HEADER[:n], "cols": HEADER[:n]}
    return _Local(tmp), fh, kw


def _size(url: str) -> int:
    r = requests.head(url, timeout=60)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def _scan(fh, kw: dict, todo) -> dict:
    """Rows inside each port's box (+margin) and within WINDOW of one of its passes. The box test runs
    first; timestamps are parsed only for rows inside some box (most of a Danish day is elsewhere)."""
    parts = {p: [] for p, _, _ in todo}
    cols = kw.pop("cols")
    usecols = [c for c in COLS if c in cols]
    for ch in pd.read_csv(fh, usecols=usecols, chunksize=2_000_000, low_memory=False, **kw):
        ch = ch.rename(columns=COLS)
        inbox = {port: (ch.LON >= w - MARGIN_DEG) & (ch.LON <= e + MARGIN_DEG)
                 & (ch.LAT >= s - MARGIN_DEG) & (ch.LAT <= n + MARGIN_DEG)
                 for port, (w, s, e, n), _ in todo}
        anyb = np.logical_or.reduce([m.to_numpy() for m in inbox.values()])
        if not anyb.any():
            continue
        ch = ch[anyb]
        for c in ("A", "B", "C", "D"):
            if c not in ch:
                ch[c] = np.nan
        t = pd.to_datetime(ch.BaseDateTime, format="%d/%m/%Y %H:%M:%S", utc=True)
        for port, _, times in todo:
            m = inbox[port][anyb]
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
    return parts


def process_day(day: str, jobs, outdir: str, dl_dir: str | None = None) -> dict:
    todo = [j for j in jobs if not (Path(outdir) / j[0] / f"ais_{day}.parquet").exists()]
    if not todo:
        return {"day": day, "status": "exists"}
    d = pd.Timestamp(day)
    if d.tz_localize("UTC") >= HOLDOUT_START:
        raise ValueError(f"{day} is in the frozen holdout")
    t0 = time.time()
    try:
        z, fh, kw = _open_day(d, dl_dir)
    except NotArchived as e:  # not archived (e.g. 2016-04, after 2025-02-26): record, do not retry
        return {"day": day, "status": "missing", "err": str(e)[:120]}
    t_dl = time.time() - t0
    try:
        parts = _scan(fh, kw, todo)
    finally:
        fh.close()
        z.close()
    rows = {}
    for port, _, _ in todo:
        out = Path(outdir) / port / f"ais_{day}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.concat(parts[port], ignore_index=True) if parts[port] else pd.DataFrame(columns=list(COLS.values()))
        df["Status"] = df.Status.map(STATUS)
        df["VesselType"] = df.VesselType.map(SHIPTYPE)
        df["TransceiverClass"] = df.TransceiverClass.map({"Class A": "A", "Class B": "B"})
        df = df[[c for c in KEEP if c in df.columns] + ["A", "B", "C", "D"]]
        df.to_parquet(out, index=False)
        rows[port] = len(df)
    return {"day": day, "status": "ok", "sec": round(time.time() - t0), "dl_sec": round(t_dl), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", required=True, help="parquet: port, t")
    ap.add_argument("--boxes", required=True, help="csv: port, west, south, east, north")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dl-dir", default=None, help="temp dir for downloaded zip members (default: <outdir>/../_dl)")
    a = ap.parse_args()
    dl_dir = a.dl_dir or str(Path(a.outdir).parent / "_dl")
    os.makedirs(dl_dir, exist_ok=True)
    for f in Path(dl_dir).glob("*.zipmember"):  # left by killed workers (one DK job at a time)
        f.unlink()
    P = pd.read_parquet(a.passes)
    P["t"] = pd.to_datetime(P.t, utc=True)
    P = P[P.t < HOLDOUT_START]
    B = pd.read_csv(a.boxes).set_index("port")
    P["day"] = P.t.dt.strftime("%Y-%m-%d")
    days = {}
    for (day, port), g in P.groupby(["day", "port"]):
        days.setdefault(day, []).append(
            (port, tuple(B.loc[port, ["west", "south", "east", "north"]]), [str(x) for x in g.t]))
    os.makedirs(a.outdir, exist_ok=True)
    print(f"{len(days)} days, {len(P)} passes, {P.port.nunique()} ports", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process_day, d, j, a.outdir, dl_dir): d for d, j in sorted(days.items())}
        for fu in as_completed(futs):
            try:
                print(fu.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print({"day": futs[fu], "status": "error", "err": str(e)[:200]}, flush=True)
    print("AIS_DMA_DONE", flush=True)


if __name__ == "__main__":
    main()
