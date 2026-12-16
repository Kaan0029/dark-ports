"""IMF PortWatch daily port data (ArcGIS FeatureServer, paged; no account)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from portsar.aoi.config import REPO, load_ports

BASE = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
DAILY = f"{BASE}/Daily_Ports_Data/FeatureServer/0/query"
PORTS_DB = f"{BASE}/PortWatch_ports_database/FeatureServer/0/query"


def _query(url: str, where: str, page: int = 1000) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        params = {
            "where": where,
            "outFields": "*",
            "returnGeometry": "false",
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": page,
            "orderByFields": "ObjectId",
        }
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, timeout=120)
                r.raise_for_status()
                d = r.json()
                if "error" in d:
                    raise RuntimeError(d["error"])
                break
            except Exception:  # noqa: BLE001
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"PortWatch query failed: {where} offset {offset}")
        feats = d.get("features", [])
        rows += [f["attributes"] for f in feats]
        if len(feats) < page and not d.get("exceededTransferLimit"):
            break
        offset += len(feats)
    return pd.DataFrame(rows)


def fetch_daily(portids: list[str]) -> pd.DataFrame:
    ids = ",".join(f"'{p}'" for p in portids)
    df = _query(DAILY, f"portid IN ({ids})")
    df["date"] = (
        pd.to_datetime(df["date"], unit="ms", utc=True)
        .dt.tz_localize(None)
        .dt.normalize()
    )
    return df.sort_values(["portid", "date"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/processed/portwatch"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted({p for port in load_ports().values() for p in port.portwatch_ids})
    df = fetch_daily(ids)
    f = out / "daily_pilot.parquet"
    df.to_parquet(f, index=False)
    meta = _query(PORTS_DB, "portid IN (" + ",".join(f"'{p}'" for p in ids) + ")")
    meta.to_parquet(out / "ports_meta_pilot.parquet", index=False)
    man = {
        "source": DAILY,
        "accessed_utc": datetime.now(UTC).isoformat(),
        "portids": ids,
        "rows": len(df),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
    }
    (REPO / "data/manifests").mkdir(parents=True, exist_ok=True)
    (REPO / "data/manifests/portwatch_daily_pilot.json").write_text(
        json.dumps(man, indent=2)
    )
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
