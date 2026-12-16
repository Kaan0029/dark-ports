"""Validate SAR anchorage indices against GFW low-speed AIS presence (monthly).

Pre-specified main measure (DECISIONS 2026-12-09): GFW vesselType CARGO (GFW v5 has no separate
tanker type), mean number present = sum(hours)/24 per day, averaged per month. Secondary: all
vessel types; distinct vessel ids per day. Correlations in levels and in first differences
(month-to-month changes, which remove shared trends). Pre-holdout months only.

usage: python -m portsar.index.gfw_validate --port ningbo \
          --sar name=results/phase0/index_cfar/index_ningbo_monthly.csv ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from portsar.ingest.gfw import HOLDOUT_START, to_rows


def gfw_daily(port: str, root: str = "data/raw/gfw") -> pd.DataFrame:
    fs = sorted(Path(root, port).glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].json"))
    d = pd.concat([to_rows(json.loads(f.read_text())) for f in fs], ignore_index=True)
    d["date"] = pd.to_datetime(d.date)
    d = d[d.date < HOLDOUT_START]
    d["cargo"] = d.vesselType.eq("CARGO")
    g = d.groupby("date")
    out = pd.DataFrame(
        {
            "gfw_cargo_mean": d[d.cargo].groupby("date").hours.sum() / 24.0,
            "gfw_all_mean": g.hours.sum() / 24.0,
            "gfw_cargo_distinct": d[d.cargo].groupby("date").vesselId.nunique(),
            "gfw_all_distinct": g.vesselId.nunique(),
        }
    ).fillna(0.0)
    return out


def corr_pair(a: pd.Series, b: pd.Series) -> dict:
    j = pd.concat([a, b], axis=1).dropna()
    dj = j.diff().dropna()
    return {
        "n_months": len(j),
        "corr_level": float(j.corr().iloc[0, 1]) if len(j) > 2 else None,
        "corr_diff": float(dj.corr().iloc[0, 1]) if len(dj) > 2 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--sar", nargs="+", required=True, help="name=monthly.csv (col anch_sar)")
    ap.add_argument("--out", default="results/phase0/gfw_validation")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    day = gfw_daily(a.port)
    mon = day.groupby(day.index.to_period("M").to_timestamp()).mean()
    mon["gfw_days"] = day.groupby(day.index.to_period("M").to_timestamp()).size()
    stats = {"port": a.port, "n_gfw_days": len(day)}
    for spec in a.sar:
        name, path = spec.split("=", 1)
        s = pd.read_csv(path, parse_dates=["month"]).set_index("month")
        s = s[s.index < HOLDOUT_START]
        mon[f"sar_{name}"] = s.anch_sar
        if "anch_ais" in s and name == a.sar[0].split("=")[0]:
            mon["mc_ais"] = s.anch_ais  # MarineCadastre AIS (>=50 m) in the same zones, per pass
        for g in ("gfw_cargo_mean", "gfw_all_mean", "gfw_cargo_distinct"):
            stats[f"{name}~{g}"] = corr_pair(mon[f"sar_{name}"], mon[g])
    if "mc_ais" in mon:
        for g in ("gfw_cargo_mean", "gfw_all_mean"):
            stats[f"mc_ais~{g}"] = corr_pair(mon.mc_ais, mon[g])
    mon.to_csv(out / f"{a.port}_monthly.csv")
    (out / f"{a.port}_stats.json").write_text(json.dumps(stats, indent=1))
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for c in [c for c in mon if c.startswith("sar_")] + (["mc_ais"] if "mc_ais" in mon else []):
        ax[0].plot(mon.index, mon[c], label=c)
    ax[0].set_ylabel("vessels per pass\n(nearshore+open)")
    ax[0].legend(fontsize=8)
    ax[1].plot(mon.index, mon.gfw_cargo_mean, color="#2ca02c", label="GFW AIS cargo <2 kn (mean present)")
    ax[1].plot(mon.index, mon.gfw_all_mean, color="#98df8a", label="GFW AIS all types <2 kn")
    ax[1].set_ylabel("vessels present")
    ax[1].legend(fontsize=8)
    for x in ax:
        x.grid(alpha=0.3)
    ax[0].set_title(f"{a.port}: SAR anchorage index vs GFW low-speed AIS presence (pre-holdout)")
    plt.tight_layout()
    plt.savefig(out / f"{a.port}.png", dpi=110)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
