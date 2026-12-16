"""Zero-training pilot indices: per-pass SAR vessel counts by zone (off-the-shelf detector),
monthly means, compared with AIS counts (same zones, >=50 m) and PortWatch port calls.

Outputs results/phase0/index_<port>_{per_pass,monthly}.csv and a figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from portsar.label.eval_vs_ais import load_zone, xy_to_rc
from portsar.train.build_labels import HOLDOUT_START

ZN = {1: "berth", 2: "nearshore", 3: "open"}


def per_pass_counts(det: pd.DataFrame, zones, tr, thr: float) -> pd.DataFrame:
    d = det[det.score >= thr].copy()
    r, c = xy_to_rc(d.x, d.y, tr)
    ok = (r >= 0) & (r < zones.shape[0]) & (c >= 0) & (c < zones.shape[1])
    d = d[ok]
    d["zone"] = zones[r[ok], c[ok]]
    out = d[d.zone.isin(ZN)].groupby(["pass_id", "zone"]).size().unstack(fill_value=0)
    out = out.reindex(det.pass_id.unique(), fill_value=0).rename(columns=ZN)
    for z in ZN.values():
        if z not in out:
            out[z] = 0
    return out[list(ZN.values())].add_prefix("sar_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--passes", required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument(
        "--ais-ref", help="ref parquet from eval_vs_ais (AIS by zone per pass)"
    )
    ap.add_argument("--portwatch-ids", nargs="+", required=True)
    ap.add_argument("--out", default="results/phase0")
    ap.add_argument("--det-label", default="xView3 off-the-shelf")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    zones, tr = load_zone(a.zones)
    det = pd.read_parquet(a.det)
    pp = per_pass_counts(det, zones, tr, a.thr)
    passes = pd.read_parquet(a.passes).set_index("pass_id")
    pp = pp.join(passes[["sensing_start", "orbit_state", "platform"]])
    # frozen temporal holdout (pre-specified): never used for index design or reporting
    n0 = len(pp)
    pp = pp[pd.to_datetime(pp.sensing_start, utc=True) < HOLDOUT_START]
    print(f"passes before holdout {len(pp)}/{n0}")
    pp["anch_sar"] = pp.sar_nearshore + pp.sar_open
    if a.ais_ref:
        ref = pd.read_parquet(a.ais_ref)
        ref = ref[ref.length >= 50]
        ais = (
            ref.groupby(["pass_id", "zone"])
            .size()
            .unstack(fill_value=0)
            .rename(columns=ZN)
            .add_prefix("ais_")
        )
        pp = pp.join(ais)
        pp["anch_ais"] = pp.get("ais_nearshore", 0) + pp.get("ais_open", 0)
    pp["month"] = (
        pd.to_datetime(pp.sensing_start)
        .dt.tz_localize(None)
        .dt.to_period("M")
        .dt.to_timestamp()
    )
    cols = [c for c in pp.columns if c.startswith(("sar_", "ais_", "anch_"))]
    mon = pp.groupby("month")[cols].mean()
    mon["n_passes"] = pp.groupby("month").size()
    pw = pd.read_parquet("data/processed/portwatch/daily_pilot.parquet")
    pw = pw[pw.portid.isin(a.portwatch_ids)]
    pw = pw[pd.to_datetime(pw.date, utc=True) < HOLDOUT_START]
    pw["month"] = pd.to_datetime(pw.date).dt.to_period("M").dt.to_timestamp()
    pwm = pw.groupby("month")[
        ["portcalls", "portcalls_container", "portcalls_tanker"]
    ].sum()
    pwm = pwm[
        pwm.index < pw.date.max().to_period("M").to_timestamp()
    ]  # drop incomplete month
    mon = mon.join(pwm, how="left")
    out = Path(a.out)
    pp.to_csv(out / f"index_{a.port}_per_pass.csv")
    mon.to_csv(out / f"index_{a.port}_monthly.csv")
    # correlations (levels and 12-month differences), only where both exist
    stats = {}
    for other in ["anch_ais", "portcalls"]:
        if other in mon:
            m = mon[["anch_sar", other]].dropna()
            stats[f"corr_anch_sar_{other}"] = (
                float(m.corr().iloc[0, 1]) if len(m) > 3 else None
            )
            stats[f"n_months_{other}"] = len(m)
    if "anch_ais" in pp:
        q = pp[["anch_sar", "anch_ais"]].dropna()
        stats["corr_pass_level_anch_sar_ais"] = float(q.corr().iloc[0, 1])
        stats["n_passes_with_ais"] = len(q)
    (out / f"index_{a.port}_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    _fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    ax[0].plot(
        mon.index,
        mon.anch_sar,
        label=f"SAR ({a.det_label}, score≥{a.thr:g})",
        color="#1f77b4",
    )
    if "anch_ais" in mon:
        ax[0].plot(mon.index, mon.anch_ais, label="AIS vessels ≥50 m", color="#ff7f0e")
    ax[0].set_ylabel("vessels per pass\nnearshore+open")
    ax[0].legend(fontsize=8)
    ax[0].set_title(
        f"{a.port}: anchorage-zone vessel counts (monthly mean of per-pass counts)"
    )
    ax[1].plot(
        mon.index,
        mon.sar_berth,
        color="#1f77b4",
        label=f"SAR berth ({a.det_label})",
    )
    if "ais_berth" in mon:
        ax[1].plot(
            mon.index, mon.ais_berth, color="#ff7f0e", label="AIS ≥50 m in quay band"
        )
    ax[1].set_ylabel("vessels per pass\nberth")
    ax[1].legend(fontsize=8)
    ax[2].plot(
        mon.index, mon.portcalls, color="#2ca02c", label="PortWatch port calls (all)"
    )
    ax[2].set_ylabel("port calls / month")
    ax[2].legend(fontsize=8)
    for x in ax:
        x.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / f"index_{a.port}.png", dpi=110)


if __name__ == "__main__":
    main()
