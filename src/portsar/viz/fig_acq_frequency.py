"""Figure + table: Sentinel-1 passes per month per pilot port, by platform (Phase 0 step 2)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from portsar.aoi.config import REPO, load_ports

# Era boundaries: S1B failure date (ESA), then first S1C / first S1D / last S1A pass observed in
# the pilot schedules (data-driven, see results/phase0/s1_schedule_summary.json).
EVENTS = {
    "S1B failure": "2021-12-23",
    "first S1C": "2025-03-28",
    "first S1D": "2026-05-12",
    "last S1A": "2026-06-28",
}


def load(min_cover: float = 0.3) -> pd.DataFrame:
    dfs = []
    for k in load_ports():
        p = pd.read_parquet(REPO / f"data/processed/s1_schedule/{k}_passes.parquet")
        dfs.append(p[p.aoi_cover_frac >= min_cover])
    df = pd.concat(dfs)
    df["month"] = df.sensing_start.dt.tz_localize(None).dt.to_period("M")
    return df


def main() -> None:
    df = load()
    ports = load_ports()
    tab = df.groupby(["port", "month"]).size().unstack(0).fillna(0).astype(int)
    tab = tab.reindex(
        pd.period_range(tab.index.min(), tab.index.max(), freq="M"), fill_value=0
    )
    out = REPO / "results/phase0"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "s1_passes_per_month.csv")
    era = pd.cut(
        df.sensing_start.dt.tz_localize(None),
        bins=pd.to_datetime(
            ["2016-01-01", "2021-12-23", "2025-03-28", "2026-06-29", "2030-01-01"]
        ),
        labels=["A+B", "A only", "A+C(+D)", "C+D"],
    )
    per_era = (
        df.assign(era=era)
        .groupby(["port", "era"], observed=True)
        .agg(passes=("pass_id", "size"), months=("month", "nunique"))
    )
    per_era["per_month"] = (per_era.passes / per_era.months).round(2)
    per_era.to_csv(out / "s1_passes_per_month_by_era.csv")
    summary = {
        k: {
            "passes_total": int((df.port == k).sum()),
            "first": str(df[df.port == k].sensing_start.min()),
            "last": str(df[df.port == k].sensing_start.max()),
            "platforms": df[df.port == k].platform.value_counts().to_dict(),
            "rel_orbits": df[df.port == k].relative_orbit.value_counts().to_dict(),
        }
        for k in ports
    }
    (out / "s1_schedule_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print(per_era)

    fig, axes = plt.subplots(len(ports), 1, figsize=(11, 2.4 * len(ports)), sharex=True)
    for ax, (k, port) in zip(axes, ports.items(), strict=True):
        sub = df[df.port == k]
        piv = sub.groupby(["month", "platform"]).size().unstack(fill_value=0)
        piv = piv.reindex(tab.index, fill_value=0)
        x = piv.index.to_timestamp()
        bottom = None
        for plat, grey in zip(
            sorted(piv.columns), ["0.15", "0.45", "0.65", "0.85"], strict=False
        ):
            ax.bar(
                x,
                piv[plat],
                width=25,
                bottom=bottom,
                color=grey,
                label=plat,
                edgecolor="none",
            )
            bottom = piv[plat] if bottom is None else bottom + piv[plat]
        for name, d in EVENTS.items():
            ax.axvline(pd.Timestamp(d), color="k", ls="--", lw=0.8)
            ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.9, " " + name, fontsize=7)
        ax.set_ylabel("passes / month")
        ax.set_title(port.name, fontsize=10, loc="left")
    axes[0].legend(ncol=4, fontsize=7, loc="upper left")
    fig.tight_layout()
    (REPO / "paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPO / "paper/figures/acq_frequency.png", dpi=150)
    fig.savefig(out / "acq_frequency.png", dpi=110)


if __name__ == "__main__":
    main()
