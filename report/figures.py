"""Figures for the course report (report/main.tex). Every number plotted is read from results/ or data/.

    .venv/bin/python report/figures.py

Colours: fixed roles across all figures (validated categorical slots): ours = blue, CFAR = orange,
xView3 = aqua, image-free location prior = grey (a control, not a competitor).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
OUT = R / "report" / "figures"
FIG_SCALE = 1.0  # --slides: smaller canvas, same fonts -> larger text on a slide
SLIDES = False  # --slides: shorter panel titles and tick labels


def fs(w: float, h: float) -> tuple[float, float]:
    return (w * FIG_SCALE, h * FIG_SCALE)

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DET = {  # key in test_metrics.csv -> (label, colour)
    "xv3_offshelf": ("xView3 1st place (off the shelf)", AQUA),
    "cfar": ("CFAR", ORANGE),
    "location_prior": ("Location prior (no image)", GREY),
    "nsA_vvvh": ("Ours (U-Net, VV+VH)", BLUE),
}

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def phase0_bars() -> None:
    m = pd.read_csv(R / "results/phase0/compare_lalb/test_metrics.csv")
    zones = ["berth", "nearshore", "open", "all"]
    fig, axes = plt.subplots(1, 2, figsize=fs(6.75, 1.9), sharey=True)
    for ax, metric, title in [(axes[0], "recall", "Recall of AIS vessels ≥ 50 m"),
                              (axes[1], "f1", "F1 against AIS")]:
        w = 0.19
        for i, (k, (lab, col)) in enumerate(DET.items()):
            d = m[m.detector == k].set_index("zone").loc[zones]
            x = np.arange(len(zones)) + (i - 1.5) * (w + 0.015)
            ax.bar(x, d[metric], w, color=col, label=lab.split(" (")[0] if SLIDES else lab, zorder=2)
            ax.errorbar(x, d[metric], yerr=[d[metric] - d[f"{metric}_lo"], d[f"{metric}_hi"] - d[metric]],
                        fmt="none", ecolor=INK, elinewidth=0.6, capsize=0, zorder=3)
            if k == "nsA_vvvh":
                for xi, v in zip(x, d[metric], strict=True):
                    ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ticks = ["berth", "near-\nshore", "open", "all"] if SLIDES else ["berth", "near-shore", "open water", "all zones"]
        ax.set_xticks(range(len(zones)), ticks)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=8, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.tick_params(axis="x", length=0)
    axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(1.03, -0.27 if SLIDES else -0.13), fontsize=7, handlelength=1.0,
                   columnspacing=1.2)
    fig.savefig(OUT / "phase0_bars.pdf")
    plt.close(fig)


SHORT = {"xv3_offshelf": "xView3 (off the shelf)", "cfar": "CFAR", "nsA_vvvh": "Ours"}


def gallery() -> None:
    import rasterio

    pid, (r0, r1, c0, c1) = "S1A_56143_450288", (330, 830, 440, 1100)
    m = pd.read_csv(R / "results/phase0/compare_lalb/test_metrics.csv").drop_duplicates("detector")
    thr = m.set_index("detector").thr_from_val  # noqa: F841 - used inside the query strings below
    lab = pd.read_parquet(R / "data/processed/labels/lalb_ais_labels.parquet")
    lab = lab[(lab.pass_id == pid) & (pd.to_numeric(lab.length, errors="coerce") >= 50)]
    dets = {
        "xv3_offshelf": pd.read_parquet(R / "data/processed/det/xv3_offshelf_lalb_all.parquet").query("score >= @thr.xv3_offshelf"),
        "cfar": pd.read_parquet(R / "data/processed/det/cfar/lalb_v3.parquet").query("cfar_z >= @thr.cfar"),
        "nsA_vvvh": pd.read_parquet(R / "data/processed/det/nearshore/nsA_vvvh_r34/detections.parquet").query("score >= @thr.nsA_vvvh"),
    }
    with rasterio.open(R / "data/interim/chips/lalb" / f"{pid}.tif") as s:
        vv = s.read(1)[r0:r1, c0:c1].astype(float) / 100
    vv[vv < -100] = np.nan
    fig, axes = plt.subplots(1, 3, figsize=fs(6.75, 1.95))
    for ax, k in zip(axes, ["xv3_offshelf", "cfar", "nsA_vvvh"], strict=True):
        ax.imshow(vv, cmap="gray", vmin=-25, vmax=5, interpolation="nearest")
        g = lab[lab.row.between(r0, r1) & lab.col.between(c0, c1)]
        ax.scatter(g.col - c0, g.row - r0, s=26, facecolors="none", edgecolors="#f2a600", linewidths=0.8,
                   label="AIS vessel ≥ 50 m")
        d = dets[k]
        d = d[(d.pass_id == pid) & d.row.between(r0, r1) & d.col.between(c0, c1)]
        ax.scatter(d.col - c0, d.row - r0, s=9, marker="x", color="#33d6ff", linewidths=0.8, label="detection")
        ax.set_title(f"{SHORT[k].split(' (')[0] if SLIDES else SHORT[k]}: {len(d)} detections", fontsize=7.5, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].legend(loc="lower left", fontsize=6, frameon=True, facecolor="black", labelcolor="white",
                   framealpha=0.6, borderpad=0.3, handletextpad=0.3)
    axes[2].plot([c1 - c0 - 120, c1 - c0 - 20], [r1 - r0 - 20] * 2, color="white", lw=1.5)
    axes[2].text(c1 - c0 - 70, r1 - r0 - 28, "1 km", color="white", fontsize=6, ha="center")
    fig.subplots_adjust(wspace=0.03)
    fig.savefig(OUT / "gallery.pdf", dpi=300)
    plt.close(fig)


def anchorage_index() -> None:
    d = pd.read_csv(R / "results/phase0/index_lalb_monthly.csv", parse_dates=["month"])
    d = d[d.month < "2025-07-01"]  # holdout
    fig, ax = plt.subplots(figsize=fs(3.25, 1.75))
    ax.plot(d.month, d.anch_sar, color=BLUE, lw=1.4)
    a = d.dropna(subset=["anch_ais"])
    ax.plot(a.month, a.anch_ais, color=ORANGE, lw=1.4)
    ax.text(pd.Timestamp("2022-05-01"), 39, "radar (xView3 detector)", color=INK, fontsize=7)
    ax.text(pd.Timestamp("2023-01-01"), 7, "AIS vessels ≥ 50 m", color=INK, fontsize=7)
    ax.axvline(pd.Timestamp("2021-11-15"), color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(pd.Timestamp("2022-01-10"), 60, "Nov 2021 queuing rule:\nships wait offshore", fontsize=6.5, color=INK2, va="top")
    ax.set_ylabel("vessels per pass\n(anchorage + near-shore)")
    ax.set_ylim(0, 62)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    fig.savefig(OUT / "index_lalb.pdf")
    plt.close(fig)


def transfer() -> None:
    d = pd.read_csv(R / "results/phase1/teacher_compare_r0_r1.csv")
    d = d[(d.period == "all") & (d.zone == "berth")]
    ports = [("houston", "Houston"), ("port_everglades", "Port Everglades"), ("oakland", "Oakland")]
    runs = [("nsA_vvvh_r34", "trained on LA/LB only", ORANGE), ("r1_vvvh_r34_s0", "trained on 9 ports", BLUE)]
    fig, axes = plt.subplots(1, 3, figsize=fs(6.75, 1.85), sharey=True)
    for ax, (k, name) in zip(axes, ports, strict=True):
        for run, lab, col in runs:
            g = d[(d.part == k) & (d.run == run)]
            rec = g[g.len_bin == ">=100"].set_index("thr").recall
            fp = g[g.len_bin == "unmatched_det_per_pass"].set_index("thr").recall
            ax.plot(fp.loc[rec.index], rec, "-o", color=col, ms=3.5, lw=1.4,
                    label=lab.replace("trained on ", "") if SLIDES else lab,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xscale("log")
        ax.set_title(name, fontsize=8, color=INK)
        if not SLIDES or k == "port_everglades":
            ax.set_xlabel("unmatched detections per pass (log)")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("berth recall,\nAIS ships ≥ 100 m")
    axes[0].legend(fontsize=7, loc="upper left", handlelength=1.2)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(OUT / "transfer.pdf")
    plt.close(fig)


def doppler() -> None:
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("doppler_check", R / "scripts/doppler_check.py")
    mod = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    os.chdir(R)  # the script reads data/ relative to the repo root
    try:
        spec.loader.exec_module(mod)
        pred, obs, st = mod.compute()
    finally:
        os.chdir(cwd)
    fig, ax = plt.subplots(figsize=fs(3.25, 2.3))
    ax.scatter(pred, obs, s=2.5, color=BLUE, alpha=0.35, linewidths=0)
    lim = [-600, 600]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(-520, -580, "y = x", color=INK2, fontsize=7)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted Doppler shift (m)")
    ax.set_ylabel("observed along-track offset (m)")
    xy = (20, -330) if SLIDES else (-580, 520)
    ax.text(*xy, f"n = {st['n']} moving ships\nslope {st['slope']:.2f}, R² = {st['r2']:.2f}",
            fontsize=7, color=INK, va="top")
    ax.grid(True, color=GRID, lw=0.6)
    fig.savefig(OUT / "doppler.pdf", dpi=300)
    plt.close(fig)


def zones_fig() -> None:
    """Why a standard land mask fails at berths: Otsu on the p10 composite vs dark frequency + quay band."""
    import rasterio
    from matplotlib.colors import ListedColormap

    r0, r1, c0, c1 = 330, 830, 440, 1100  # same window as the gallery
    with rasterio.open(R / "data/processed/zones/lalb_zones_composite.tif") as s:
        p10, water_v1 = s.read(1)[r0:r1, c0:c1], s.read(3)[r0:r1, c0:c1]
    with rasterio.open(R / "data/processed/zones/lalb_zones_v2_composite.tif") as s:
        dark = s.read(4)[r0:r1, c0:c1]
    with rasterio.open(R / "data/processed/zones/lalb_zones_v3.tif") as s:
        z3 = s.read(1)[r0:r1, c0:c1]
    lab = pd.read_parquet(R / "data/processed/labels/lalb_ais_labels.parquet")
    lab = lab[(lab.split == "test") & (pd.to_numeric(lab.length, errors="coerce") >= 100) & (lab.sog < 0.5)]
    lab = lab[lab.row.between(r0, r1 - 1) & lab.col.between(c0, c1 - 1)]
    rr, cc = (lab.row - r0).to_numpy(int), (lab.col - c0).to_numpy(int)
    fig, axes = plt.subplots(1, 3, figsize=fs(6.75, 1.95))
    ax = axes[0]
    ax.imshow(p10, cmap="gray", vmin=-25, vmax=5)
    ax.imshow(np.ma.masked_where(water_v1 > 0, np.ones_like(p10)), cmap=ListedColormap(["#257de0"]), alpha=0.35)
    on_land = water_v1[rr, cc] == 0
    ax.scatter(cc[on_land], rr[on_land], s=2, color="#ec4647", linewidths=0)
    ax.scatter(cc[~on_land], rr[~on_land], s=2, color="#f2a600", linewidths=0)
    ax.set_title(f"(a) Otsu: {on_land.mean():.0%} on land" if SLIDES else f"(a) Otsu land mask: {on_land.mean():.0%} of ships on land",
                 fontsize=7.5, color=INK)
    ax = axes[1]
    ax.imshow(dark, cmap="viridis", vmin=0, vmax=0.3)
    ax.set_title("(b) share dark" if SLIDES else "(b) share of passes a pixel is dark", fontsize=7.5, color=INK)
    ax = axes[2]
    zc = ListedColormap(["#d9d9d9", "#f47230", "#33d6ff", "#00b894"])
    ax.imshow(np.where(z3 > 3, 0, z3), cmap=zc, vmin=0, vmax=3, interpolation="nearest")
    on_land3 = z3[rr, cc] == 0
    ax.scatter(cc, rr, s=2, color=INK, linewidths=0)
    ax.set_title(f"(c) ours: {on_land3.mean():.0%} on land" if SLIDES else f"(c) final zones: {on_land3.mean():.0%} of ships on land",
                 fontsize=7.5, color=INK)
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(wspace=0.03)
    fig.savefig(OUT / "zones.pdf", dpi=300)
    plt.close(fig)
    return on_land.mean(), on_land3.mean(), len(lab), lab.pass_id.nunique()


def ports_table() -> None:
    """LaTeX table: Phase 1 ports, split, passes and AIS labels (results/phase1/dataset_summary.csv)."""
    d = pd.read_csv(R / "results/phase1/dataset_summary.csv")
    names = {"lalb": "Los Angeles/Long Beach", "houston": "Houston", "oakland": "Oakland",
             "port_everglades": "Port Everglades", "new_orleans": "New Orleans", "nynj": "New York/New Jersey",
             "baltimore": "Baltimore", "savannah": "Savannah", "south_louisiana": "South Louisiana",
             "tacoma": "Tacoma", "virginia": "Virginia", "charleston": "Charleston",
             "corpus_christi": "Corpus Christi", "jacksonville": "Jacksonville", "esbjerg": "Esbjerg",
             "fredericia": "Fredericia", "copenhagen": "Copenhagen", "aarhus": "Aarhus"}
    d["port_main"] = d.part.str.replace(r"_anch\d$", "", regex=True)
    split = {"houston": "test", "oakland": "test", "port_everglades": "test", "new_orleans": "val",
             "nynj": "val", "esbjerg": "test (DK)", "fredericia": "test (DK)", "copenhagen": "test (DK)",
             "aarhus": "test (DK)"}
    g = d.groupby("port_main", sort=False).agg(areas=("part", "size"), scenes=("chips", "sum"),
                                               passes=("labelled_passes", "max"), labels=("ais_labels", "sum"))
    lines = []
    for k, r in g.iterrows():
        lab = f"{int(r.labels):,}" if r.labels > 0 else "--"
        lines.append(f"{names[k]} & {split.get(k, 'train')} & {int(r.areas)} & {int(r.scenes):,} & {lab} \\\\")
    tot = f"Total & & {int(g.areas.sum())} & {int(g.scenes.sum()):,} & {int(g.labels.sum()):,} \\\\"
    (R / "report" / "generated").mkdir(exist_ok=True)
    body = "\n".join(lines) + "\n\\midrule\n" + tot + "\n"
    (R / "report/generated/ports_table.tex").write_text(
        "\\begin{tabular}{@{}llrrr@{}}\n\\toprule\nPort & Split & Areas & Chips & AIS labels \\\\\n\\midrule\n"
        + body + "\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    import sys

    if "--slides" in sys.argv:
        FIG_SCALE, OUT, SLIDES = 0.62, R / "presentation" / "figures", True
    OUT.mkdir(parents=True, exist_ok=True)
    phase0_bars()
    gallery()
    anchorage_index()
    transfer()
    doppler()
    print("zones: share on land (Otsu, final), n ships, n passes:", zones_fig())
    ports_table()
    print("figures in", OUT)
