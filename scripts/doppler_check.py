"""Empirical check of the moving-target azimuth shift (portsar.label.doppler) at LA/LB.

Moving AIS vessels (SOG ≥ 2 kn, length ≥ 50 m, open + nearshore zones, pre-holdout passes) are
matched to the nearest xView3 off-the-shelf detection (score ≥ 0.3) within 800 m. The observed
offset (detection − AIS) minus the per-orbit-direction median offset of stationary vessels
(layover/geolocation bias) is compared with the predicted Doppler shift. Prints slope and R² of
observed-on-predicted along the flight direction; saves a scatter plot.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from portsar.label.doppler import azimuth_shift, track_heading_deg


def compute():
    """Predicted and observed along-track offsets of matched moving vessels, plus summary stats."""
    L = pd.read_parquet("data/processed/labels/lalb_ais_labels.parquet")
    P = pd.read_parquet("data/processed/labels/lalb_ais_labels_passes.parquet")
    D = pd.read_parquet("data/processed/det/xv3_offshelf_lalb_all.parquet")
    D = D[D.score >= 0.3]
    L = L.merge(P[["pass_id", "orbit_state"]], on="pass_id")
    L = L[(L.length >= 50) & L.zone.isin([2, 3])]
    LAT = 33.7
    rows = []
    for pid, g in L.groupby("pass_id"):
        d = D[D.pass_id == pid]
        if len(d) == 0:
            continue
        dist, j = cKDTree(d[["x", "y"]].to_numpy()).query(g[["x", "y"]].to_numpy())
        ok = dist <= 800
        gg = g[ok].copy()
        gg["dx"] = d.x.to_numpy()[j[ok]] - gg.x.to_numpy()
        gg["dy"] = d.y.to_numpy()[j[ok]] - gg.y.to_numpy()
        rows.append(gg)
    M = pd.concat(rows)
    M["asc"] = M.orbit_state == "ascending"
    still = M[M.sog < 0.5]
    bias = still.groupby("asc")[["dx", "dy"]].median()
    print("stationary median offset (m):\n", bias.round(1))
    mv = M[M.sog >= 2].copy()
    mv[["dx", "dy"]] -= bias.reindex(mv.asc.to_numpy()).to_numpy()
    px, py = azimuth_shift(mv.sog.to_numpy(), mv.cog.to_numpy(), mv.asc.to_numpy(), LAT)
    hd = np.deg2rad(np.where(mv.asc, track_heading_deg(LAT, True), track_heading_deg(LAT, False)))
    fx, fy = np.sin(hd), np.cos(hd)
    obs = mv.dx * fx + mv.dy * fy
    pred = px * fx + py * fy
    k = np.abs(obs) < 600
    slope, icpt = np.polyfit(pred[k], obs[k], 1)
    r2 = np.corrcoef(pred[k], obs[k])[0, 1] ** 2
    resid_before = np.median(np.hypot(mv.dx[k], mv.dy[k]))
    resid_after = np.median(np.hypot(mv.dx[k] - px[k], mv.dy[k] - py[k]))
    print(f"moving matched: {k.sum()}  slope {slope:.3f}  intercept {icpt:.1f} m  R² {r2:.3f}")
    print(f"median |offset| before {resid_before:.1f} m, after correction {resid_after:.1f} m")
    return pred[k], obs[k], {"n": int(k.sum()), "slope": slope, "intercept_m": icpt, "r2": r2,
                             "median_abs_offset_before_m": resid_before, "median_abs_offset_after_m": resid_after}


if __name__ == "__main__":
    pred, obs, st = compute()
    slope, r2 = st["slope"], st["r2"]
    plt.figure(figsize=(5, 5))
    plt.scatter(pred, obs, s=3, alpha=0.3)
    lim = [-600, 600]
    plt.plot(lim, lim, "k--", lw=1)
    plt.xlabel("predicted azimuth shift (m)")
    plt.ylabel("observed along-track offset (m)")
    plt.title(f"LA/LB moving vessels, n={st['n']}, slope {slope:.2f}, R² {r2:.2f}")
    plt.xlim(lim)
    plt.ylim(lim)
    plt.tight_layout()
    plt.savefig("results/phase1/doppler_check_lalb.png", dpi=150)
    pd.DataFrame([st]).to_csv("results/phase1/doppler_check_lalb.csv", index=False)
