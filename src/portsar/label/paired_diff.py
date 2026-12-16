"""Paired bootstrap (over test passes) of metric differences between detectors.

Uses each detector's val-chosen threshold from compare_detectors' test_metrics.csv; resamples the
same passes for both detectors, so pass-level difficulty cancels.
"""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from portsar.label.compare_detectors import MIN_LEN, assign_zone, match_all
from portsar.label.eval_vs_ais import load_zone

ZONES = {"all": None, "berth": 1, "nearshore": 2, "open": 3}


def per_pass_counts(rm, dm, zone):
    r = rm[(rm.length >= MIN_LEN) & ((rm.zone == zone) if zone else True)]
    d = dm[(dm.zone == zone) if zone else np.ones(len(dm), bool)]
    a = r.groupby("pass_id").matched.agg(tp_r="sum", n_r="size")
    b = d.groupby("pass_id").matched.agg(tp_d="sum", n_d="size")
    return a.join(b, how="outer").fillna(0)


def f1_from(c):
    rec = c.tp_r.sum() / max(c.n_r.sum(), 1)
    prec = c.tp_d.sum() / max(c.n_d.sum(), 1)
    return 2 * rec * prec / (rec + prec) if rec + prec else 0.0, rec, prec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--det", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", help="a:b pairs; default all pairs")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = pd.read_parquet(a.labels)
    sp = pd.read_parquet(a.labels.replace(".parquet", "_passes.parquet"))
    pids = sorted(set(sp[sp.split == "test"].pass_id))
    zones, tr = load_zone(a.zones)
    thr = (
        pd.read_csv(a.thresholds)
        .drop_duplicates("detector")
        .set_index("detector")
        .thr_from_val
    )
    counts = {}
    for spec in a.det:
        name, rest = spec.split("=", 1)
        path, _, scol = rest.partition(":")
        d = pd.read_parquet(path)
        d["score"] = d[scol or "score"].astype(float)
        d = assign_zone(d[d.pass_id.isin(pids)], zones, tr)
        rm, dm = match_all(lab[lab.pass_id.isin(pids)], d, thr[name])
        counts[name] = {
            z: per_pass_counts(rm, dm, zc).reindex(pids, fill_value=0)
            for z, zc in ZONES.items()
        }
    pairs = (
        [tuple(p.split(":")) for p in a.pairs]
        if a.pairs
        else list(combinations(counts, 2))
    )
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(pids), (a.n_boot, len(pids)))
    out = []
    for x, y in pairs:
        for z in ZONES:
            cx, cy = counts[x][z], counts[y][z]
            obs = f1_from(cx)[0] - f1_from(cy)[0]
            bs = np.array(
                [f1_from(cx.iloc[i])[0] - f1_from(cy.iloc[i])[0] for i in idx]
            )
            out.append(
                {
                    "a": x,
                    "b": y,
                    "zone": z,
                    "f1_diff": obs,
                    "lo": float(np.percentile(bs, 2.5)),
                    "hi": float(np.percentile(bs, 97.5)),
                    "p_le_0": float((bs <= 0).mean()),
                }
            )
    df = pd.DataFrame(out)
    df.to_csv(a.out, index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
