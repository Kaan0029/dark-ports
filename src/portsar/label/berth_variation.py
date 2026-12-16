"""Does a detector track pass-to-pass changes in berth occupancy (not just where berths are)?

Quay band (zone 1) is split into CELL_M x CELL_M cells. For each (pass, cell): AIS vessels >= 50 m
and detections (score >= detector's val-chosen threshold). Report the correlation of detected vs
AIS counts (a) per pass over the whole berth zone, and (b) within cells after removing each cell's
mean (two-way demeaned: cell and pass means), on the test split. A pure location prior gives a
constant per cell -> within-cell correlation 0 by construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from portsar.label.compare_detectors import assign_zone
from portsar.label.eval_vs_ais import load_zone, xy_to_rc

CELL_M = 1000.0


def cell_ids(df, tr):
    r, c = xy_to_rc(df.x, df.y, tr)
    k = int(CELL_M / abs(tr.a))
    return (r // k) * 10_000 + (c // k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument(
        "--thresholds", required=True, help="test_metrics.csv from compare_detectors"
    )
    ap.add_argument("--det", nargs="+", required=True, help="name=path[:scorecol]")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    zones, tr = load_zone(a.zones)
    lab = pd.read_parquet(a.labels)
    sp = pd.read_parquet(a.labels.replace(".parquet", "_passes.parquet"))
    pids = sp[sp.split == a.split].pass_id
    thr = (
        pd.read_csv(a.thresholds)
        .drop_duplicates("detector")
        .set_index("detector")
        .thr_from_val
    )
    ref = lab[lab.pass_id.isin(pids) & (lab.zone == 1) & (lab.length >= 50)].copy()
    ref["cell"] = cell_ids(ref, tr)
    a_cnt = ref.groupby(["pass_id", "cell"]).size().rename("ais")
    cells = ref.cell.value_counts()
    cells = cells[cells >= 20].index  # cells that see ships
    res = {}
    for spec in a.det:
        name, rest = spec.split("=", 1)
        path, _, scol = rest.partition(":")
        d = pd.read_parquet(path)
        d["score"] = d[scol or "score"].astype(float)
        d = assign_zone(d[d.pass_id.isin(pids)], zones, tr)
        d = d[(d.zone == 1) & (d.score >= thr[name])]
        d["cell"] = cell_ids(d, tr)
        d_cnt = d.groupby(["pass_id", "cell"]).size().rename("det")
        idx = pd.MultiIndex.from_product(
            [pids.unique(), cells], names=["pass_id", "cell"]
        )
        m = pd.concat([a_cnt, d_cnt], axis=1).reindex(idx).fillna(0)
        pp = m.groupby("pass_id").sum()
        dm = (
            m
            - m.groupby("cell").transform("mean")
            - m.groupby("pass_id").transform("mean")
            + m.mean()
        )
        res[name] = {
            "corr_pass_level": float(pp.corr().iloc[0, 1]) if pp.det.std() > 0 else 0.0,
            "corr_within_cell_twoway": float(dm.corr().iloc[0, 1])
            if dm.det.std() > 1e-9
            else 0.0,
            "mean_abs_err_pass": float((pp.det - pp.ais).abs().mean()),
            "mean_ais_per_pass": float(pp.ais.mean()),
            "mean_det_per_pass": float(pp.det.mean()),
            "n_passes": len(pp),
            "n_cells": len(cells),
        }
        print(name, json.dumps(res[name]))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
