"""Fair detector comparison against AIS on a time split.

All detectors are scored against the same AIS reference (portsar.train.build_labels output:
AIS vessels aligned to pass mid-time, zones v3, non-land). For each detector the score threshold
is chosen on the val split (2023) to maximise F1 (recall of AIS vessels >= MIN_LEN m vs
AIS-precision of all detections, all zones) and then applied unchanged to the test split (2024).

AIS-precision is a lower bound on true precision: a real vessel without AIS counts as a false
positive. Recall is per AIS vessel >= MIN_LEN m. 95% CIs: bootstrap over passes.

usage: python -m portsar.label.compare_detectors --labels L.parquet --zones Z.tif \
           --det name=path.parquet[:scorecol] ... --out results/phase0/compare_lalb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portsar.label.eval_vs_ais import load_zone, xy_to_rc
from portsar.label.match import match

MIN_LEN = 50.0
LEN_BINS = (50.0, 100.0, 150.0)  # recall reported for AIS length >= each
ZN = {1: "berth", 2: "nearshore", 3: "open"}


def assign_zone(det: pd.DataFrame, zones, tr) -> pd.DataFrame:
    r, c = xy_to_rc(det.x, det.y, tr)
    ok = (r >= 0) & (r < zones.shape[0]) & (c >= 0) & (c < zones.shape[1])
    det = det[ok].copy()
    det["zone"] = zones[r[ok], c[ok]]
    return det[det.zone.isin(ZN)]


def match_all(
    ref: pd.DataFrame, det: pd.DataFrame, thr: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-pass Hungarian matching of det(score>=thr) to all AIS ref vessels."""
    d = det[det.score >= thr]
    dg = dict(tuple(d.groupby("pass_id")))
    rm, dm = [], []
    for pid, r in ref.groupby("pass_id"):
        dd = dg.get(pid, d.iloc[:0])
        ri, di, _ = match(r[["x", "y"]].to_numpy(), dd[["x", "y"]].to_numpy())
        a = np.zeros(len(r), bool)
        a[ri] = True
        b = np.zeros(len(dd), bool)
        b[di] = True
        rm.append(
            pd.DataFrame(
                {
                    "pass_id": pid,
                    "zone": r.zone.to_numpy(),
                    "length": r.length.to_numpy(),
                    "matched": a,
                }
            )
        )
        dm.append(
            pd.DataFrame({"pass_id": pid, "zone": dd.zone.to_numpy(), "matched": b})
        )
    return pd.concat(rm, ignore_index=True), pd.concat(dm, ignore_index=True)


def metrics(
    rm: pd.DataFrame, dm: pd.DataFrame, zone: int | None, min_len: float = MIN_LEN
) -> dict:
    r = rm[(rm.length >= min_len) & ((rm.zone == zone) if zone else True)]
    d = dm[(dm.zone == zone) if zone else np.ones(len(dm), bool)]
    rec = r.matched.mean() if len(r) else np.nan
    prec = d.matched.mean() if len(d) else np.nan
    f1 = 2 * rec * prec / (rec + prec) if rec + prec > 0 else 0.0
    return {
        "n_ais": len(r),
        "n_det": len(d),
        "recall": rec,
        "ais_precision": prec,
        "f1": f1,
    }


def boot_ci(rm, dm, zone, n=500, seed=0, min_len=MIN_LEN):
    rng = np.random.default_rng(seed)
    passes = rm.pass_id.unique()
    rg = {k: v for k, v in rm.groupby("pass_id")}
    dg = {k: v for k, v in dm.groupby("pass_id")}
    out = []
    for _ in range(n):
        s = rng.choice(passes, len(passes))
        r = pd.concat([rg[p] for p in s])
        d = (
            pd.concat([dg[p] for p in s if p in dg])
            if any(p in dg for p in s)
            else dm.iloc[:0]
        )
        out.append(metrics(r, d, zone, min_len))
    o = pd.DataFrame(out)
    return {
        f"{k}_lo": float(o[k].quantile(0.025))
        for k in ("recall", "ais_precision", "f1")
    } | {
        f"{k}_hi": float(o[k].quantile(0.975))
        for k in ("recall", "ais_precision", "f1")
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--det", nargs="+", required=True, help="name=path[:scorecol]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    lab = pd.read_parquet(a.labels)
    splits = pd.read_parquet(a.labels.replace(".parquet", "_passes.parquet"))
    zones, tr = load_zone(a.zones)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sweep_rows, test_rows, len_rows = [], [], []
    for spec in a.det:
        name, rest = spec.split("=", 1)
        path, _, scol = rest.partition(":")
        det = pd.read_parquet(path)
        det["score"] = det[scol or "score"].astype(float)
        det = assign_zone(det, zones, tr)
        res = {}
        for sp in ("val", "test"):
            pids = set(splits[splits.split == sp].pass_id) & set(det.pass_id.unique())
            # passes where the detector produced nothing still count (missing file = no run; skip)
            res[sp] = (
                lab[lab.pass_id.isin(pids)],
                det[det.pass_id.isin(pids)],
                len(pids),
            )
        ref_v, det_v, nv = res["val"]
        qs = np.unique(np.quantile(det_v.score, np.linspace(0.0, 0.995, 60)))
        best = None
        for t in qs:
            m = metrics(*match_all(ref_v, det_v, t), None)
            sweep_rows.append({"detector": name, "thr": t} | m)
            if best is None or m["f1"] > best[1]:
                best = (t, m["f1"])
        thr = float(best[0])
        ref_t, det_t, nt = res["test"]
        rm, dm = match_all(ref_t, det_t, thr)
        for zc, zname in [(None, "all")] + list(ZN.items()):
            m = metrics(rm, dm, zc) | boot_ci(rm, dm, zc, a.n_boot)
            test_rows.append(
                {
                    "detector": name,
                    "thr_from_val": thr,
                    "zone": zname,
                    "n_val_passes": nv,
                    "n_test_passes": nt,
                }
                | m
            )
            for L in LEN_BINS:
                mL = metrics(rm, dm, zc, L) | boot_ci(rm, dm, zc, a.n_boot, min_len=L)
                len_rows.append(
                    {"detector": name, "zone": zname, "min_len_m": L}
                    | {k: mL[k] for k in ("n_ais", "recall", "recall_lo", "recall_hi")}
                )
        print(
            json.dumps(
                {
                    "detector": name,
                    "thr": thr,
                    "val_f1": best[1],
                    "n_val": nv,
                    "n_test": nt,
                }
            ),
            flush=True,
        )
    pd.DataFrame(sweep_rows).to_csv(out / "val_sweep.csv", index=False)
    pd.DataFrame(len_rows).to_csv(out / "test_recall_by_length.csv", index=False)
    t = pd.DataFrame(test_rows)
    t.to_csv(out / "test_metrics.csv", index=False)
    print(
        t[
            [
                "detector",
                "zone",
                "thr_from_val",
                "n_ais",
                "n_det",
                "recall",
                "recall_lo",
                "recall_hi",
                "ais_precision",
                "f1",
            ]
        ]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
