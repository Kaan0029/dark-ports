"""Detection-minus-AIS position offsets for matched stationary vessels, by orbit direction.

Elevated superstructure is displaced toward the sensor (layover), so the offset should flip sign
in x between ascending (sensor to the west at LA/LB, looking east) and descending passes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portsar.label.match import match


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = pd.read_parquet(a.labels)
    meta = pd.read_parquet(a.labels.replace(".parquet", "_passes.parquet"))[
        ["pass_id", "orbit_state"]
    ]
    det = pd.read_parquet(a.det)
    det = det[det[a.score_col] >= a.thr]
    dg = dict(tuple(det.groupby("pass_id")))
    rows = []
    for pid, r in lab[(lab.sog < 0.5) & (lab.length >= 50)].groupby("pass_id"):
        d = dg.get(pid)
        if d is None:
            continue
        ri, di, _ = match(r[["x", "y"]].to_numpy(), d[["x", "y"]].to_numpy())
        rows.append(
            pd.DataFrame(
                {
                    "pass_id": pid,
                    "dx": d.x.to_numpy()[di] - r.x.to_numpy()[ri],
                    "dy": d.y.to_numpy()[di] - r.y.to_numpy()[ri],
                    "length": r.length.to_numpy()[ri],
                }
            )
        )
    m = pd.concat(rows).merge(meta, on="pass_id")
    out = {}
    for o, g in m.groupby("orbit_state"):
        out[o] = {
            "n": len(g),
            "median_dx_m": float(g.dx.median()),
            "median_dy_m": float(g.dy.median()),
            "mad_dx_m": float((g.dx - g.dx.median()).abs().median()),
            "boot95_median_dx": [
                float(
                    np.percentile(
                        [
                            g.dx.sample(len(g), replace=True, random_state=i).median()
                            for i in range(300)
                        ],
                        q,
                    )
                )
                for q in (2.5, 97.5)
            ],
        }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
