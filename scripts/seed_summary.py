"""Seed mean/sd for near-shore variants from results/phase0/compare_lalb (test 2024)."""
import json
import re

import pandas as pd

O = "results/phase0/compare_lalb"
m = pd.read_csv(f"{O}/test_metrics.csv")
r = pd.read_csv(f"{O}/test_recall_by_length.csv")
bv = json.load(open(f"{O}/berth_variation_test.json"))
rows = []
for det in m.detector.unique():
    v = re.match(r"(nsA_vvvh|nsB_vv)(_s\d)?$", det)
    if not v:
        continue
    seed = int(v.group(2)[2:]) if v.group(2) else 0
    g = m[m.detector == det].set_index("zone")
    rows.append(
        {
            "variant": v.group(1), "seed": seed, "detector": det,
            "f1_all": g.loc["all", "f1"], "f1_berth": g.loc["berth", "f1"],
            "recall_berth": g.loc["berth", "recall"],
            "recall_berth_ge150": r[(r.detector == det) & (r.zone == "berth") & (r.min_len_m == 150)].recall.item(),
            "within_cell_corr": bv[det]["corr_within_cell_twoway"],
        }
    )
d = pd.DataFrame(rows).sort_values(["variant", "seed"])
d.to_csv(f"{O}/seed_runs.csv", index=False)
cols = ["f1_all", "f1_berth", "recall_berth", "recall_berth_ge150", "within_cell_corr"]
s = d.groupby("variant")[cols].agg(["mean", "std", "count"]).round(4)
s.columns = [f"{a}_{b}" for a, b in s.columns]
s.to_csv(f"{O}/seed_summary.csv")
print(d.round(4).to_string(index=False))
print(s.T.to_string())
