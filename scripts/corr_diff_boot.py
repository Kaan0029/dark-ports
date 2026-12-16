"""Moving-block bootstrap (6-month blocks) of differences between SAR-index correlations with GFW
cargo presence, Ningbo, levels and first differences (levels use months 2..78 so both share one sample). Exploratory (post hoc)."""
import numpy as np
import pandas as pd

m = pd.read_csv("results/phase0/gfw_validation/ningbo_monthly.csv").sort_values("date").reset_index(drop=True)
# first differences are taken once on the original series, so block joins do not create fake changes
cols = ["sar_cfar", "sar_nsA", "sar_xv3", "gfw_cargo_mean"]
m = pd.concat([m[cols], m[cols].diff().add_suffix("_d")], axis=1).iloc[1:].reset_index(drop=True)
rng = np.random.default_rng(0)
B, L, n = 5000, 6, len(m)


def cors(d):
    out = {}
    for k in ("cfar", "nsA", "xv3"):
        out[k] = np.corrcoef(d[f"sar_{k}"], d.gfw_cargo_mean)[0, 1]
        out[k + "_d"] = np.corrcoef(d[f"sar_{k}_d"], d.gfw_cargo_mean_d)[0, 1]
    return out


rows = []
for _ in range(B):
    st = rng.integers(0, n - L + 1, size=int(np.ceil(n / L)))
    idx = np.concatenate([np.arange(s, s + L) for s in st])[:n]
    rows.append(cors(m.iloc[idx].reset_index(drop=True)))
b = pd.DataFrame(rows)
pt = cors(m)
res = []
for a, c in (("nsA", "cfar"), ("nsA", "xv3"), ("cfar", "xv3")):
    for suf, lab in (("", "levels"), ("_d", "changes")):
        d = b[a + suf] - b[c + suf]
        res.append({"pair": f"{a}-{c}", "measure": lab, "diff": pt[a + suf] - pt[c + suf],
                    "lo": d.quantile(0.025), "hi": d.quantile(0.975)})
r = pd.DataFrame(res).round(3)
r.to_csv("results/phase0/gfw_validation/ningbo_corr_diff_blockboot.csv", index=False)
print(r.to_string(index=False))
