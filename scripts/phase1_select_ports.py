"""Phase 1 port selection and port-level split, fixed by rule before any Phase 1 result exists.

Rule (DECISIONS 2026-12-11):
- US: the 12 largest ports by PortWatch cargo-vessel calls (container+dry bulk+general cargo+RoRo+
  tanker), plus Oakland and Tacoma for Pacific coverage (otherwise only LA/LB is on the Pacific).
- Denmark (DMA AIS, gives antenna offsets): the 4 largest by the same count.
- Port split: LA/LB is train (used in Phase 0 development). Among the other US ports, 3 test and
  2 val ports are drawn uniformly at random with numpy seed 20261211. All Danish ports are a
  geographic-shift test set (no Danish data in training).
"""
import numpy as np
import pandas as pd

d = pd.read_parquet("data/processed/portwatch/ports_meta_usa_dnk.parquet")
d["cargo"] = d[["vessel_count_container", "vessel_count_dry_bulk", "vessel_count_general_cargo",
                "vessel_count_RoRo", "vessel_count_tanker"]].sum(axis=1)
us = d[d.ISO3 == "USA"].sort_values("cargo", ascending=False)
sel = pd.concat([us.head(12), us[us.portname.isin(["Oakland", "Tacoma"])]])
dk = d[d.ISO3 == "DNK"].sort_values("cargo", ascending=False).head(4)
rng = np.random.default_rng(20261211)
others = sorted(p for p in sel.portid if p != "port664")
draw = list(rng.permutation(others))
test, val = draw[:3], draw[3:5]
sel = sel.assign(country="USA", split=["train"] * len(sel), ais="marinecadastre")
sel.loc[sel.portid.isin(test), "split"] = "test"
sel.loc[sel.portid.isin(val), "split"] = "val"
dk = dk.assign(country="DNK", split="test_geo", ais="dma")
out = pd.concat([sel, dk])[["portid", "portname", "country", "lat", "lon", "cargo",
                           "vessel_count_container", "vessel_count_tanker", "split", "ais"]]
out.to_csv("configs/phase1/ports.csv", index=False)
print(out.to_string(index=False))
