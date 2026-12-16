"""Phase 1 dataset summary per AOI part: chips on disk (pre-holdout), labelled passes and AIS labels (stage A).
Run on the server: python scripts/phase1_dataset_summary.py <data/phase1> <out.csv>"""
import sys
from pathlib import Path

import pandas as pd

root, out = Path(sys.argv[1]), sys.argv[2]
boxes = pd.read_csv(root / "tables" / "boxes.csv")
rows = []
for b in boxes.itertuples():
    k = b[1]
    chips = list((root / "chips" / k).glob("*.tif"))
    lp = root / "labels" / f"{k}_labels_v2_passes.parquet"
    lf = root / "labels" / f"{k}_labels_v2.parquet"
    r = {"part": k, "chips": len(chips), "chip_gb": round(sum(f.stat().st_size for f in chips) / 1e9, 2)}
    if lp.exists():
        ps, lab = pd.read_parquet(lp), pd.read_parquet(lf, columns=["pass_id", "length", "moving", "zone"])
        r.update(port=ps.port.iloc[0], port_split=ps.port_split.iloc[0], labelled_passes=len(ps),
                 ais_labels=len(lab), ais_ge25m_stationary=int(((pd.to_numeric(lab.length, errors="coerce") >= 25)
                                                                & ~lab.moving.fillna(False).astype(bool)).sum()),
                 berth_frac=round(float((lab.zone == 1).mean()), 3))
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(df.to_string(index=False))
print("TOTAL chips", df.chips.sum(), "GB", round(df.chip_gb.sum(), 1), "labelled passes", int(df.labelled_passes.sum()),
      "AIS labels", int(df.ais_labels.sum()), "ports", boxes.port_main.nunique())
