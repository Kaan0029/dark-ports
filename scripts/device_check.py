"""Compare detections of the same checkpoint run on CUDA (server) and MPS (Mac)."""
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

a = pd.read_parquet(sys.argv[1])  # cuda
b = pd.read_parquet(sys.argv[2])  # mps
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
sc = "score"
print("passes", a.pass_id.nunique(), b.pass_id.nunique())
for t in (0.1, thr, 0.5):
    na, nb = (a[sc] >= t).sum(), (b[sc] >= t).sum()
    print(f"thr {t}: n cuda {na}  n mps {nb}")
hit, dsc, dlen, n = 0, [], [], 0
for pid, ga in a[a[sc] >= thr].groupby("pass_id"):
    gb = b[b.pass_id == pid]
    n += len(ga)
    if not len(gb):
        continue
    d, j = cKDTree(gb[["row", "col"]].to_numpy()).query(ga[["row", "col"]].to_numpy())
    ok = d <= 2
    hit += ok.sum()
    dsc += list(np.abs(ga[sc].to_numpy()[ok] - gb[sc].to_numpy()[j[ok]]))
    if "length_m" in ga:
        dlen += list(np.abs(ga.length_m.to_numpy()[ok] - gb.length_m.to_numpy()[j[ok]]))
print(f"cuda dets >= {thr} with an MPS det within 2 px: {hit}/{n} = {hit / max(n, 1):.4f}")
print(f"|score diff| median {np.median(dsc):.4f}  p99 {np.percentile(dsc, 99):.4f}  max {np.max(dsc):.4f}")
if dlen:
    print(f"|length diff| m median {np.median(dlen):.2f}  p99 {np.percentile(dlen, 99):.2f}")
