"""Build the manifest for human verification of vessel labels (Phase 1 verified test set).

A *tile* is a TILE x TILE pixel window of one chip (10 m pixels). Tiles are sampled with a fixed seed,
stratified by where the vessel is: berth / nearshore / open water (from the v3 zone of an AIS label),
plus "detector-only" tiles centred on a detector hit with no AIS label nearby (candidate dark or
non-AIS vessels, and candidate false alarms). Tiles of one pass do not overlap.

Every tile carries *candidates*: AIS label positions (antenna- and Doppler-corrected, labels v2) and
detector hits, merged within MERGE_PX. The UI does not show where a candidate came from, so the
annotator judges what is visible in the image, not the source. Annotators can also add vessels.
REPEAT_FRAC of the tiles are shown a second time later (shuffled), for within-annotator agreement.

Outputs <out>/tiles.parquet and <out>/candidates.parquet. Prints VERIFY_MANIFEST_DONE.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TILE = 128
MERGE_PX = 5.0  # 50 m: one circle per vessel where AIS and a detector agree
STRATA = {"berth": 0.45, "nearshore": 0.30, "open": 0.15, "det_only": 0.10}
ZONE_NAME = {1: "berth", 2: "nearshore", 3: "open"}
REPEAT_FRAC = 0.10


def _merge(c: pd.DataFrame) -> pd.DataFrame:
    """Greedy merge of candidates closer than MERGE_PX. Keeps the first row; detector rows come first, so
    the circle sits where the image shows a return rather than at the AIS position."""
    keep, xy = [], c[["row", "col"]].to_numpy(float)
    taken = np.zeros(len(c), bool)
    for i in range(len(c)):
        if taken[i]:
            continue
        d = np.hypot(*(xy - xy[i]).T)
        grp = np.flatnonzero((d <= MERGE_PX) & ~taken)
        taken[grp] = True
        r = c.iloc[i].copy()
        r["sources"] = "+".join(sorted(set(c.iloc[grp].source)))
        keep.append(r)
    return pd.DataFrame(keep)


def build(labels: pd.DataFrame, dets: pd.DataFrame, n_tiles: int, seed: int, shape: dict,
          min_len: float = 25.0) -> tuple:
    """Tile centres come from AIS vessels >= min_len m (no marina-only tiles); every candidate inside a
    tile is shown regardless of length."""
    rng = np.random.default_rng(seed)
    labels = labels.assign(stratum=labels.zone.map(ZONE_NAME))
    centres = labels[pd.to_numeric(labels.length, errors="coerce") >= min_len]
    # detector hits with no AIS label within 20 px (200 m) on the same pass
    dl = []
    for pid, g in dets.groupby("pass_id"):
        lab = labels[labels.pass_id == pid][["row", "col"]].to_numpy(float)
        xy = g[["row", "col"]].to_numpy(float)
        if len(lab):
            d = np.hypot(xy[:, None, 0] - lab[None, :, 0], xy[:, None, 1] - lab[None, :, 1]).min(1)
            g = g[d > 20]
        dl.append(g)
    det_only = (pd.concat(dl, ignore_index=True) if dl else dets.iloc[:0]).assign(stratum="det_only")
    pool = pd.concat([centres[["pass_id", "row", "col", "stratum"]],
                      det_only[["pass_id", "row", "col", "stratum"]]], ignore_index=True).dropna()

    tiles, used = [], {}
    for s, frac in STRATA.items():
        cand = pool[pool.stratum == s].sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        want = round(n_tiles * frac)
        got = 0
        for r in cand.itertuples():
            if got >= want:
                break
            h, w = shape[r.pass_id]
            r0 = int(np.clip(r.row - TILE // 2, 0, h - TILE))
            c0 = int(np.clip(r.col - TILE // 2, 0, w - TILE))
            if any(abs(r0 - a) < TILE and abs(c0 - b) < TILE for a, b in used.get(r.pass_id, [])):
                continue
            used.setdefault(r.pass_id, []).append((r0, c0))
            tiles.append({"pass_id": r.pass_id, "row0": r0, "col0": c0, "stratum": s})
            got += 1
    tiles = pd.DataFrame(tiles)
    tiles["tile_id"] = [f"t{i:05d}" for i in range(len(tiles))]

    cands = []
    for t in tiles.itertuples():
        parts = []
        for src, df in (("det", dets), ("ais", labels)):
            g = df[(df.pass_id == t.pass_id) & df.row.between(t.row0, t.row0 + TILE - 1)
                   & df.col.between(t.col0, t.col0 + TILE - 1)]
            parts.append(g[["row", "col"]].assign(source=src))
        c = pd.concat(parts, ignore_index=True)
        if len(c):
            c = _merge(c)
            c["tile_id"] = t.tile_id
            c["r"], c["c"] = c.row - t.row0, c.col - t.col0
            cands.append(c)
    cands = pd.concat(cands, ignore_index=True)
    cands["cand_id"] = [f"c{i:06d}" for i in range(len(cands))]

    order = list(tiles.tile_id.sample(frac=1.0, random_state=seed))
    rep = list(rng.choice(order, size=round(REPEAT_FRAC * len(order)), replace=False))
    # repeats go into the second half, so they are not seen back to back
    half = len(order) // 2
    for tid in rep:
        order.insert(int(rng.integers(half, len(order) + 1)), tid)
    seq = pd.DataFrame({"seq": range(len(order)), "tile_id": order})
    seq["is_repeat"] = seq.duplicated("tile_id")
    tiles = seq.merge(tiles, on="tile_id")
    return tiles.sort_values("seq"), cands


def main() -> None:
    import rasterio

    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, nargs="+", help="labels parquet(s) with pass_id,row,col,zone")
    ap.add_argument("--dets", nargs="*", default=[], help="detector parquet(s) with pass_id,row,col,score")
    ap.add_argument("--det-thr", type=float, default=0.3)
    ap.add_argument("--chips", required=True, nargs="+", help="chip dir(s) containing <pass_id>.tif")
    ap.add_argument("--passes", help="optional text file of pass_ids to restrict to (e.g. test split)")
    ap.add_argument("--n-tiles", type=int, default=1500)
    ap.add_argument("--min-length", type=float, default=25.0, help="AIS length (m) for tile centres")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    labels = pd.concat([pd.read_parquet(f) for f in a.labels], ignore_index=True)
    dets = [pd.read_parquet(f) for f in a.dets]
    dets = pd.concat(dets, ignore_index=True) if dets else pd.DataFrame(columns=["pass_id", "row", "col", "score"])
    if "score" in dets:
        dets = dets[dets.score >= a.det_thr]
    if a.passes:
        keep = set(Path(a.passes).read_text().split())
        labels, dets = labels[labels.pass_id.isin(keep)], dets[dets.pass_id.isin(keep)]
    chip = {}
    for d in a.chips:
        for f in Path(d).glob("*.tif"):
            chip[f.stem] = f
    labels = labels[labels.pass_id.isin(chip)]
    dets = dets[dets.pass_id.isin(chip)]
    shape = {}
    for pid in set(labels.pass_id) | set(dets.pass_id):
        with rasterio.open(chip[pid]) as src:
            shape[pid] = (src.height, src.width)
    tiles, cands = build(labels, dets, a.n_tiles, a.seed, shape, a.min_length)
    tiles["chip"] = tiles.pass_id.map(lambda p: str(chip[p].resolve()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles.to_parquet(out / "tiles.parquet", index=False)
    cands.to_parquet(out / "candidates.parquet", index=False)
    print(tiles.drop_duplicates("tile_id").stratum.value_counts().to_string())
    print(f"VERIFY_MANIFEST_DONE {tiles.tile_id.nunique()} tiles ({int(tiles.is_repeat.sum())} repeats), "
          f"{len(cands)} candidates", flush=True)


if __name__ == "__main__":
    main()
