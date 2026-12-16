import numpy as np
import pandas as pd

from portsar.label.verify_manifest import TILE, build


def _synthetic():
    rng = np.random.default_rng(0)
    n = 400
    lab = pd.DataFrame({"pass_id": rng.choice(["p1", "p2"], n), "row": rng.integers(0, 1000, n),
                        "col": rng.integers(0, 1000, n), "zone": rng.choice([1, 2, 3], n),
                        "length": rng.choice([10.0, 200.0], n)})
    # a detector hit 2 px from the first label (must merge) and one far from any label
    det = pd.DataFrame({"pass_id": ["p1", "p2"], "row": [lab.row[0] + 2, 5], "col": [lab.col[0], 5],
                        "score": [0.9, 0.9]})
    lab.loc[0, "pass_id"] = "p1"
    return lab, det, {"p1": (1000, 1000), "p2": (1000, 1000)}


def test_tiles_disjoint_and_repeats_after_first_view():
    lab, det, shape = _synthetic()
    tiles, cands = build(lab, det, 40, 1, shape)
    first = tiles.drop_duplicates("tile_id")
    for pid, g in first.groupby("pass_id"):
        xy = g[["row0", "col0"]].to_numpy()
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                assert abs(xy[i, 0] - xy[j, 0]) >= TILE or abs(xy[i, 1] - xy[j, 1]) >= TILE
    rep = tiles[tiles.is_repeat]
    assert len(rep) > 0
    for r in rep.itertuples():
        assert tiles[(tiles.tile_id == r.tile_id) & ~tiles.is_repeat].seq.iloc[0] < r.seq
    assert (cands.r.between(0, TILE - 1) & cands.c.between(0, TILE - 1)).all()


def test_short_vessels_never_centre_a_tile():
    lab, det, shape = _synthetic()
    tiles, _ = build(lab, det.iloc[:0], 30, 2, shape)
    long_ = lab[lab.length >= 25]
    for t in tiles.drop_duplicates("tile_id").itertuples():
        inside = long_[(long_.pass_id == t.pass_id) & long_.row.between(t.row0, t.row0 + TILE - 1)
                       & long_.col.between(t.col0, t.col0 + TILE - 1)]
        assert len(inside) > 0
