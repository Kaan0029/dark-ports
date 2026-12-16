import numpy as np
import pandas as pd

from portsar.train.multiport import MOVING_IGNORE_PX, render, target_table
from portsar.train.nearshore import render_targets


def _lab(**kw):
    base = {"pass_id": "p", "row": 50.0, "col": 50.0, "length": 120.0, "moving": False, "category": "cargo"}
    return pd.DataFrame([base | kw])


def test_target_rules():
    t = target_table(pd.concat([_lab(), _lab(moving=True), _lab(category="tug", length=200.0),
                                _lab(length=12.0), _lab(category="tug", length=30.0)], ignore_index=True))
    assert t.pos.tolist() == [True, False, False, False, True]
    assert t.rad[1] == MOVING_IGNORE_PX and t.rad[2] == 10.0 and t.rad[3] == 5


def test_render_matches_phase0_without_moving_or_tows():
    rng = np.random.default_rng(0)
    n = 30
    lab = pd.DataFrame({"pass_id": "p", "row": rng.uniform(-5, 70, n), "col": rng.uniform(-5, 70, n),
                        "length": rng.choice([10.0, 40.0, 150.0, np.nan], n), "moving": False, "category": "cargo"})
    t = target_table(lab)
    new = render((64, 64), {c: t[c].to_numpy() for c in ("row", "col", "length", "pos", "rad")}, 0, 0)
    old = render_targets((64, 64), lab, 0, 0)
    for a, b in zip(new, old, strict=True):
        assert np.array_equal(a, b)
