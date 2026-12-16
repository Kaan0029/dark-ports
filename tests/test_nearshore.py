import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from portsar.train.nearshore import focal_loss, make_input, render_targets


def test_render_targets_peak_and_ignore():
    pts = pd.DataFrame({"row": [10, 40], "col": [10, 40], "length": [200.0, 8.0]})
    hm, ign, ll, llm = render_targets((64, 64), pts, 0, 0)
    assert hm[10, 10] == 1.0 and llm[10, 10] and llm.sum() == 1
    assert np.isclose(ll[10, 10], np.log1p(20.0))
    assert ign[40, 40] and not ign[10, 10]  # small vessel -> ignore disc, not a target
    assert hm[40, 40] == 0


def test_render_targets_offset_crop():
    pts = pd.DataFrame({"row": [110], "col": [205], "length": [100.0]})
    hm, *_ = render_targets((32, 32), pts, 100, 200)
    assert hm[10, 5] == 1.0


def test_make_input_nodata_and_channels():
    vv = np.full((4, 4), -1500, np.int16)
    vv[0, 0] = -32768
    x = make_input(vv, None, -1.0)
    assert x.shape == (3, 4, 4)
    assert (
        x[0, 0, 0] == 0 and x[-1, 0, 0] == 0 and x[-1, 1, 1] == 1 and x[1, 1, 1] == -1
    )
    assert np.isclose(x[0, 1, 1], 0.0)  # -15 dB -> 0


def test_focal_loss_lower_for_correct_prediction():
    hm = torch.zeros(1, 8, 8)
    hm[0, 4, 4] = 1
    ign = torch.zeros(1, 8, 8, dtype=torch.bool)
    good = torch.full((1, 8, 8), -6.0)
    good[0, 4, 4] = 6
    bad = torch.full((1, 8, 8), 0.0)
    assert focal_loss(good, hm, ign) < focal_loss(bad, hm, ign)


def test_make_input_torch_matches_numpy():
    from portsar.train.nearshore import make_input_torch

    rng = np.random.default_rng(0)
    raw = rng.integers(-3500, 500, (2, 16, 16)).astype(np.int16)
    raw[0, 3, 3] = -32768
    ref = make_input(raw[0], raw[1], 1.0)
    got = make_input_torch(torch.from_numpy(raw)[None], torch.tensor([1.0]))[0].numpy()
    assert np.allclose(ref, got, atol=1e-5)


def test_render_targets_dict_input():
    pts = {"row": np.array([5.0]), "col": np.array([6.0]), "length": np.array([np.nan])}
    hm, ign, _, llm = render_targets((16, 16), pts, 0, 0)
    assert hm.sum() == 0 and ign[5, 6] and not llm.any()
