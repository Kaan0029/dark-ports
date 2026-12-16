import numpy as np

from portsar.aoi.watermask import THR_FALLBACK_DB, land_water_threshold


def test_mixed_scene_uses_otsu():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-21, 1, 5000), rng.normal(-8, 2, 5000)])
    t, fb = land_water_threshold(x)
    assert not fb and -19 <= t <= -13


def test_all_water_scene_falls_back():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-20.5, 0.5, 9500), rng.normal(-44, 2, 500)])
    t, fb = land_water_threshold(x)
    assert fb and t == THR_FALLBACK_DB
