import numpy as np
import pytest

from portsar.aoi.watermask import ZONE_CODES, otsu, water_mask, zones
from portsar.infer.cfar import cfar_map, detect


def _sea(seed=0, shape=(300, 300)):
    rng = np.random.default_rng(seed)
    return 10 * np.log10(
        rng.exponential(10 ** (-2.0), size=shape)
    )  # ~ -20 dB speckled sea


def test_cfar_finds_bright_ship_and_estimates_length():
    db = _sea()
    db[150, 120:140] = 5.0  # 20 px * 10 m = 200 m horizontal ship
    water = np.ones_like(db, bool)
    df = detect(db, water, k=6)
    assert len(df) >= 1
    best = df.loc[df.peak_db.idxmax()]
    assert abs(best.row - 150) < 1 and abs(best.col - 129.5) < 1.5
    assert 150 <= best.length_m <= 260


def test_cfar_false_alarm_rate_low_on_pure_sea():
    db = _sea(1)
    df = detect(db, np.ones_like(db, bool), k=8)
    assert len(df) <= 2


def test_cfar_ignores_land():
    db = _sea(2)
    water = np.ones_like(db, bool)
    water[:, :100] = False
    db[:, :100] = 10.0
    z = cfar_map(10 ** (db / 10), water)
    assert np.isnan(z[:, :100]).all()


def test_cfar_rejects_bad_windows():
    with pytest.raises(ValueError):
        cfar_map(np.ones((10, 10)), np.ones((10, 10), bool), outer=20, guard=5)


def test_otsu_separates_bimodal():
    x = np.concatenate([np.full(1000, -22.0), np.full(1000, -2.0)])
    assert -22 < otsu(x) < -2


def test_zones_berth_buffer():
    p10 = np.full((200, 200), -22.0, np.float32)
    p10[:, :50] = 0.0  # land on the left
    water, _ = water_mask(p10, min_water_px=10)
    z = zones(water, np.ones_like(water), berth_land_m=0.0)
    assert (z[:, :50] == ZONE_CODES["land"]).all()
    assert (z[:, 51:65] == ZONE_CODES["berth"]).all()  # within 150 m = 15 px
    assert (z[:, 70:140] == ZONE_CODES["nearshore"]).all()
    assert (z[:, 151:] == ZONE_CODES["open"]).all()


def test_zones_quay_band_land_side():
    p10 = np.full((200, 200), -22.0, np.float32)
    p10[:, :50] = 0.0
    water, _ = water_mask(p10, min_water_px=10)
    z = zones(water, np.ones_like(water), berth_land_m=150.0)
    assert (z[:, :34] == ZONE_CODES["land"]).all()  # >150 m inland stays land
    assert (z[:, 36:65] == ZONE_CODES["berth"]).all()  # band straddles the shoreline


def test_fast_nanpercentile_matches_numpy():
    from portsar.aoi.watermask import fast_nanpercentile_int16

    rng = np.random.default_rng(1)
    st = rng.integers(-3000, 0, (37, 9, 11)).astype(np.int16)
    st[rng.random(st.shape) < 0.3] = -32768
    st[:, 0, 0] = -32768  # all nodata pixel
    f = st.astype(float)
    f[st == -32768] = np.nan
    for q in (10.0, 50.0):
        got = fast_nanpercentile_int16(st, [q], chunk_rows=4)[0]
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = np.nanpercentile(f, q, axis=0)
        assert np.allclose(got, ref, equal_nan=True, atol=1e-3)


def test_keep_main_water_drops_ponds():
    from portsar.aoi.rezone import keep_main_water

    w = np.zeros((100, 100), bool)
    w[:, :60] = True  # sea
    w[10:13, 80:83] = True  # pond, 9 px
    k = keep_main_water(w, 0.02, bridge_px=0)
    assert k[:, :60].all() and not k[10:13, 80:83].any()


def test_keep_main_water_bridges_locks():
    from portsar.aoi.rezone import keep_main_water

    w = np.zeros((100, 200), bool)
    w[:, :60] = True  # sea
    w[45:55, 63:120] = True  # canal behind a 3-px lock
    w[10:13, 180:183] = True  # far pond
    k = keep_main_water(w, 0.02, bridge_px=5)
    assert k[45:55, 63:120].all() and not k[10:13, 180:183].any()
