import numpy as np
import pandas as pd

from portsar.label.ais_align import align, vessel_category
from portsar.label.match import evaluate, match

T = pd.Timestamp("2021-10-27T13:52:00Z")


def _rows(mmsi, pts, sog=10.0, cog=90.0, length=200):
    return pd.DataFrame(
        [
            {
                "MMSI": mmsi,
                "BaseDateTime": T + pd.Timedelta(minutes=m),
                "LAT": lat,
                "LON": lon,
                "SOG": sog,
                "COG": cog,
                "Heading": cog,
                "Length": length,
                "Width": 30,
                "VesselType": 70,
            }
            for m, lat, lon in pts
        ]
    )


def test_linear_interpolation_midpoint():
    a = _rows(1, [(-2, 33.70, -118.20), (2, 33.70, -118.10)])
    out = align(a, T, 32611)
    full = align(
        _rows(1, [(0, 33.70, -118.15)]), T, 32611
    )  # report exactly at t -> deadreckon 0 s
    assert out.method.iloc[0] == "interp"
    assert (
        abs(out.x.iloc[0] - full.x.iloc[0]) < 60
    )  # straight line in UTM vs geodesic: tiny
    assert abs(out.y.iloc[0] - full.y.iloc[0]) < 60


def test_gap_too_large_drops_moving_vessel():
    a = _rows(1, [(-20, 33.70, -118.20), (20, 33.70, -118.10)], sog=10)
    assert align(a, T, 32611).empty


def test_static_vessel_kept_with_long_gap():
    a = _rows(1, [(-25, 33.70, -118.20)], sog=0.1)
    out = align(a, T, 32611)
    assert out.method.iloc[0] == "static"


def test_no_lookahead_beyond_window():
    a = _rows(1, [(31, 33.70, -118.20)], sog=0.0)
    assert align(a, T, 32611).empty


def test_deadreckon_direction():
    a = _rows(1, [(-5, 33.70, -118.20)], sog=10, cog=90)  # heading east, 5 min before t
    a0 = _rows(1, [(0, 33.70, -118.20)], sog=10, cog=90)
    x1 = align(a, T, 32611).x.iloc[0]
    x0 = align(a0, T, 32611).x.iloc[0]
    assert 1400 < x1 - x0 < 1700  # 10 kn * 300 s = 1543 m


def test_implausible_length_nan():
    a = _rows(1, [(-1, 33.7, -118.2), (1, 33.7, -118.2)], length=900)
    assert np.isnan(align(a, T, 32611).length.iloc[0])


def test_match_one_to_one_and_gate():
    ref = np.array([[0, 0], [1000, 0]])
    det = np.array([[50, 0], [60, 0], [5000, 0]])
    r, d, _ = match(ref, det, 200)
    assert len(r) == 1 and r[0] == 0


def test_evaluate_flags():
    ref = pd.DataFrame({"x": [0, 1000], "y": [0, 0]})
    det = pd.DataFrame({"x": [10, 3000], "y": [0, 0]})
    r, d = evaluate(ref, det)
    assert r.matched.tolist() == [True, False] and d.matched.tolist() == [True, False]


def test_vessel_category():
    assert vessel_category(71) == "cargo" and vessel_category(84) == "tanker"
    assert vessel_category(None) == "unknown"
