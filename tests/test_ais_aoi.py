import numpy as np
import pandas as pd

from portsar.aoi.ais_aoi import boxes


def _pts():
    rng = np.random.default_rng(0)
    core = pd.DataFrame({"lat": 29.7 + rng.normal(0, 0.05, 500), "lon": -95.1 + rng.normal(0, 0.05, 500),
                         "dist_km": 5.0, "status": 5, "mmsi": rng.integers(0, 50, 500)})
    # recurring anchorage 60 km away: 20 vessels in one 2 km cell
    anch = pd.DataFrame({"lat": 29.25 + rng.uniform(0, 0.005, 60), "lon": -94.6 + rng.uniform(0, 0.005, 60),
                         "dist_km": 60.0, "status": 1, "mmsi": np.repeat(np.arange(100, 120), 3)})
    # one-off anchored ship 70 km away: must be ignored
    lone = pd.DataFrame({"lat": [30.3], "lon": [-94.5], "dist_km": [70.0], "status": [1], "mmsi": [999]})
    return pd.concat([core, anch, lone], ignore_index=True).assign(portid="p")


def test_core_plus_recurring_anchorage_only():
    b = boxes(_pts())
    assert list(b.part) == ["core", "anch1"]
    a = b[b.part == "anch1"].iloc[0]
    assert a.west < -94.6 < a.east and a.south < 29.25 < a.north
    assert b.north.max() < 30.3  # lone ship excluded
    assert a.width_km < 10


def test_text_status_is_understood():
    p = _pts()
    p["status"] = p.status.map({1: "At anchor", 5: "Moored"})
    assert list(boxes(p).part) == ["core", "anch1"]
