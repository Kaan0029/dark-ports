import numpy as np
import pandas as pd

from portsar.label.build_labels_v2 import antenna_to_centre, orientation, time_split


def test_time_split():
    assert time_split(pd.Timestamp("2023-12-31 23:00", tz="UTC")) == "train"
    assert time_split(pd.Timestamp("2024-06-01", tz="UTC")) == "val"
    assert time_split(pd.Timestamp("2025-06-30 23:59", tz="UTC")) == "test"
    assert time_split(pd.Timestamp("2025-07-01", tz="UTC")) == "holdout"


def test_orientation_fallbacks():
    o = orientation([511, 90, np.nan], [10, 20, 30], [5, 5, 0.2])
    assert o[0] == 10 and o[1] == 90 and np.isnan(o[2])


def test_antenna_to_centre_north_heading():
    # heading north; antenna 150 m from bow, 50 m from stern (L=200): centre is 50 m north of it
    # antenna 5 m from port, 25 m from starboard (W=30): centre is 10 m to starboard (east)
    x, y, ok = antenna_to_centre([0.0], [0.0], np.array([0.0]), [150], [50], [5], [25])
    assert ok[0]
    assert np.isclose(x[0], 10.0) and np.isclose(y[0], 50.0)
