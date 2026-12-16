import numpy as np

from portsar.label.doppler import azimuth_shift, track_heading_deg


def test_track_heading_midlat():
    assert 340 < track_heading_deg(34, True) < 352
    assert 188 < track_heading_deg(34, False) < 200


def test_shift_zero_for_still_and_along_track():
    dx, dy = azimuth_shift(np.array([0.0]), np.array([90.0]), True, 34)
    assert abs(dx[0]) < 1e-9 and abs(dy[0]) < 1e-9
    h = track_heading_deg(34, True)
    dx, dy = azimuth_shift(np.array([10.0]), np.array([h]), True, 34)  # moving along track: v_los = 0
    assert np.hypot(dx[0], dy[0]) < 1e-6


def test_shift_magnitude_and_direction():
    h = track_heading_deg(34, True)
    # 10 kn away from the radar (along look direction = heading + 90) -> shifted backwards along track
    dx, dy = azimuth_shift(np.array([10.0]), np.array([(h + 90) % 360]), True, 34)
    mag = np.hypot(dx[0], dy[0])
    assert 350 < mag < 400  # 5.14 m/s * sin37 * (693 km / cos37) / 7.59 km/s ≈ 356 m
    fx, fy = np.sin(np.deg2rad(h)), np.cos(np.deg2rad(h))
    assert dx[0] * fx + dy[0] * fy < 0
