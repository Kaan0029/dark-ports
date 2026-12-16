"""Azimuth (Doppler) displacement of moving targets in Sentinel-1 IW images.

A target with line-of-sight velocity v_los (positive = moving away from the radar) is imaged
displaced along the flight direction by  Δaz = −(R / V) · v_los,
R = slant range, V = platform velocity (Raney 1971; standard SAR moving-target result).
v_los = v_ground · u_look · sin(θ), with u_look the horizontal unit vector pointing from the
satellite ground track towards the target (Sentinel-1 is right-looking) and θ the incidence angle.

Defaults: orbit height 693 km, V = 7.59 km/s, θ = 37°, ground-track heading at the port from the
orbit direction (ascending ≈ 360° − 13°, descending ≈ 180° + 13° at mid latitudes; the inclination
term is refined per port with `track_heading_deg`). The sign convention is verified empirically in
scripts/doppler_check.py against AIS before use.
"""

from __future__ import annotations

import numpy as np

H_M = 693_000.0
V_SAT = 7_590.0
INCL_DEG = 98.18
KN_TO_MS = 0.514444


def track_heading_deg(lat_deg: float, ascending: bool) -> float:
    """Approximate ground-track heading (deg from north, clockwise) of a sun-synchronous orbit.

    sin(heading_from_north_of_ascending) = cos(i) / cos(lat) for the inertial track; Earth rotation
    adds a few degrees westward. Accurate to ~2°, enough for metre-level shifts of slow ships.
    """
    i = np.deg2rad(INCL_DEG)
    lat = np.deg2rad(lat_deg)
    a = np.rad2deg(np.arcsin(np.clip(np.cos(i) / np.cos(lat), -1, 1)))  # negative: west of north
    # Earth rotation (eastward ground speed at lat vs ~6.8 km/s ground-track speed)
    rot = np.rad2deg(np.arctan2(465.1 * np.cos(lat), 6_800.0))
    h_asc = (a - rot) % 360.0
    return float(h_asc if ascending else (180.0 - h_asc) % 360.0)


def azimuth_shift(
    sog_kn: np.ndarray,
    cog_deg: np.ndarray,
    ascending: np.ndarray | bool,
    lat_deg: float,
    inc_deg: float = 37.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted image displacement (east, north) in metres for vessels with SOG/COG."""
    asc = np.broadcast_to(np.asarray(ascending, bool), np.shape(sog_kn))
    hd = np.where(asc, track_heading_deg(lat_deg, True), track_heading_deg(lat_deg, False))
    hd_r = np.deg2rad(hd)
    fx, fy = np.sin(hd_r), np.cos(hd_r)  # flight direction (east, north)
    lx, ly = fy, -fx  # right of flight = look direction (east, north)
    v = np.asarray(sog_kn, float) * KN_TO_MS
    c = np.deg2rad(np.asarray(cog_deg, float))
    vx, vy = v * np.sin(c), v * np.cos(c)
    th = np.deg2rad(inc_deg)
    v_los = (vx * lx + vy * ly) * np.sin(th)
    slant = H_M / np.cos(th)
    d = -(slant / V_SAT) * v_los
    return d * fx, d * fy
