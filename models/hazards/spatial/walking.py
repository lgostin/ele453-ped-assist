"""Walking direction versus device orientation, and the horizon from gravity (phone motion sensors).

The phone's orientation is not the pedestrian's direction of travel: a user who scans with the phone keeps walking
straight, and a user who stands still has no direction of travel at all. The corridor needs the walking direction
relative to the camera, psi = psi_w - psi_c (psi_w: walking direction, psi_c: camera yaw, same world frame).

  vio      visual-inertial odometry (ARKit world tracking) gives the camera position p(t) and yaw psi_c(t) in one
           gravity-aligned world frame. The walking direction is the direction of the horizontal displacement over
           the last window_s seconds, psi_w = atan2(dx, dz), valid while the speed |dp| / window_s >= min_speed.
           A position noise sigma_p over a displacement D gives about sigma_psi = sqrt(2) sigma_p / D radians.
           In a turn at rate omega the chord over a window T lags the current direction by omega T / 2; omega comes
           from chord directions rate_baseline_s apart (smoothed), the lag is added back, and half of the correction
           is added to sigma (it is itself uncertain).
  stationary  below min_speed the last walking direction is held in the world frame for hold_s seconds, so turning
           the phone while standing still turns the corridor correctly in the image; its sigma grows by grow_deg_s.
  unknown  with VIO but no walking yet: the direction the user will walk is not observable; psi is the mean camera
           yaw (below) but sigma = never_walked_sd: any direction is possible, so most decisions become uncertain.
  assumed  without VIO: the camera yaw psi_c alone (gyroscope, arbitrary
           reference). Assumption: on average the phone points where the user walks, so psi_w is the circular mean of
           psi_c over the last average_s seconds; sigma is the circular spread of psi_c in that window (scanning
           amplitude), at least min_sd. It lags behind real turns.
  unknown  no sensors: psi = 0 (corridor along the camera) with sigma = unknown_sd, so path relevance becomes a range.
A compass heading alone never gives the walking direction; it only gives psi_c.

Horizon from gravity: the ground is perpendicular to gravity, so with g the unit gravity vector in camera
coordinates the horizon is the vanishing line l = K^-T g (as for the depth plane).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from models.hazards.spatial import geometry as geo
from models.hazards.spatial.depth_plane import horizon_from_plane

WALKING = {"window_s": 1.0, "min_speed": 0.3, "average_s": 3.0, "position_noise_m": 0.03, "min_sd_deg": 2.0,
           "unknown_sd_deg": 25.0, "never_walked_sd_deg": 45.0, "rate_baseline_s": 0.3, "hold_s": 10.0, "grow_deg_s": 1.0}


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def new_walking():
    return {"samples": deque(), "walk_yaw": None, "walk_t": None, "walk_sd": None, "chords": deque(), "rate": 0.0}


def _from_displacement(w, t, p):
    with_pos = [(ts, pos) for ts, _, pos in w["samples"] if pos is not None and ts >= t - p["window_s"]]
    if len(with_pos) < 2:
        return None
    (t0, p0), (t1, p1) = with_pos[0], with_pos[-1]
    disp = np.asarray(p1, float) - np.asarray(p0, float)
    dist = float(np.hypot(*disp))
    if t1 - t0 < 0.5 * p["window_s"] or dist / (t1 - t0) < p["min_speed"]:
        return None
    sd = max(math.radians(p["min_sd_deg"]), math.sqrt(2) * p["position_noise_m"] / dist)
    chord = math.atan2(disp[0], disp[1])
    # Turn rate from chords rate_baseline_s apart (smoothed); the chord's lag of half a window is added back
    w["chords"].append((t, chord))
    while len(w["chords"]) > 1 and w["chords"][1][0] <= t - p["rate_baseline_s"]:
        w["chords"].popleft()
    t_old, old = w["chords"][0]
    if t - t_old >= 0.5 * p["rate_baseline_s"]:
        w["rate"] += 0.2 * (wrap(chord - old) / (t - t_old) - w["rate"])
    correction = w["rate"] * (t1 - t0) / 2
    return wrap(chord + correction), sd + abs(correction) / 2


def update_walking(w, t, cam_yaw=None, position=None, p=WALKING):
    """Walking direction relative to the camera: (psi, sigma) in radians and the state
    walking | stationary | assumed | unknown."""
    w["samples"].append((t, cam_yaw, position))
    while w["samples"] and w["samples"][0][0] < t - max(p["window_s"], p["average_s"]):
        w["samples"].popleft()
    if cam_yaw is not None and position is not None:
        found = _from_displacement(w, t, p)
        if found is not None:
            w["walk_yaw"], w["walk_sd"] = found
            w["walk_t"] = t
            return wrap(w["walk_yaw"] - cam_yaw), w["walk_sd"], "walking"
        if w["walk_yaw"] is not None and t - w["walk_t"] <= p["hold_s"]:
            sd = w["walk_sd"] + math.radians(p["grow_deg_s"]) * (t - w["walk_t"])
            return wrap(w["walk_yaw"] - cam_yaw), sd, "stationary"
        w["chords"].clear()
        w["rate"] = 0.0
    yaws = [y for _, y, _ in w["samples"] if y is not None]
    if cam_yaw is not None and yaws:
        # Circular mean and spread of the recent camera yaw
        c, s = float(np.mean(np.cos(yaws))), float(np.mean(np.sin(yaws)))
        spread = math.sqrt(max(-2 * math.log(max(math.hypot(c, s), 1e-9)), 0.0))
        psi = wrap(math.atan2(s, c) - cam_yaw)
        if position is not None:
            return psi, math.radians(p["never_walked_sd_deg"]), "unknown"
        return psi, max(math.radians(p["min_sd_deg"]), spread), "assumed"
    return 0.0, math.radians(p["unknown_sd_deg"]), "unknown"


def horizon_from_gravity(gravity, W, H, cfg: geo.SpatialConfig) -> geo.Horizon:
    """Horizon l = K^-T g from the unit gravity vector g in camera coordinates (x right, y down, z forward)."""
    f = geo.focal_px(W, H, cfg)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return horizon_from_plane(np.asarray(gravity, float), K, W)._replace(source="imu")


def with_walking(hz: geo.Horizon, psi, sd, W, H, cfg: geo.SpatialConfig) -> geo.Horizon:
    """The horizon with the walking direction psi (relative to the camera) and its uncertainty sd (radians)."""
    psi = float(np.clip(psi, -math.radians(80), math.radians(80)))
    return hz._replace(heading=geo.heading_for(hz, psi, W, H, cfg), heading_sd=float(sd))
