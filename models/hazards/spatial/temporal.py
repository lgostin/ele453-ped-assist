"""Temporal smoothing, distance prediction, time to contact and hazard prioritization for one track.

Per-track memory lives in Track.meta["spatial"], the shared contract's free-form field, so the tracker is reused
unchanged.

Inverse distance q = 1 / d is known up to the unknown camera height, like d itself. A least-squares line through
the (t, q) of the last second gives q_mean at the window's mean time t_mean and the slope dq/dt there. Then:
  time to contact (Lee's tau, the scale cancels):  tau_mean = q_mean / (dq/dt),  tau(t) = tau_mean - (t - t_mean)
  distance at constant speed (d is linear in t):    d(t) = d_mean (1 - (t - t_mean) / tau_mean),  d_mean = 1 / q_mean
The slope is the derivative at t_mean, not at the last sample, because q is convex in t when approaching.
d(t) also predicts the distance while the detector misses the object.

Priority score of a confirmed track:
    s = w_class * r * max(p, a) * (0.5 + 0.5 c)
with r the smoothed path relevance, p = min(1, d_near / d) the proximity, a = min(1, tau_ref / tau) the
approach urgency, and c in [0, 1] the certainty. Low certainty halves the score at most: an uncertain or stale
hazard close to the path is still reported, marked as such, never dropped.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from models.hazards.spatial.classes import profile

CONTACT_FACTOR = {"visible": 1.0, "truncated": 0.8, "occluded": 0.6, "elevated": 0.5, "above_horizon": 0.3,
                  "off_ground": 0.3}
TEMPORAL = {"window_s": 1.0, "history": 60, "alpha": 0.5, "enter": 0.6, "leave": 0.3, "min_points": 4,
            "min_span_s": 0.3, "tau_ref_s": 3.0, "mature_hits": 5, "stale_half_life_s": 0.5}


def inverse_distance_fit(hist, p=TEMPORAL):
    """(t_mean, q_mean, dq/dt) of the least-squares line through (t, 1/d), or None with too little history."""
    if len(hist) < p["min_points"]:
        return None
    t, q = np.array(hist).T
    if t[-1] - t[0] < p["min_span_s"]:
        return None
    t_mean = t.mean()
    slope, value = np.polyfit(t - t_mean, q, 1)
    return (t_mean, value, slope) if value > 0 else None


def time_to_contact(hist, p=TEMPORAL, t=None) -> float:
    """tau in seconds at time t (default: the last sample); inf when not approaching or with too little history."""
    fit = inverse_distance_fit(hist, p)
    if fit is None or fit[2] <= 0:
        return math.inf
    t_mean, value, slope = fit
    t = hist[-1][0] if t is None else t
    return float(max(value / slope - (t - t_mean), 0.0))


def predicted_distance(hist, t, p=TEMPORAL):
    """d(t) under constant speed from the fitted line, or None with too little history."""
    fit = inverse_distance_fit(hist, p)
    if fit is None:
        return None
    t_mean, value, slope = fit
    return float(max((1 - (t - t_mean) * slope / value) / value, 0.0))


def update_track(track, obs, t, fresh=True, p=TEMPORAL):
    """Smoothed relevance with hysteresis, distance and time to contact at time t, stored in track.meta["spatial"].

    fresh: the observation comes from a detection that arrived on this step. A stale (predicted) observation still
    moves the relevance, since the camera may turn, but adds nothing to the distance history. A late result is
    sampled at its arrival time t, not its capture time: the image-motion alignment (phase correlation) already moves
    it partly along the object's apparent motion, because walking forward makes the ground flow too; stamping it at
    capture time counted that motion twice (distance error 4.3 % vs 3.2 % with 100 ms latency, synthetic scenes).
    """
    m = track.meta.setdefault("spatial", {"hist": deque(maxlen=p["history"]),
                                          "rel": obs.relevance, "in_path": False})
    if fresh and math.isfinite(obs.distance) and obs.distance > 0:
        m["hist"].append((t, 1.0 / obs.distance))
    # A one-second window: long enough to average box jitter, short enough to follow a change of speed
    while m["hist"] and m["hist"][0][0] < t - p["window_s"]:
        m["hist"].popleft()
    m["rel"] += p["alpha"] * (obs.relevance - m["rel"])
    # Hysteresis: entering the path needs more evidence than staying in it, so the state does not flicker
    m["in_path"] = m["rel"] >= p["enter"] or (m["in_path"] and m["rel"] > p["leave"])
    m["ttc"] = time_to_contact(m["hist"], p, t)
    d = predicted_distance(m["hist"], t, p) if math.isfinite(obs.distance) else None
    m["dist"] = obs.distance if d is None else d
    return m


def certainty(track, obs, horizon, age_s=0.0, p=TEMPORAL) -> float:
    """Detection confidence x contact quality x horizon quality x track maturity x freshness, in [0, 1]."""
    geometry = CONTACT_FACTOR[obs.contact] * (0.6 + 0.4 * horizon.conf)
    fresh = 0.5 ** (age_s / p["stale_half_life_s"])
    return track.mean_conf * geometry * min(1.0, track.hits / p["mature_hits"]) * fresh


def hazard_score(obs, state, cert, cfg, p=TEMPORAL) -> float:
    dist = state.get("dist", obs.distance)
    proximity = min(1.0, cfg.near / max(dist, 1e-6)) if math.isfinite(dist) else 0.5
    approach = min(1.0, p["tau_ref_s"] / state["ttc"]) if 0 < state["ttc"] < math.inf else 0.0
    return profile(obs.cls).weight * state["rel"] * max(proximity, approach) * (0.5 + 0.5 * cert)


def path_state(in_path, relevance_range, p=TEMPORAL):
    """in | out | uncertain. The hysteresis decision is kept only when the relevance range (horizon and walking-
    direction uncertainty, box vs contact profile) stays on its side: in needs the low end above the leave
    threshold, out needs the high end below the enter threshold."""
    lo, hi = relevance_range
    if in_path:
        return "in" if lo > p["leave"] else "uncertain"
    return "out" if hi < p["enter"] else "uncertain"


def rank(items):
    """Highest score first; ties broken by source and track id, so the order is deterministic."""
    return sorted(items, key=lambda it: (-round(it["score"], 9), it.get("source", ""), it["obs"].track_id or 0))
