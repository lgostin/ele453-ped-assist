"""Temporal stability, time to contact, and hazard prioritization on top of the shared IoU tracker.

Per-track memory lives in Track.meta["spatial"], the shared contract's free-form field, so the tracker is reused
unchanged.

Time to contact without metric distance (Lee's tau): the inverse distance q = 1 / Z is known up to the unknown
scale h_c, and
    tau = Z / (-dZ/dt) = q / (dq/dt)
cancels that scale. dq/dt is the least-squares slope of q over the last few observations.

Priority score of a confirmed, observed track:
    s = w_class * r * max(p, a) * (0.5 + 0.5 c)
with r the smoothed path relevance, p = min(1, d_near / d) the proximity, a = min(1, tau_ref / tau) the
approach urgency, and c in [0, 1] the certainty. Low certainty halves the score at most: an uncertain hazard
close to the path is still reported, as uncertain, never dropped.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

CLASS_WEIGHT = {"tree": 0.5}          # hazards_3a ontology: only tree trunks near the corridor matter
CONTACT_FACTOR = {"visible": 1.0, "truncated": 0.8, "occluded": 0.6, "elevated": 0.5, "above_horizon": 0.3}
TEMPORAL = {"history": 10, "alpha": 0.5, "enter": 0.6, "leave": 0.3,
            "min_points": 4, "min_span_s": 0.3, "tau_ref_s": 3.0, "mature_hits": 5}


def update_track(track, obs, t, p=TEMPORAL):
    """Smoothed relevance with hysteresis and time to contact, stored in track.meta["spatial"]."""
    m = track.meta.setdefault("spatial", {"hist": deque(maxlen=p["history"]),
                                          "rel": obs.relevance, "in_path": False})
    if math.isfinite(obs.distance):
        m["hist"].append((t, 1.0 / obs.distance))
    m["rel"] += p["alpha"] * (obs.relevance - m["rel"])
    # Hysteresis: entering the path needs more evidence than staying in it, so the state does not flicker
    m["in_path"] = m["rel"] >= p["enter"] or (m["in_path"] and m["rel"] > p["leave"])
    m["ttc"] = time_to_contact(m["hist"], p)
    return m


def time_to_contact(hist, p=TEMPORAL) -> float:
    """tau = q / (dq/dt) in seconds; inf when not approaching or with too little history."""
    if len(hist) < p["min_points"]:
        return math.inf
    t, q = np.array(hist).T
    if t[-1] - t[0] < p["min_span_s"]:
        return math.inf
    # The fitted line's slope is the derivative at the mean time t_mean, so tau is evaluated there and then
    # advanced to now: at constant speed tau falls by one second per second
    t_mean = t.mean()
    slope, value = np.polyfit(t - t_mean, q, 1)
    if slope <= 0 or value <= 0:
        return math.inf
    return float(max(value / slope - (t[-1] - t_mean), 0.0))


def certainty(track, obs, horizon, p=TEMPORAL) -> float:
    """Detection confidence x contact quality x horizon quality x track maturity, in [0, 1]."""
    geometry = CONTACT_FACTOR[obs.contact] * (0.6 + 0.4 * horizon.conf)
    return track.mean_conf * geometry * min(1.0, track.hits / p["mature_hits"])


def hazard_score(obs, state, cert, cfg, p=TEMPORAL) -> float:
    proximity = min(1.0, cfg.near / obs.distance) if math.isfinite(obs.distance) else 0.5
    approach = min(1.0, p["tau_ref_s"] / state["ttc"]) if 0 < state["ttc"] < math.inf else 0.0
    weight = CLASS_WEIGHT.get(obs.cls, 1.0)
    return weight * state["rel"] * max(proximity, approach) * (0.5 + 0.5 * cert)


def rank(items):
    """Highest score first; ties broken by track id, so the order is deterministic."""
    return sorted(items, key=lambda it: (-round(it["score"], 9), it["obs"].track_id or 0))


def global_shift(prev_gray, gray):
    """Frame-to-frame image translation (dx, dy) in pixels by phase correlation, and its peak response.

    The peak of the inverse FFT of the normalised cross-power spectrum sits at the translation. Camera pitch
    and yaw are close to pure translations of the image for small angles; roll is not compensated.
    """
    window = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(gray), window)
    return dx, dy, response


def shift_tracks(tracker, dx, dy):
    """Move every track's last box by the camera motion before matching, so IoU matching survives fast turns."""
    for tr in tracker.tracks.values():
        x1, y1, x2, y2 = tr.det.xyxy
        tr.det = replace(tr.det, xyxy=(x1 + dx, y1 + dy, x2 + dx, y2 + dy))
