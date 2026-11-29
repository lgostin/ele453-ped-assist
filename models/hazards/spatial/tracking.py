"""Tracking around the shared IoUTracker: camera motion, prediction, persistence, scheduling and late detections.

Camera motion. Phase correlation gives the frame-to-frame image translation (dx, dy): the inverse FFT of the
normalised cross-power spectrum F1 F2* / |F1 F2*| peaks at it. Small pitch and yaw rotations are close to pure
translations of the image; roll is not compensated.

Prediction (an alpha-beta filter with alpha = 1). Before matching, a track's box moves by the camera motion and,
for mobile classes, by its own image velocity v times dt. After a match the measured box z replaces the prediction
x_pred and the velocity takes a fraction beta of the residual: v <- v + beta (z - x_pred) / dt.

Persistence. A confirmed track that the detector misses stays a *stale* observation for up to max_age_s seconds.
Ages are in seconds because the frame rate varies. Expiry means the information is too old, never that the
object has gone. A tentative track (fewer than min_hits matches) is dropped after one miss.

Scheduling. Each detection source (for example "3a" and "3b", or one unified model) has its own tracker, updated
only on frames where that model ran, so a skipped model does not count as a miss.

Late detections. A detection computed on the frame at t_d < t is moved by the camera motion accumulated since t_d.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from models.hazards.spatial.classes import profile
from ped_assist.tracking.iou_tracker import IoUTracker

TRACKING = {"max_age_s": 1.0, "tentative_misses": 1, "beta": 0.3, "log_s": 3.0, "min_response": 0.05,
            "iou": 0.3, "relink": True, "relink_dist": 0.5, "relink_scale": 2.0}


def new_tracker(p=TRACKING):
    # Expiry is time-based (expire below), so the shared tracker's frame-count limit is switched off
    return IoUTracker(iou_thresh=p["iou"], max_misses=10 ** 9)


def relink(tracker, t, p=TRACKING):
    """Second association stage: a track started on this frame continues a missed track of the same class when its
    box is close to that track's predicted box (centre distance below relink_dist times the larger box diagonal,
    size ratio below relink_scale). IoU fails for thin objects (a pole 15 px wide with a few px of jitter) and after
    a few missed frames; without this, the old track would linger as stale next to its own continuation."""
    if not p["relink"]:
        return
    new = [tr for tr in tracker.tracks.values() if tr.first_t == t and tr.hits == 1]
    for tr in new:
        best, best_d = None, math.inf
        for old in tracker.tracks.values():
            if old.cls != tr.cls or old.misses == 0 or old.hits < tracker.min_hits:
                continue
            ok, dist = close(tr.det.xyxy, old.det.xyxy, p)
            if ok and dist < best_d:
                best, best_d = old, dist
        if best is not None:
            best.det, best.misses, best.last_t = tr.det, 0, t
            best.hits += 1
            best.conf_hist = (best.conf_hist + [tr.det.conf])[-tracker.conf_window:]
            del tracker.tracks[tr.id]


def close(box, other, p=TRACKING):
    """The re-link test: centres closer than relink_dist x the larger diagonal, size ratio below relink_scale."""
    (a, b), (c, d) = _centre_size(box), _centre_size(other)
    dist = math.hypot(a[0] - c[0], a[1] - c[1]) / max(b[2], d[2])
    scale = max(b[0] / max(d[0], 1e-6), d[0] / max(b[0], 1e-6), b[1] / max(d[1], 1e-6), d[1] / max(b[1], 1e-6))
    return dist < p["relink_dist"] and scale < p["relink_scale"], dist


def _centre_size(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return ((x1 + x2) / 2, (y1 + y2) / 2), (w, h, math.hypot(w, h))


def global_shift(prev_gray, gray):
    """Frame-to-frame image translation (dx, dy) in pixels by phase correlation, and its peak response."""
    window = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(gray), window)
    return dx, dy, response


def moved(box, dx, dy):
    x1, y1, x2, y2 = box
    return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


def predict(tracker, dx, dy, t, use_velocity=True):
    """Move every track's box by the camera motion and, for mobile classes, by its own image velocity."""
    for tr in tracker.tracks.values():
        m = tr.meta.setdefault("motion", {"v": (0.0, 0.0), "t": tr.last_t})
        dt = t - m["t"]
        vx, vy = m["v"] if use_velocity and profile(tr.cls).mobile else (0.0, 0.0)
        tr.det = replace(tr.det, xyxy=moved(tr.det.xyxy, dx + vx * dt, dy + vy * dt))
        m.update(t=t, pred=tr.det.xyxy)


def correct(tracker, t, beta=TRACKING["beta"]):
    """After matching: velocity update from the residual between the matched box and its prediction."""
    for tr in tracker.tracks.values():
        m = tr.meta.get("motion")
        if m is None or tr.last_t != t or tr.misses:
            continue                        # created on this frame, or not matched
        # The residual built up since the previous match (a scheduled model may skip frames)
        dt = t - m.get("matched", tr.first_t)
        m["matched"] = t
        if dt <= 0:
            continue
        (x1, _, x2, y2), (p1, _, p2, q2) = tr.det.xyxy, m["pred"]
        # Bottom centre: the contact point, which the spatial step uses
        rx, ry = (x1 + x2 - p1 - p2) / 2, y2 - q2
        m["v"] = (m["v"][0] + beta * rx / dt, m["v"][1] + beta * ry / dt)


def expire(tracker, t, max_age_s=TRACKING["max_age_s"], p=TRACKING):
    """Drop tracks whose evidence is older than max_age_s, and tentative tracks after a miss; returns the confirmed
    tracks that expired (their evidence is too old; that is not evidence that the object has gone)."""
    expired = []
    for tid, tr in list(tracker.tracks.items()):
        tentative = tr.hits < tracker.min_hits
        if t - tr.last_t > max_age_s or (tentative and tr.misses > p["tentative_misses"]):
            del tracker.tracks[tid]
            if not tentative:
                expired.append(tr)
    return expired


def log_motion(log, t, dx, dy, keep_s=TRACKING["log_s"]):
    """Cumulative camera image motion (t, x, y), kept for keep_s seconds."""
    x, y = (log[-1][1], log[-1][2]) if log else (0.0, 0.0)
    log.append((t, x + dx, y + dy))
    while log and log[0][0] < t - keep_s:
        log.popleft()


def align(dets, t_det, log):
    """Move detections made on the frame at t_det into the current frame."""
    if not log or t_det >= log[-1][0]:
        return dets
    then = next((entry for entry in reversed(log) if entry[0] <= t_det), log[0])
    dx, dy = log[-1][1] - then[1], log[-1][2] - then[2]
    return [replace(d, xyxy=moved(d.xyxy, dx, dy)) for d in dets]


def new_motion_log():
    return deque()
