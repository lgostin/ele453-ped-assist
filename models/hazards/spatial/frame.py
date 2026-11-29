"""Spatial perception for one frame: the standalone pipeline the shared runtime would call after detection.

  horizon -> camera motion -> tracking per detection source (prediction, persistence, expiry)
  -> per-track ground contact, proximity, relevance and their uncertainty -> temporal state
  -> duplicates merged -> ranked hazards,
  plus the optional appearance-based ground region and the non-ground blobs in the corridor.

Detections: a list (one source, computed on this frame), or {source: list | (list, t_det) | None}. None means that
model did not run on this frame (adaptive scheduling); t_det is the time of the frame the detections were computed
on (late results). Only class names matter (classes.py), so separate Model 3A + 3B outputs and one unified model
work the same way.

Hazards are positive observations only: "observed" (the last run of its model saw it) or "stale" (missed since,
kept for up to max_age_s). An empty list, a missed detection or an expired observation never means the path is free.
"""
from __future__ import annotations

import time

import cv2

from models.hazards.spatial import geometry as geo
from models.hazards.spatial import observation as obsv
from models.hazards.spatial import tracking as trk
from models.hazards.spatial.ground_region import corridor_blobs, ground_mask
from models.hazards.spatial.horizon import estimate_horizon, smooth_horizon
from models.hazards.spatial.temporal import certainty, hazard_score, rank, update_track
from ped_assist.tracking.iou_tracker import IoUTracker, iou

MOTION_WIDTH = 160      # phase correlation runs on a copy this wide


def new_state(W, H, cfg: geo.SpatialConfig, horizon_mode="vp_smooth", motion_comp=True, ground=True,
              persistence=True, prediction=True, horizon_period=1, merge=True):
    """horizon_mode: prior | vp (raw per frame) | vp_smooth | external (set state["horizon"] yourself).

    persistence, prediction and merge False give the v0 behaviour: frame-count expiry, missed tracks not reported,
    no motion prediction, overlapping duplicates kept.
    """
    prior = geo.prior_horizon(W, H, cfg)
    return {"cfg": cfg, "W": W, "H": H, "mode": horizon_mode, "motion_comp": motion_comp, "ground": ground,
            "persistence": persistence, "prediction": prediction, "horizon_period": horizon_period, "merge": merge,
            "prior": prior, "horizon": prior, "trackers": {}, "log": trk.new_motion_log(), "prev_gray": None,
            "frame": 0}


def _by_source(detections, t):
    items = detections.items() if isinstance(detections, dict) else [("env", detections)]
    return {s: (v if isinstance(v, tuple) else (v, t)) for s, v in items if v is not None}


def _camera_motion(state, image):
    scale = MOTION_WIDTH / state["W"]
    gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    prev, state["prev_gray"] = state["prev_gray"], gray
    if prev is None:
        return 0.0, 0.0
    dx, dy, response = trk.global_shift(prev, gray)
    # A flat or changing scene gives no reliable peak
    return (dx / scale, dy / scale) if response > trk.TRACKING["min_response"] else (0.0, 0.0)


def _track(state, detections, t, dx, dy):
    trackers = state["trackers"]
    for tracker in trackers.values():
        trk.predict(tracker, dx, dy, t, state["prediction"])
    updated = set()
    for source, (dets, t_det) in _by_source(detections, t).items():
        if source not in trackers:
            trackers[source] = trk.new_tracker() if state["persistence"] else IoUTracker()
        tracker = trackers[source]
        # Tracks are stamped with the capture time of their evidence, so a late result has its true age
        tracker.update(trk.align(list(dets), t_det, state["log"]), t_det)
        if state["persistence"]:
            trk.relink(tracker, t_det)
        trk.correct(tracker, t_det)
        updated |= {(source, tr.id) for tr in tracker.tracks.values() if tr.misses == 0 and tr.last_t == t_det}
    reported = []
    for source, tracker in sorted(trackers.items()):
        if state["persistence"]:
            trk.expire(tracker, t)
        for tr in sorted(tracker.tracks.values(), key=lambda tr: tr.id):
            if tr.hits >= tracker.min_hits and (state["persistence"] or tr.misses == 0):
                reported.append((source, tr))
    return reported, updated


def merge_duplicates(items, iou_min=0.5, cover_min=0.8):
    """Split items into kept hazards and duplicates of a kept one (same class, IoU >= iou_min, or the smaller box
    lies >= cover_min inside the larger). A detector often leaves two overlapping boxes on one large object; they
    would become two tracks taking turns, and repeated alerts. The observed, older track keeps the identity."""
    kept, duplicates = [], []
    order = lambda it: (it["status"] != "observed", -it["track"].hits, it["source"], it["track"].id)
    for it in sorted(items, key=order):
        a = it["box"]
        for k in kept:
            b = k["box"]
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if k["obs"].cls == it["obs"].cls and (iou(a, b) >= iou_min or inter >= cover_min * smaller):
                duplicates.append(dict(it, duplicate_of=(k["source"], k["track"].id)))
                break
        else:
            kept.append(it)
    return kept, duplicates


def step(state, image, detections, t):
    """Update the state with one frame and its detections; returns the frame result and stage timings (ms)."""
    cfg, W, H = state["cfg"], state["W"], state["H"]
    ms, t0 = {}, time.perf_counter()
    if state["mode"] in ("vp", "vp_smooth") and state["frame"] % state["horizon_period"] == 0:
        meas = estimate_horizon(image, state["prior"], geo.focal_px(W, H, cfg))
        state["horizon"] = meas if state["mode"] == "vp" else smooth_horizon(state["horizon"], meas, H)
    state["frame"] += 1
    hz = state["horizon"]
    t1 = time.perf_counter()
    dx, dy = _camera_motion(state, image) if state["motion_comp"] else (0.0, 0.0)
    trk.log_motion(state["log"], t, dx, dy)
    reported, updated = _track(state, detections, t, dx, dy)
    t2 = time.perf_counter()

    others = [tr.det for _, tr in reported]
    items = []
    for source, tr in reported:
        age = t - tr.last_t
        obs = obsv.observe(tr.det, hz, W, H, cfg, others, tr.id)
        smoothed = update_track(tr, obs, t, fresh=(source, tr.id) in updated)
        cert = certainty(tr, obs, hz, age)
        items.append({"source": source, "track": tr, "box": tr.det.xyxy, "obs": obs, "state": smoothed,
                      "certainty": cert, "score": hazard_score(obs, smoothed, cert, cfg),
                      "status": "stale" if tr.misses else "observed", "age_s": age})
    items, duplicates = merge_duplicates(items) if state["merge"] else (items, [])
    corridor = geo.corridor_polygon(hz, W, H, cfg)
    t3 = time.perf_counter()

    mask, mask_scale, blobs = None, 1.0, []
    if state["ground"]:
        mask, mask_scale, _ = ground_mask(image, hz)
        blobs = corridor_blobs(mask, mask_scale, corridor)
    t4 = time.perf_counter()
    ms.update(horizon=1000 * (t1 - t0), tracking=1000 * (t2 - t1), geometry=1000 * (t3 - t2),
              ground=1000 * (t4 - t3), total=1000 * (t4 - t0))
    return {"horizon": hz, "corridor": corridor, "hazards": rank(items), "duplicates": duplicates,
            "tracks": [tr for _, tr in reported],
            "ground": mask, "ground_scale": mask_scale, "blobs": blobs, "shift": (dx, dy)}, ms
