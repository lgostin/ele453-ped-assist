"""Spatial perception for one frame: the standalone pipeline the shared runtime would call after detection.

  horizon -> camera motion -> tracking per detection source (class groups, prediction, persistence, expiry)
  -> per-track ground contact, proximity, relevance and their uncertainty -> temporal state
  -> duplicates merged -> ranked hazards,
  plus the optional appearance-based ground region (contact profiles) and the non-ground blobs in the corridor.

Detections: a list (one source, computed on this frame), or {source: list | (list, t_det) | None}. None means that
model did not run on this frame (adaptive scheduling); t_det is the time of the frame the detections were computed
on (late results). Only class names matter (classes.py), so separate Model 3A + 3B outputs and one unified model
work the same way.

Hazard status: "observed" (the last run of its model detected it), "persisted" (missed since; box kept, moved only
by the camera motion), "predicted" (missed since; a mobile object moved by its own estimated velocity too).
"expired" observations leave the hazard list and are listed once in result["expired"]. An empty list, a missed
detection or an expired observation never means the path is free or that the object has gone.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import replace

import cv2

from models.hazards.spatial import classes
from models.hazards.spatial import geometry as geo
from models.hazards.spatial import observation as obsv
from models.hazards.spatial import tracking as trk
from models.hazards.spatial.ground_region import corridor_blobs, ground_mask
from models.hazards.spatial.horizon import estimate_horizon, smooth_horizon
from models.hazards.spatial.temporal import certainty, hazard_score, path_state, rank, update_track
from ped_assist.tracking.iou_tracker import IoUTracker, iou

MOTION_WIDTH = 160      # phase correlation runs on a copy this wide
CLASS_VOTES = 15        # detections in a track's class vote


def new_state(W, H, cfg: geo.SpatialConfig, horizon_mode="vp_smooth", motion_comp=True, ground=True,
              persistence=True, prediction=True, horizon_period=1, merge=True, groups=True, footprint="profile",
              max_age_s=trk.TRACKING["max_age_s"], pre_merge=False, min_hits=None):
    """horizon_mode: prior | vp (raw per frame) | vp_smooth | external (set state["horizon"] yourself).

    persistence, prediction, merge and groups False give the v0 behaviour: frame-count expiry, missed tracks not
    reported, no motion prediction, overlapping duplicates kept, association only within a class.
    footprint: box | profile (contact profile from the ground region; needs ground=True).
    pre_merge: apply the duplicate rule to each source's detections before tracking too (phase 6: with 3A's NMS IoU
    0.7, overlapping boxes on one object otherwise grow parallel tracks whose reported identity alternates).
    min_hits: {source: matches before a track is confirmed}; default the shared tracker's 3.
    """
    prior = geo.prior_horizon(W, H, cfg)
    return {"cfg": cfg, "W": W, "H": H, "mode": horizon_mode, "motion_comp": motion_comp, "ground": ground,
            "persistence": persistence, "prediction": prediction, "horizon_period": horizon_period, "merge": merge,
            "groups": groups, "footprint": footprint, "max_age_s": max_age_s, "pre_merge": pre_merge,
            "min_hits": min_hits or {},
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
            trackers[source].min_hits = state.get("min_hits", {}).get(source, trackers[source].min_hits)
        tracker = trackers[source]
        aligned = trk.align(list(dets), t_det, state["log"])
        if state.get("pre_merge"):
            aligned = suppress_duplicates(aligned)
        # Association within class groups: a bollard that the detector calls a cone the next frame stays one track
        grouped = [replace(d, cls=classes.group(d.cls)) for d in aligned] if state["groups"] else aligned
        original = {id(g): d.cls for g, d in zip(grouped, aligned)}
        # Tracks are stamped with the capture time of their evidence, so a late result has its true age
        tracker.update(grouped, t_det)
        if state["persistence"]:
            trk.relink(tracker, t_det)
        trk.correct(tracker, t_det)
        for tr in tracker.tracks.values():
            if tr.misses == 0 and tr.last_t == t_det:
                updated.add((source, tr.id))
                votes = tr.meta.setdefault("votes", deque(maxlen=CLASS_VOTES))
                votes.append((original.get(id(tr.det), tr.det.cls), tr.det.conf))
    reported, expired = [], []
    for source, tracker in sorted(trackers.items()):
        if state["persistence"]:
            expired += [(source, tr) for tr in trk.expire(tracker, t, state["max_age_s"])]
        for tr in sorted(tracker.tracks.values(), key=lambda tr: tr.id):
            if tr.hits >= tracker.min_hits and (state["persistence"] or tr.misses == 0):
                reported.append((source, tr))
    return reported, updated, expired


def voted_class(track):
    """Confidence-weighted vote over the track's recent detections: (class, share of the vote)."""
    votes = track.meta.get("votes")
    if not votes:
        return track.cls, 1.0
    total = defaultdict(float)
    for cls, conf in votes:
        total[cls] += conf
    best = max(sorted(total), key=lambda c: total[c])
    return best, total[best] / sum(total.values())


def status(track, state):
    if track.misses == 0:
        return "observed"
    return "predicted" if state["prediction"] and classes.profile(voted_class(track)[0]).mobile else "persisted"


def overlapping(a, b, iou_min=0.5, cover_min=0.8):
    """The duplicate rule: IoU >= iou_min, or the smaller box lies >= cover_min inside the larger."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iou(a, b) >= iou_min or inter >= cover_min * smaller


def suppress_duplicates(dets):
    """Detections of one source without the less confident one of each overlapping same-group pair."""
    kept = []
    for d in sorted(dets, key=lambda d: -d.conf):
        if not any(classes.group(k.cls) == classes.group(d.cls) and overlapping(k.xyxy, d.xyxy) for k in kept):
            kept.append(d)
    return kept


def merge_duplicates(items, iou_min=0.5, cover_min=0.8):
    """Split items into kept hazards and duplicates of a kept one (same class, IoU >= iou_min, or the smaller box
    lies >= cover_min inside the larger). A detector often leaves two overlapping boxes on one large object; they
    would become two tracks taking turns, and repeated alerts. The observed, older track keeps the identity."""
    kept, duplicates = [], []
    order = lambda it: (it["status"] != "observed", -it["track"].hits, it["source"], it["track"].id)
    for it in sorted(items, key=order):
        for k in kept:
            same = classes.group(k["obs"].cls) == classes.group(it["obs"].cls)
            if same and overlapping(it["box"], k["box"], iou_min, cover_min):
                duplicates.append(dict(it, duplicate_of=(k["source"], k["track"].id)))
                break
        else:
            kept.append(it)
    return kept, duplicates


def step(state, image, detections, t, shift=None):
    """Update the state with one frame and its detections; returns the frame result and stage timings (ms).
    shift: the image motion since the previous frame (dx, dy) when it is known already (replay, gyroscope);
    otherwise phase correlation on the image measures it (motion_comp)."""
    cfg, W, H = state["cfg"], state["W"], state["H"]
    ms, t0 = {}, time.perf_counter()
    if state["mode"] in ("vp", "vp_smooth") and state["frame"] % state["horizon_period"] == 0:
        meas = estimate_horizon(image, state["prior"], geo.focal_px(W, H, cfg))
        state["horizon"] = meas if state["mode"] == "vp" else smooth_horizon(state["horizon"], meas, H)
    state["frame"] += 1
    hz = state["horizon"]
    t1 = time.perf_counter()
    if shift is not None:
        dx, dy = shift
    else:
        dx, dy = _camera_motion(state, image) if state["motion_comp"] else (0.0, 0.0)
    trk.log_motion(state["log"], t, dx, dy)
    reported, updated, expired = _track(state, detections, t, dx, dy)
    t2 = time.perf_counter()

    mask, mask_scale, blobs = None, 1.0, []
    if state["ground"]:
        mask, mask_scale, _ = ground_mask(image, hz)
    t3 = time.perf_counter()
    profile_input = (mask, mask_scale) if mask is not None and state["footprint"] == "profile" else None
    others = [tr.det for _, tr in reported]
    items = []
    for source, tr in reported:
        age = t - tr.last_t
        cls, share = voted_class(tr)
        obs = obsv.observe(replace(tr.det, cls=cls), hz, W, H, cfg, others, tr.id, profile_input)
        smoothed = update_track(tr, obs, t, fresh=(source, tr.id) in updated)
        cert = certainty(tr, obs, hz, age)
        items.append({"source": source, "track": tr, "box": tr.det.xyxy, "obs": obs, "state": smoothed,
                      "certainty": cert, "score": hazard_score(obs, smoothed, cert, cfg),
                      "status": status(tr, state), "age_s": age, "class_share": share,
                      "path": path_state(smoothed["in_path"], obs.relevance_range)})
    items, duplicates = merge_duplicates(items) if state["merge"] else (items, [])
    corridor = geo.corridor_polygon(hz, W, H, cfg)
    if mask is not None:
        blobs = corridor_blobs(mask, mask_scale, corridor)
    t4 = time.perf_counter()
    ms.update(horizon=1000 * (t1 - t0), tracking=1000 * (t2 - t1), ground=1000 * (t3 - t2),
              geometry=1000 * (t4 - t3), total=1000 * (t4 - t0))
    gone = [{"source": s, "track": tr, "cls": voted_class(tr)[0], "box": tr.det.xyxy, "age_s": t - tr.last_t,
             "status": "expired"} for s, tr in expired]
    return {"horizon": hz, "corridor": corridor, "hazards": rank(items), "duplicates": duplicates, "expired": gone,
            "tracks": [tr for _, tr in reported],
            "ground": mask, "ground_scale": mask_scale, "blobs": blobs, "shift": (dx, dy)}, ms
