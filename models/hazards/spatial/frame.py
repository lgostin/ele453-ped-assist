"""Spatial perception for one frame: the prototype of what the shared runtime would call after detection.

  horizon (vanishing point, smoothed; or a depth/IMU horizon) -> camera-motion compensation -> IoU tracking
  -> per-track ground contact, proximity and relevance -> temporal smoothing and time to contact
  -> ranked hazards; plus the appearance-based ground region and the non-ground blobs in the corridor.

Ranked hazards are positive observations only. An empty list never means the path is free.
"""
from __future__ import annotations

import time

import cv2

from models.hazards.spatial import geometry as geo
from models.hazards.spatial.ground_region import corridor_blobs, ground_mask
from models.hazards.spatial.horizon import estimate_horizon, smooth_horizon
from models.hazards.spatial.temporal import (certainty, global_shift, hazard_score, rank, shift_tracks,
                                             update_track)
from ped_assist.tracking.iou_tracker import IoUTracker

MOTION_WIDTH = 160      # phase correlation runs on a copy this wide


def new_state(W, H, cfg: geo.SpatialConfig, horizon_mode="vp_smooth", motion_comp=True, ground=True):
    """horizon_mode: prior | vp (raw per frame) | vp_smooth | external (set state["horizon"] yourself)."""
    return {"cfg": cfg, "W": W, "H": H, "mode": horizon_mode, "motion_comp": motion_comp, "ground": ground,
            "prior": geo.prior_horizon(W, H, cfg), "horizon": geo.prior_horizon(W, H, cfg),
            "tracker": IoUTracker(), "prev_gray": None}


def step(state, image, detections, t):
    """Update the state with one frame and its detections; returns the frame result and stage timings (ms)."""
    cfg, W, H = state["cfg"], state["W"], state["H"]
    ms = {}
    t0 = time.perf_counter()
    if state["mode"] in ("vp", "vp_smooth"):
        meas = estimate_horizon(image, state["prior"], geo.focal_px(W, H, cfg))
        state["horizon"] = meas if state["mode"] == "vp" else smooth_horizon(state["horizon"], meas, H)
    hz = state["horizon"]
    t1 = time.perf_counter()
    ms["horizon"] = 1000 * (t1 - t0)

    tracker = state["tracker"]
    if state["motion_comp"]:
        scale = MOTION_WIDTH / W
        gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        if state["prev_gray"] is not None:
            dx, dy, response = global_shift(state["prev_gray"], gray)
            if response > 0.05:          # a flat or changing scene gives no reliable peak
                shift_tracks(tracker, dx / scale, dy / scale)
        state["prev_gray"] = gray
    tracks = tracker.update(detections, t)
    t2 = time.perf_counter()
    ms["tracking"] = 1000 * (t2 - t1)

    others = [tr.det for tr in tracks]
    items = []
    for tr in tracks:
        obs = geo.observe(tr.det, hz, W, H, cfg, others, tr.id)
        smoothed = update_track(tr, obs, t)
        cert = certainty(tr, obs, hz)
        items.append({"obs": obs, "state": smoothed, "certainty": cert,
                      "score": hazard_score(obs, smoothed, cert, cfg)})
    corridor = geo.corridor_polygon(hz, W, H, cfg)
    t3 = time.perf_counter()
    ms["geometry"] = 1000 * (t3 - t2)

    mask, mask_scale, blobs = None, 1.0, []
    if state["ground"]:
        mask, mask_scale, _ = ground_mask(image, hz)
        blobs = corridor_blobs(mask, mask_scale, corridor)
    ms["ground"] = 1000 * (time.perf_counter() - t3)
    return {"horizon": hz, "corridor": corridor, "hazards": rank(items), "tracks": tracks,
            "ground": mask, "ground_scale": mask_scale, "blobs": blobs}, ms
