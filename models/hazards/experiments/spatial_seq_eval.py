"""Metrics and the diagnostic video for one real-detector sequence of spatial_sequences.py.

Configurations (same frames and cached detections; detections at conf >= 0.35, the runtime threshold):
  v0                 v0 behaviour: missed tracks dropped (frame-count expiry), no prediction, duplicates kept
  v1                 persistence, prediction, duplicate merging; horizon and walking direction from the truth
                     (labelled "imu": an IMU that also knows the walking direction)
  v1_no_merge        as v1 without duplicate merging
  v1_3b_every3       as v1, but Model 3B runs only on every third frame (adaptive scheduling)
  v1_imu_no_heading  as v1, but the walking direction is unknown (heading 0: the corridor follows the camera)
  v1_vp              smoothed vanishing-point horizon (no heading) and the ground region: the RGB-only pipeline
  v1_vp_every3_no_ground  as v1_vp with the horizon estimated every third frame and no ground region (edge cost)
A reported hazard matches a truth object when the boxes overlap with IoU >= 0.3 and the classes agree (phase 3:
the class groups agree, and overlapping same-group truth objects of frame 0 are merged first). Truth path
relevance is the same rule applied to the truth box under the true horizon.
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from models.hazards.spatial import geometry as geo
from models.hazards.spatial import observation as obsv
from models.hazards.spatial.classes import group
from models.hazards.spatial.frame import new_state, step
from models.hazards.spatial.overlay import draw_result
from ped_assist.contracts.types import Detection
from ped_assist.tracking.iou_tracker import iou

P2 = dict(groups=False, footprint="box")         # phase 2 behaviour: association within a class, box footprint
CONFIGS = {"v0": dict(P2, persistence=False, prediction=False, merge=False), "v1": P2,
           "v1_no_merge": dict(P2, merge=False), "v1_3b_every3": dict(P2, every3=True),
           "v1_imu_no_heading": dict(P2, heading=False), "v1_vp": dict(P2, horizon="vp_smooth", ground=True),
           "v1_vp_every3_no_ground": dict(P2, horizon="vp_smooth", horizon_period=3)}
# Phase 3: class groups and votes, contact-profile footprint (with the ground region), persistence durations
CONFIGS_V2 = {"v1_same_metric": dict(P2, ground=True), "v2": dict(ground=True), "v2_class_gated": dict(ground=True, groups=False),
              "v2_box": dict(ground=True, footprint="box"), "v2_age_0.5": dict(ground=True, max_age_s=0.5),
              "v2_age_2": dict(ground=True, max_age_s=2.0)}
MIN_CONF = 0.35


def run(seq, cfg, fps, opt, on_frame=None):
    frames, dets, objects, truth = seq
    H, W = frames[0].shape[:2]
    mode = opt.get("horizon", "external")
    state = new_state(W, H, cfg, mode, ground=opt.get("ground", False), persistence=opt.get("persistence", True),
                      prediction=opt.get("prediction", True), merge=opt.get("merge", True),
                      groups=opt.get("groups", True), footprint=opt.get("footprint", "profile"),
                      max_age_s=opt.get("max_age_s", 1.0),
                      horizon_period=opt.get("horizon_period", 1))
    c, seen, latency = defaultdict(float), {}, []
    for i, (image, by_source, (boxes, hz_true)) in enumerate(zip(frames, dets, truth)):
        t = i / fps
        if mode == "external":
            state["horizon"] = hz_true._replace(source="imu", conf=1.0,
                                                heading=hz_true.heading if opt.get("heading", True) else 0.0)
        given = {s: [d for d in v if d.conf >= MIN_CONF] for s, v in by_source.items()}
        if opt.get("every3") and i % 3:
            given["3b"] = None
        result, ms = step(state, image, given, t)
        latency.append(ms)
        if on_frame:
            on_frame(i, image, result, ms, hz_true)
        score(result, given, boxes, hz_true, objects, cfg, W, H, c, seen)
    for decisions in (s["decisions"] for s in seen.values()):
        c["flips"] += sum(a[0] != b[0] for a, b in zip(decisions, decisions[1:]))
        c["true_flips"] += sum(a[1] != b[1] for a, b in zip(decisions, decisions[1:]))
        c["report_frames"] += len(decisions)
    c["objects_reported"] = len(seen)
    c["tracks"] = sum(len(s["tracks"]) for s in seen.values())
    return c, latency


def score(result, given, boxes, hz_true, objects, cfg, W, H, c, seen):
    found = {oid for oid, b in boxes.items() for v in given.values() if v
             for d in v if group(d.cls) == group(objects[oid].cls) and iou(d.xyxy, b) >= 0.3}
    pairs = sorted(((iou(it["box"], b), k, oid) for k, it in enumerate(result["hazards"]) for oid, b in boxes.items()
                    if group(it["obs"].cls) == group(objects[oid].cls)), reverse=True)
    match, used = {}, set()
    for v, k, oid in pairs:
        if v >= 0.3 and oid not in match and k not in used:
            match[oid] = k
            used.add(k)
    for v in given.values():
        for d in v or []:
            c["raw_flat" if d.cls == "surface_damage" else "raw_upright"] += 1
    for it in result["hazards"]:
        c["hazard_" + it["obs"].kind] += 1
        c["hazard_stale"] += it["status"] != "observed"
    c["duplicates"] += len(result["duplicates"])
    for oid, box in boxes.items():
        rel = obsv.observe(Detection(objects[oid].cls, 1.0, box), hz_true._replace(source="truth"), W, H, cfg).relevance
        it = result["hazards"][match[oid]] if oid in match else None
        if rel == 1:
            key = "found" if oid in found else "missed"
            c[f"in_path_{key}"] += 1
            c[f"in_path_{key}_reported"] += it is not None
        if it is None:
            continue
        s = seen.setdefault(oid, {"decisions": [], "tracks": set()})
        track = (it["source"], it["track"].id)
        c["id_switches"] += bool(s["tracks"]) and s.get("last") != track
        s["last"] = track
        s["tracks"].add(track)
        s["decisions"].append((it["state"]["in_path"], rel >= 0.5))
        if rel == 0:
            c["outside_reported"] += 1
            c["false_in_path"] += it["state"]["in_path"]
        elif rel == 1:
            c["inside_reported"] += 1
            c["missed_in_path"] += not it["state"]["in_path"]


def summarise(c, latency, fps, frames):
    ratio = lambda a, b: round(c[a] / c[b], 4) if c[b] else None
    lat = {k: np.array([ms[k] for ms in latency]) for k in latency[0]}
    return {"continuity_found": ratio("in_path_found_reported", "in_path_found"),
            "continuity_missed": ratio("in_path_missed_reported", "in_path_missed"),
            "in_path_object_frames": int(c["in_path_found"] + c["in_path_missed"]),
            "detector_miss_share": round(c["in_path_missed"] / max(c["in_path_found"] + c["in_path_missed"], 1), 4),
            "false_in_path": ratio("false_in_path", "outside_reported"),
            "missed_in_path": ratio("missed_in_path", "inside_reported"),
            "excess_flips_min": round((c["flips"] - c["true_flips"]) / max(c["report_frames"] / fps / 60, 1e-9), 3),
            "id_switches": int(c["id_switches"]), "tracks_per_object": ratio("tracks", "objects_reported"),
            "detections_per_frame": {k: round(c["raw_" + k] / frames, 3) for k in ("upright", "flat")},
            "hazards_per_frame": {k: round(c["hazard_" + k] / frames, 3) for k in ("upright", "flat")},
            "duplicates_per_frame": round(c["duplicates"] / frames, 3),
            "stale_share": round(c["hazard_stale"] / max(c["hazard_upright"] + c["hazard_flat"], 1), 4),
            "latency_ms": {k: {"mean": round(float(v.mean()), 3), "p95": round(float(np.percentile(v, 95)), 3)}
                           for k, v in lat.items()}}


def evaluate_sequence(seq, cfg, fps, configs=None):
    out = {}
    for name, opt in (configs or CONFIGS).items():
        c, latency = run(seq, cfg, fps, opt)
        out[name] = summarise(c, latency, fps, len(seq[0]))
    out["objects"] = len(seq[2])
    return out


def write_video(seq, cfg, fps, path, stills=(0, 45, 90, 135)):
    """The diagnostic overlay of the full v1 pipeline (vanishing-point horizon, ground region) as an MP4."""
    H, W = seq[0][0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    def on_frame(i, image, result, ms, hz_true):
        img = draw_result(image, result, cfg, f"t={i / fps:.2f}s  3A + 3B, vanishing-point horizon", ms)
        xs, ys = geo.horizon_to_image([-W, W], [0, 0], hz_true, W, H)
        cv2.line(img, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), (0, 255, 0), 1, cv2.LINE_AA)
        writer.write(img)
        if i in stills:
            cv2.imwrite(str(path.with_name(f"{path.stem}_{i:03d}.jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 85])

    run(seq, cfg, fps, CONFIGS["v1_vp"], on_frame)
    writer.release()
