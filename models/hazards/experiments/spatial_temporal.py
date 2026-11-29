#!/usr/bin/env python3
"""Temporal behaviour of the spatial pipeline on synthetic scenes with exact truth (CPU only, no network).

For every scene (spatial_scenes.py), seed and configuration: render each frame, simulate the detector (box jitter,
burst misses, one-frame false positives), run frame.step, and compare each reported hazard with the true object it
came from (a simulated detection carries its object id in Detection.model). An object-frame is one object in one
frame. Metrics:
  continuity        share of object-frames truly in the corridor (visible, 0 < d <= lookahead) that are reported,
                    split by whether the detector found the object on that frame
  false_in_path     share of reported object-frames decided in the path although truly outside the margin
  missed_in_path    share of reported object-frames truly in the corridor but decided outside the path
  excess_flips_min  in-path decision changes per reported object-minute, minus the true changes on the same frames
  drift             share of stale object-frames whose predicted box misses the true box (IoU < 0.3)
  tail_s            how long an object is still reported after it left the frame (mean over objects that left)
  ghosts_min        reported object-frames from false positives, per minute
  id_switches, tracks_per_object, first_report_s, distance error |log(d / d_true)|, band agreement,
  ttc_rel_err (approaching objects in the corridor, true tau < 6 s), latency mean / p95 per stage

  python models/hazards/experiments/spatial_temporal.py --out results/hazards/spatial_v1/temporal_metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.spatial_render import ground_texture, render  # noqa: E402
from models.hazards.experiments.spatial_scenes import SCENES  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import synthetic as sy  # noqa: E402
from models.hazards.spatial.frame import new_state, step  # noqa: E402
from ped_assist.tracking.iou_tracker import iou  # noqa: E402

BASE = dict(horizon="imu", persistence=True, prediction=True, merge=True, motion_comp=True, miss_rate=0.15, burst=0.6,
            jitter=0.03, fp_rate=0.05, sources="unified", latency_frames=0, align=True, groups=True, ground=False,
            footprint="box", max_age_s=1.0, confusion={})
CONFIGS = {
    "v0": dict(persistence=False, prediction=False, merge=False), "v1": {}, "v1_no_prediction": dict(prediction=False),
    "v1_no_motion_comp": dict(motion_comp=False), "v1_perfect_detector": dict(miss_rate=0.0, jitter=0.0, fp_rate=0.0),
    "v0_misses_30": dict(persistence=False, prediction=False, merge=False, miss_rate=0.3),
    "v1_misses_30": dict(miss_rate=0.3),
    "v1_jitter_6": dict(jitter=0.06), "horizon_fixed": dict(horizon="fixed"), "horizon_vp": dict(horizon="vp_smooth"),
    "horizon_imu_heading": dict(horizon="imu_heading"), "separate_3a_3b_every3": dict(sources="separate"),
    "latency_100ms": dict(latency_frames=3), "latency_100ms_no_align": dict(latency_frames=3, align=False),
}
IMU_NOISE_DEG = 0.5


def horizon_for(scene, t, mode, rng, first):
    if mode == "fixed":
        return first
    noise = rng.normal(0, IMU_NOISE_DEG, 2)
    noisy = replace(scene, pose=lambda s: tuple(a + b for a, b in zip(scene.pose(s), (*noise, 0.0))))
    hz = sy.truth_horizon(noisy, t)._replace(source="imu")
    return hz if mode == "imu_heading" else hz._replace(heading=0.0)


def deliver(dets, ids, i, fps, opt, queue):
    """Detections as the runtime would receive them: per source, possibly late, possibly not run on this frame."""
    queue.append((dets, ids, i / fps))
    if len(queue) <= opt["latency_frames"]:
        return {}, []
    dets, ids, t_det = queue.pop(0)
    t_det = t_det if opt["align"] else i / fps
    if opt["sources"] == "unified":
        return {"env": (dets, t_det)}, ids
    flat = [d.cls == "surface_damage" for d in dets]
    run_3b = i % 3 == 0
    out = {"3a": ([d for d, f in zip(dets, flat) if not f], t_det),
           "3b": ([d for d, f in zip(dets, flat) if f], t_det) if run_3b else None}
    return out, [o for o, f in zip(ids, flat) if not f or run_3b]


def run(scene, seed, opt, cfg, texture, horizon_fn=None, hook=None):
    """horizon_fn(scene, t) -> Horizon overrides opt["horizon"]; hook(t, result, scene, boxes, c) sees every frame."""
    sim = sy.DetectorSim(opt["miss_rate"], opt["burst"], opt["jitter"], opt["fp_rate"], seed,
                         confusion=opt["confusion"])
    rng = np.random.default_rng(seed + 1000)
    mode = "vp_smooth" if opt["horizon"] == "vp_smooth" else "external"
    state = new_state(sy.W, sy.H, cfg, mode, opt["motion_comp"], ground=opt["ground"],
                      persistence=opt["persistence"], prediction=opt["prediction"], merge=opt["merge"],
                      groups=opt["groups"], footprint=opt["footprint"], max_age_s=opt["max_age_s"])
    first = sy.truth_horizon(scene, 0)._replace(heading=0.0, source="fixed")
    classes = {i: o.cls for i, o in enumerate(scene.objects)}
    c, queue, n = defaultdict(float), [], int(scene.duration * scene.fps)
    seen, latency, err = defaultdict(dict), [], defaultdict(list)
    for i in range(n):
        t = i / scene.fps
        boxes = {oid: b for oid, o in enumerate(scene.objects) if (b := sy.truth_box(o, scene, t)) is not None}
        dets, ids = sim.detect(boxes, classes)
        dets = [replace(d, model=f"sim:{oid}") for d, oid in zip(dets, ids)]
        delivered, found = deliver(dets, ids, i, scene.fps, opt, queue)
        if horizon_fn is not None:
            state["horizon"] = horizon_fn(scene, t)
        elif mode == "external":
            state["horizon"] = horizon_for(scene, t, opt["horizon"], rng, first)
        result, ms = step(state, render(scene, t, texture), delivered, t)
        if hook is not None:
            hook(t, result, scene, boxes, c)
        latency.append(ms)
        reported = {}
        for it in result["hazards"]:
            oid = int(it["track"].det.model.split(":")[1])
            seen["_tracks"].setdefault((it["source"], it["track"].id), set()).add(oid)
            if oid < 0:
                c["ghost_frames"] += 1
            else:
                reported.setdefault(oid, it)
        score_frame(scene, t, boxes, found, reported, cfg, c, seen, err)
    finish(seen, scene, c)
    c["frames"] += n
    return c, err, latency


def score_frame(scene, t, boxes, found, reported, cfg, c, seen, err):
    for oid, obj in enumerate(scene.objects):
        dist, _, gap, _ = sy.truth_geometry(obj, scene, t, cfg)
        if oid in reported:
            it = reported[oid]
            c["class_total"] += 1
            c["class_correct"] += it["obs"].cls == obj.cls
            c[f"path_{it['path']}"] += 1
            c["path_in_false"] += it["path"] == "in" and gap >= cfg.path_margin
            c["path_out_missed"] += it["path"] == "out" and gap == 0
            if it["status"] != "observed" and gap >= cfg.path_margin:
                c["stale_outside"] += 1
                c["stale_false_in_path"] += it["state"]["in_path"]
        s = seen[oid]
        it = reported.get(oid)
        if oid in boxes:
            s.setdefault("first_visible", t)
            s["last_visible"] = t
            if gap == 0 and 0 < dist <= cfg.lookahead:
                key = "found" if oid in found else "missed"
                c[f"in_corridor_{key}"] += 1
                c[f"in_corridor_{key}_reported"] += it is not None
        if it is None:
            continue
        stale = it["status"] != "observed"
        s.setdefault("first_report", t)
        s["last_report"] = t
        track = (it["source"], it["track"].id)
        c["id_switches"] += "track" in s and s["track"] != track
        s["track"] = track
        s.setdefault("tracks", set()).add(track)
        in_path = it["state"]["in_path"]
        s.setdefault("decisions", []).append((in_path, gap < cfg.path_margin / 2))
        if oid in boxes and stale:
            c["stale_visible"] += 1
            c["stale_drift"] += iou(it["box"], boxes[oid]) < 0.3
            c[f"visible_{it['status']}"] += 1
            c[f"drift_{it['status']}"] += iou(it["box"], boxes[oid]) < 0.3
        if gap >= cfg.path_margin:
            c["outside_reported"] += 1
            c["false_in_path"] += in_path
        elif gap == 0:
            c["inside_reported"] += 1
            c["missed_in_path"] += not in_path
        d = it["state"]["dist"]
        if dist > 0.3 and math.isfinite(d) and d > 0:
            err["stale" if stale else "observed"].append(abs(math.log(d / dist)))
            band = lambda x: 0 if x < cfg.near else (1 if x < cfg.mid else 2)
            c["band_total"] += 1
            c["band_agree"] += band(d) == band(dist)
        closing = scene.speed - obj.vz
        if scene.walk is None and gap == 0 and closing > 0 and 0 < dist * scene.h_c / closing < 6 and math.isfinite(it["state"]["ttc"]):
            err["ttc"].append(abs(it["state"]["ttc"] / (dist * scene.h_c / closing) - 1))


def finish(seen, scene, c):
    tracks = seen.pop("_tracks", {})
    c["tracks_total"] += len(tracks)
    # A track that has followed two different real objects (an absorbed false positive does not count)
    c["tracks_mixed"] += sum(len({o for o in oids if o >= 0}) > 1 for oids in tracks.values())
    for s in seen.values():
        if "first_report" not in s:
            continue
        c["objects_reported"] += 1
        c["tracks"] += len(s["tracks"])
        dec = s["decisions"]
        c["flips"] += sum(a[0] != b[0] for a, b in zip(dec, dec[1:]))
        c["true_flips"] += sum(a[1] != b[1] for a, b in zip(dec, dec[1:]))
        c["report_frames"] += len(dec)
        if s["first_visible"] <= scene.duration - 1:
            c["first_report_s"] += s["first_report"] - s["first_visible"]
            c["first_report_n"] += 1
        if s["last_visible"] < scene.duration - 1 / scene.fps:
            c["tail_s"] += max(0.0, s["last_report"] - s["last_visible"])
            c["tail_n"] += 1


def summarise(c, err, latency, fps=30.0):
    ratio = lambda a, b: round(c[a] / c[b], 4) if c[b] else None
    minutes = c["frames"] / fps / 60
    lat = {k: np.array([ms[k] for ms in latency]) for k in latency[0]}
    return {
        "continuity_found": ratio("in_corridor_found_reported", "in_corridor_found"),
        "continuity_missed": ratio("in_corridor_missed_reported", "in_corridor_missed"),
        "in_corridor_object_frames": int(c["in_corridor_found"] + c["in_corridor_missed"]),
        "false_in_path": ratio("false_in_path", "outside_reported"),
        "missed_in_path": ratio("missed_in_path", "inside_reported"),
        "excess_flips_min": round((c["flips"] - c["true_flips"]) / max(c["report_frames"] / fps / 60, 1e-9), 3),
        "drift": ratio("stale_drift", "stale_visible"), "tail_s": ratio("tail_s", "tail_n"),
        "drift_persisted": ratio("drift_persisted", "visible_persisted"),
        "drift_predicted": ratio("drift_predicted", "visible_predicted"),
        "ghosts_min": round(c["ghost_frames"] / minutes, 2), "id_switches": int(c["id_switches"]),
        "tracks_per_object": ratio("tracks", "objects_reported"),
        "first_report_s": ratio("first_report_s", "first_report_n"),
        "distance_abs_log_err_observed": round(float(np.median(err["observed"])), 4) if err["observed"] else None,
        "distance_abs_log_err_stale": round(float(np.median(err["stale"])), 4) if err["stale"] else None,
        "band_agreement": ratio("band_agree", "band_total"),
        "class_accuracy": ratio("class_correct", "class_total"),
        "tracks_mixing_objects": ratio("tracks_mixed", "tracks_total"),
        "stale_false_in_path": ratio("stale_false_in_path", "stale_outside"),
        "path_in_share": ratio("path_in", "class_total"), "path_uncertain_share": ratio("path_uncertain", "class_total"),
        "path_in_false": ratio("path_in_false", "path_in"), "path_out_missed": ratio("path_out_missed", "path_out"),
        "ttc_rel_err_median": round(float(np.median(err["ttc"])), 3) if err["ttc"] else None,
        "latency_ms": {k: {"mean": round(float(v.mean()), 3), "p95": round(float(np.percentile(v, 95)), 3)}
                       for k, v in lat.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg, texture, results = geo.SpatialConfig(), ground_texture(), {}
    for name in args.configs.split(","):
        opt = dict(BASE, **CONFIGS[name])
        total, total_err, total_lat, by_scene = defaultdict(float), defaultdict(list), [], {}
        for scene_name, make in SCENES.items():
            sc, se, sl = defaultdict(float), defaultdict(list), []
            for seed in range(args.seeds):
                c, err, lat = run(make(), seed, opt, cfg, texture)
                for k, v in c.items():
                    sc[k] += v
                for k, v in err.items():
                    se[k] += v
                sl += lat
            by_scene[scene_name] = summarise(sc, se, sl)
            for k, v in sc.items():
                total[k] += v
            for k, v in se.items():
                total_err[k] += v
            total_lat += sl
        results[name] = {"options": opt, "all": summarise(total, total_err, total_lat), "by_scene": by_scene}
        print(name, json.dumps(results[name]["all"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
