#!/usr/bin/env python3
"""Detector schedules on synthetic scenes with exact truth (walking forward, moving objects; CPU only).

The detector simulator of spatial_temporal.py (15 % burst misses, 3 % jitter, 5 % one-frame false positives) gives
detections for every frame; model3_replay.Scheduler decides which of them reach the Model 3 component and when
(3A: every class except surface_damage; 3B: surface_damage). Horizon and walking direction are exact ("imu").
An object-frame is in the corridor when the object is visible, 0 < d <= lookahead and its footprint overlaps the
corridor (gap 0); outside when gap >= path_margin.

  python models/hazards/experiments/model3_schedule.py --seeds 3 --out results/hazards/model3_v1/schedule_synthetic.json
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
from models.hazards.experiments.model3_replay import SCHEDULES, replay  # noqa: E402
from models.hazards.experiments.spatial_render import ground_texture, render  # noqa: E402
from models.hazards.experiments.spatial_scenes import SCENES  # noqa: E402
from models.hazards.perception.model3 import Model3Perception  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import synthetic as sy  # noqa: E402
from ped_assist.tracking.iou_tracker import iou  # noqa: E402


def detections(scene, seed):
    sim = sy.DetectorSim(0.15, 0.6, 0.03, 0.05, seed)
    classes = {i: o.cls for i, o in enumerate(scene.objects)}
    frames, boxes_all = [], []
    for i in range(int(scene.duration * scene.fps)):
        t = i / scene.fps
        boxes = {oid: b for oid, o in enumerate(scene.objects) if (b := sy.truth_box(o, scene, t)) is not None}
        dets, ids = sim.detect(boxes, classes)
        by = defaultdict(list)
        for d, oid in zip(dets, ids):
            by["3b" if d.cls == "surface_damage" else "3a"].append(replace(d, model=f"sim:{oid}"))
        frames.append(dict(by))
        boxes_all.append(boxes)
    return frames, boxes_all


def score(scene, cfg, outs, boxes_all, c, first):
    for (i, out), boxes in zip(outs, boxes_all):
        t = i / scene.fps
        geo_t = {oid: sy.truth_geometry(o, scene, t, cfg) for oid, o in enumerate(scene.objects)}
        inside = {oid for oid, (d, _, gap, _) in geo_t.items() if oid in boxes and gap == 0 and 0 < d <= cfg.lookahead}
        for oid in inside:
            first[oid].setdefault("in", t)
        reported = {}
        for h in out.hazards:
            oid = int(h.detection_tag.split(":")[1])
            c["eligible_events"] += h.newly_eligible
            c["eligible_stale"] += h.newly_eligible and h.status != "observed"
            if oid < 0:
                c["ghost_frames"] += 1
                c["eligible_ghost"] += h.newly_eligible
                continue
            reported.setdefault(oid, h)
            d, _, gap, _ = geo_t[oid]
            if h.newly_eligible:
                c["eligible_inside" if oid in inside else "eligible_outside" if gap >= cfg.path_margin else "eligible_margin"] += 1
                first[oid]["eligible_n"] = first[oid].get("eligible_n", 0) + 1
                first[oid].setdefault("eligible", t)
            if h.status != "observed" and oid in boxes:
                c["stale_frames"] += 1
                c["stale_drift"] += iou(h.box, boxes[oid]) < 0.3
        for oid in inside:
            c["in_frames"] += 1
            c["in_reported"] += oid in reported
            if oid in reported:
                first[oid].setdefault("reported", t)
                c["in_out"] += reported[oid].path == "out"
                c["in_uncertain"] += reported[oid].path == "uncertain"
                if reported[oid].status == "observed" and math.isfinite(reported[oid].distance) and geo_t[oid][0] > 0:
                    c["dist_n"] += 1
                    c["dist_logerr"] += abs(math.log(reported[oid].distance / geo_t[oid][0]))
                s = first[oid].setdefault("tracks", [])
                if s and s[-1] != reported[oid].track_id:
                    c["id_switches"] += 1
                s.append(reported[oid].track_id)
        for oid, h in reported.items():
            if geo_t[oid][2] >= cfg.path_margin:
                c["out_frames"] += 1
                c["out_in"] += h.path == "in"


def summary(c, first, ms):
    r = lambda a, b: round(c[a] / c[b], 4) if c[b] else None
    entered = [f for f in first.values() if "in" in f]
    delay = lambda k: [f[k] - f["in"] for f in entered if k in f]
    return {"continuity_in_path": r("in_reported", "in_frames"), "false_in_path": r("out_in", "out_frames"),
            "missed_in_path": r("in_out", "in_reported"), "uncertain_in_path": r("in_uncertain", "in_reported"),
            "id_switches": int(c["id_switches"]), "stale_drift": r("stale_drift", "stale_frames"),
            "distance_logerr_mean": r("dist_logerr", "dist_n"), "ghost_frames": int(c["ghost_frames"]),
            **{k: int(c[k]) for k in ("eligible_events", "eligible_inside", "eligible_outside", "eligible_margin",
                                      "eligible_ghost", "eligible_stale")},
            "eligible_repeats": int(sum(max(f.get("eligible_n", 0) - 1, 0) for f in first.values())),
            "objects_entering_path": len(entered), "never_eligible": sum("eligible" not in f for f in entered),
            "first_report_delay_s": round(float(np.mean(delay("reported"))), 3) if delay("reported") else None,
            "first_eligible_delay_s": round(float(np.mean(delay("eligible"))), 3) if delay("eligible") else None,
            "component_ms": {"mean": round(float(np.mean(ms)), 3), "p95": round(float(np.percentile(ms, 95)), 3)}}


# Schedules evaluated with the component's defaults, plus confirmation variants: 2 matches instead of 3 for the
# slower 3B (or both), since at 3 Hz three matches take 0.67 s
VARIANTS = {**{name: (name, {}) for name in SCHEDULES},
            "rate_10_3_late_hits2_3b": ("rate_10_3_late", {"min_hits": {"3b": 2}}),
            "rate_10_3_late_hits2": ("rate_10_3_late", {"min_hits": {"3a": 2, "3b": 2}})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-pre-merge", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg, texture, out = geo.SpatialConfig(), ground_texture(), {}
    for sname, (base, params) in VARIANTS.items():
        schedule = SCHEDULES[base]
        c, ms, firsts = defaultdict(float), [], {}
        for scene_name, make in SCENES.items():
            for seed in range(args.seeds):
                scene = make()
                dets, boxes = detections(scene, seed)
                comp = Model3Perception(sy.W, sy.H, cfg, params, ground=False, footprint="box",
                                        pre_merge=not args.no_pre_merge)
                hz = [sy.truth_horizon(scene, i / scene.fps)._replace(source="imu", conf=1.0) for i in range(len(dets))]
                outs = list(replay(comp, None, dets, lambda i: i / scene.fps, schedule, seed,
                                   horizon_of=lambda i: hz[i], walking_of=lambda i: (geo.yaw(hz[i], sy.W, sy.H, cfg), 0.0),
                                   image_of=lambda i: render(scene, i / scene.fps, texture)))
                first = defaultdict(dict)
                score(scene, cfg, outs, boxes, c, first)
                firsts.update({(scene_name, seed, k): v for k, v in first.items()})
                ms += [o.timings_ms["component"] for _, o in outs]
        out[sname] = summary(c, firsts, ms)
        print(sname, json.dumps(out[sname]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
