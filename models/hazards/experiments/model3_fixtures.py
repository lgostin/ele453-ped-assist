#!/usr/bin/env python3
"""Writes the Python-to-Swift behaviour fixtures (tests/fixtures/model3/*.json) from synthetic scenes.

Each case renders a synthetic scene (spatial_scenes.py) only to measure the image motion (phase correlation); the
fixture keeps that motion as image_shift, the simulated detections, gravity and pose, and no image. Expected outputs
come from replaying the fixture's own (rounded) inputs through a fresh component, so the file is self-consistent.

  python models/hazards/experiments/model3_fixtures.py --out tests/fixtures/model3
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.model3_replay import SCHEDULES, Scheduler  # noqa: E402
from models.hazards.experiments.spatial_render import ground_texture, render  # noqa: E402
from models.hazards.experiments.spatial_scenes import ROBUST_SCENES, SCENES  # noqa: E402
from models.hazards.perception import fixtures as fx  # noqa: E402
from models.hazards.perception.model3 import PARAMS, Model3Perception  # noqa: E402
from models.hazards.perception.interface import FrameInput  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import synthetic as sy  # noqa: E402
from models.hazards.spatial.temporal import TEMPORAL  # noqa: E402
from models.hazards.spatial.tracking import TRACKING  # noqa: E402
from models.hazards.spatial.walking import WALKING  # noqa: E402

STEP, SECONDS = 2, 3.0      # 15 fps from the 30 fps scenes, 3 s per case
COMPONENT = dict(ground=False, footprint="box", motion_comp=True, max_age_s=1.0, pre_merge=True)


def hide(oids, start, stop=10 ** 9):
    """Edit: the objects oids are not detected on frames start <= i < stop (occlusion, or leaving for good)."""
    return lambda i, dets: [d for d in dets if not (start <= i < stop and int(d.model.split(":")[1]) in oids)]


def inner(d, conf_scale=1.0):
    x1, y1, x2, y2 = d.xyxy
    w, h = x2 - x1, y2 - y1
    return replace(d, conf=d.conf * conf_scale, xyxy=(x1 + 0.3 * w, y1 + 0.3 * h, x2 - 0.3 * w, y2 - 0.3 * h))


def duplicate_and_flip(i, dets):
    """Edit: NMS-0.7-like second boxes (suppressed before tracking), a bollard reported as a cone on every third
    frame, and on object 2 a small inner box alone (frames 10-19: it starts its own track), then both boxes (the
    inner track is no longer matched and is reported as a duplicate of the outer one)."""
    out = []
    for d in dets:
        oid = int(d.model.split(":")[1])
        if d.cls == "bollard" and i % 3 == 1:
            d = replace(d, cls="cone_barrel")
        if oid == 2 and 10 <= i < 20:
            out.append(inner(d))
            continue
        out.append(d)
        if oid == 2 and i >= 20:
            out.append(inner(d, 0.8))
        if oid == 0:
            x1, y1, x2, y2 = d.xyxy
            w, h = x2 - x1, y2 - y1
            out.append(replace(d, conf=d.conf * 0.8, xyxy=(x1 + 0.08 * w, y1 + 0.1 * h, x2 + 0.05 * w, y2)))
    return out


def no_tracking(i, t):
    """Pose: valid, then visual-inertial tracking limited (frames 15-29), then no pose and no gravity at all."""
    return "valid" if i < 15 * STEP else "limited" if i < 30 * STEP else "none"


# name: (scene, schedule, detection edit, tracking availability, description[, start time s])
CASES = {
    "stationary_obstacles": ("approach", "all_frames", None, None, "static obstacles while walking straight"),
    "moving_obstacles": ("crossing", "all_frames", hide({0, 2}, 20, 28), None,
                         "people, a cyclist and a dog crossing or approaching; two people missed for 0.27 s (prediction)"),
    "camera_rotation": ("scan", "all_frames", None, None, "phone scanning +-20 deg while walking straight"),
    "walking_direction_change": ("turn", "all_frames", None, None, "a 90 deg left turn starting at 3 s", 2.0),
    "skipped_runs": ("approach", "rate_10_3", None, None, "3A at 10 Hz, 3B at 3 Hz on 15 fps frames: skipped runs"),
    "delayed_results": ("crossing", "rate_10_3_late_fail10", None, None, "late results (70 / 120 ms), 10 % failed runs"),
    "temporary_occlusion": ("approach", "all_frames", hide({0, 7}, 16, 31), None, "two objects unseen for 0.53 s"),
    "track_expiry": ("approach", "all_frames", hide({0, 1, 7}, 12), None, "three objects never seen again"),
    "duplicate_detections": ("approach", "all_frames", duplicate_and_flip, None, "second boxes, class flips"),
    "surface_damage": ("approach", "3b_every3", None, None, "surface damage from 3B on every third frame"),
    "tracking_unavailable": ("approach", "all_frames", None, no_tracking, "VIO lost, then no motion data"),
}


def scene_for(name):
    return {**SCENES, **ROBUST_SCENES}[name]()


def build(case, seed=0):
    scene_name, schedule, edit, tracking, description, *start = CASES[case]
    start = start[0] if start else 0.0
    scene, texture = scene_for(scene_name), ground_texture()
    sim, sensors = sy.DetectorSim(0.0, 0.0, 0.01, 0.0, seed), sy.SensorSim(seed=seed)
    sched = Scheduler(SCHEDULES[schedule], seed)
    probe = Model3Perception(sy.W, sy.H, vanishing_points=False, **COMPONENT)     # measures the image motion only
    classes = {i: o.cls for i, o in enumerate(scene.objects)}
    frames = []
    for k, i in enumerate(range(int(start * scene.fps), int((start + SECONDS) * scene.fps), STEP)):
        t = i / scene.fps
        boxes = {oid: b for oid, o in enumerate(scene.objects) if (b := sy.truth_box(o, scene, t)) is not None}
        dets, ids = sim.detect(boxes, classes)
        dets = [replace(d, model=f"sim:{oid}") for d, oid in zip(dets, ids)]
        dets = edit(i, dets) if edit else dets
        by = {"3a": [d for d in dets if d.cls != "surface_damage"], "3b": [d for d in dets if d.cls == "surface_damage"]}
        results = sched.results(k, t, k, by)
        gravity, yaw, pos = sensors.read(scene, t)
        mode = tracking(i, t) if tracking else "valid"
        image = render(scene, t, texture)
        shift = probe.process(FrameInput(k, t, {}, image=image)).shift
        frames.append({"frame_id": k, "t": round(t, 6), "width": sy.W, "height": sy.H,
                       "intrinsics": [sy.FOCAL, sy.FOCAL, sy.W / 2, sy.H / 2],
                       "gravity": fx.num(list(gravity)) if mode != "none" else None,
                       "pose": None if mode == "none" else {"yaw": fx.num(yaw), "position": fx.num(list(pos)),
                                                            "valid": mode == "valid"},
                       "image_shift": fx.num(list(shift), 3),
                       "results": {s: {"status": r.status, "t_capture": fx.num(r.t_capture), "frame_id": r.frame_id,
                                       "error": r.error,
                                       "detections": [{"cls": d.cls, "conf": fx.num(d.conf, 4), "xyxy": fx.num(list(d.xyxy), 2),
                                                       "tag": d.model} for d in r.detections]}
                                   for s, r in results.items()}})
    comp = Model3Perception(sy.W, sy.H, **COMPONENT)
    for f in frames:
        f["expected"] = fx.expected_json(comp.process(fx.frame_from_json(f)))
    config = {"width": sy.W, "height": sy.H, "spatial": asdict(geo.SpatialConfig()), "component": PARAMS,
              "construction": COMPONENT, "tracking": TRACKING, "temporal": TEMPORAL, "walking": WALKING,
              "classes": "models/hazards/spatial/classes.py PROFILES"}
    return {"name": case, "description": description, "scene": scene_name, "schedule": schedule,
            "version": 1, "config": config, "tolerance": {"abs": 1e-4, "box_abs": 1e-2, "horizon_y_abs": 1e-2},
            "frames": frames}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        data = build(case)
        text = "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in data.items() if k != "frames")
        text += ',\n"frames": [\n' + ",\n".join(json.dumps(f) for f in data["frames"]) + "\n]}\n"
        (args.out / f"{case}.json").write_text(text, encoding="utf-8")
        print(case, len(data["frames"]), round(len(text) / 1024), "KB")


if __name__ == "__main__":
    main()
