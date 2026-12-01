"""A Model 3 behaviour fixture with the LiDAR source: walking towards a step down (synthetic, for the Swift port).

The camera (1.3 m high, pitched down 35 deg, canonical 1440 x 1920 frames at 15 fps) walks straight at 1.2 m/s
towards a 0.15 m step down that starts 5 m ahead. The LiDAR geometry runs at 5 Hz (every third frame) on a
ray-cast depth map (depth_synthetic.py), and its result arrives one frame later (t_capture < t). Two of its runs
have no depth map (skipped, no evidence). From 2 s on, a simulated 3A reports `stairs` over the same edge on every
frame (box slightly larger, confidence 0.6): stairs and elevation_drop share the class group level_change, so one
of the two tracks is reported as a duplicate of the other. Expected outputs come from replaying the rounded inputs
through a fresh component, as in model3_fixtures.py.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from models.hazards.experiments.model3_fixtures import COMPONENT
from models.hazards.perception import fixtures as fx
from models.hazards.perception import lidar
from models.hazards.perception.model3 import PARAMS, Model3Perception
from models.hazards.spatial import depth_hazards as dh
from models.hazards.spatial import depth_synthetic as ds
from models.hazards.spatial import geometry as geo
from models.hazards.spatial.temporal import TEMPORAL
from models.hazards.spatial.tracking import TRACKING
from models.hazards.spatial.walking import WALKING

FPS, SECONDS, SPEED, START_M, DROP_M = 15, 4.0, 1.2, 5.0, 0.15
W, H, SCALE = 1440, 1920, 7.5
LIDAR_EVERY, NO_DEPTH = 3, {21, 33}          # frames whose depth run had no depth map


def det_json(d):
    out = {"cls": d.cls, "conf": fx.num(d.conf, 4), "xyxy": fx.num(list(d.xyxy), 2), "tag": d.model}
    if getattr(d, "meta", None) is not None:          # the LiDAR observation's height change and ground outline
        out["meta"] = {k: fx.num(v, 4) for k, v in d.meta.items()}
    return out


def result_json(r):
    return {"status": r.status, "t_capture": fx.num(r.t_capture), "frame_id": r.frame_id, "error": r.error,
            "detections": [det_json(d) for d in r.detections]}


def stairs_box(edge_m, g, K):
    """The simulated 3A box: the true edge region from 1 m left to 1 m right, 10 % larger."""
    box = dh.to_image_box({"x_left": -1.0, "x_right": 1.0, "z_near": edge_m, "ground_y": -1.3}, g, K, W, H)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return [max(x1 - 0.05 * w, 0), max(y1 - 0.05 * h, 0), min(x2 + 0.05 * w, W - 1), min(y2 + 0.05 * h, H - 1)]


def sequence():
    Kd, g = ds.intrinsics(), ds.gravity(35.0)
    K = np.diag([SCALE, SCALE, 1.0]) @ Kd
    frames, pending = [], None
    for k in range(int(SECONDS * FPS)):
        t = k / FPS
        edge = START_M - SPEED * t
        results = {}
        if pending is not None:                  # the run started on the previous LiDAR frame arrives now
            results["lidar"], pending = result_json(pending), None
        if k % LIDAR_EVERY == 0:
            if k in NO_DEPTH:
                obs = None
            else:
                depth, conf = ds.render(ds.step_down(edge, DROP_M))
                obs = lidar.observe(np.round(depth * 1000) / 1000.0, conf, Kd, g, K, W, H)
            pending = lidar.source_result(obs, round(t, 6), k)
            if obs is None:                      # nothing to wait for: skipped at once
                results["lidar"], pending = result_json(pending), None
        box = stairs_box(edge, g, K) if t >= 2.0 else None
        if box is not None:
            results["3a"] = {"status": "ran", "t_capture": fx.num(t), "frame_id": k, "error": "",
                             "detections": [{"cls": "stairs", "conf": 0.6, "xyxy": fx.num(box, 2),
                                             "tag": "sim:stairs"}]}
        frames.append({"frame_id": k, "t": round(t, 6), "width": W, "height": H,
                       "intrinsics": fx.num([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]), "gravity": fx.num(g.tolist()),
                       "pose": {"yaw": 0.0, "position": fx.num([0.0, SPEED * t]), "valid": True},
                       "image_shift": [0.0, 0.0], "results": results})
    comp = Model3Perception(W, H, **COMPONENT)
    for f in frames:
        f["expected"] = fx.expected_json(comp.process(fx.frame_from_json(f)))
    config = {"width": W, "height": H, "spatial": asdict(geo.SpatialConfig()), "component": PARAMS,
              "construction": COMPONENT, "tracking": TRACKING, "temporal": TEMPORAL, "walking": WALKING,
              "classes": "models/hazards/spatial/classes.py PROFILES (elevation_drop, elevation_rise, stairs: "
                         "group level_change)", "lidar": {"baseline": lidar.VERSION, "params": dh.DEPTH}}
    return {"name": "lidar_level_change", "description": __doc__.split("\n\n")[1].replace("\n", " "),
            "scene": "synthetic depth: step down", "schedule": "lidar 5 Hz (+1 frame), 3A every frame from 2 s",
            "version": 1, "config": config, "tolerance": {"abs": 1e-4, "box_abs": 1e-2, "horizon_y_abs": 1e-2},
            "frames": frames}
