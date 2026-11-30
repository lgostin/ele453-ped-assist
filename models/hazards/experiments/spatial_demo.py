#!/usr/bin/env python3
"""Diagnostic video of a synthetic scene: the full spatial pipeline on rendered frames with simulated detections.

The detector simulation misses 15 % of object-frames in bursts, so stale observations (dashed boxes) appear. The
horizon comes from an "IMU" (true pitch and roll + 0.5 deg noise) that also knows the walking direction; truth
footprints are drawn as thin white lines on the ground for comparison. Developer view, not the user interface.

  python models/hazards/experiments/spatial_demo.py --scene crossing --out artifacts/hazards/spatial_v1/demo
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.spatial_render import ground_texture, render  # noqa: E402
from models.hazards.experiments.spatial_scenes import SCENES  # noqa: E402
from models.hazards.experiments.spatial_temporal import horizon_for  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import synthetic as sy  # noqa: E402
from models.hazards.spatial.frame import new_state, step  # noqa: E402
from models.hazards.spatial.overlay import draw_result  # noqa: E402


def truth_footprints(img, scene, t, hz, cfg):
    """Near edge of each object's true footprint, drawn from the true geometry (white)."""
    for obj in scene.objects:
        dist, (lo, hi), _, _ = sy.truth_geometry(obj, scene, t, cfg)
        if dist > 0.2:
            xs, ys = geo.ground_to_image([lo, hi], [dist, dist], hz, sy.W, sy.H, cfg)
            if np.all(np.isfinite(xs)):
                cv2.line(img, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="crossing", choices=list(SCENES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stills", default="60,120,180")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg, texture, scene = geo.SpatialConfig(), ground_texture(), SCENES[args.scene]()
    sim, rng = sy.DetectorSim(seed=args.seed), np.random.default_rng(args.seed + 1000)
    state = new_state(sy.W, sy.H, cfg, "external", ground=False)
    classes = {i: o.cls for i, o in enumerate(scene.objects)}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"demo_synthetic_{args.scene}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), scene.fps, (sy.W, sy.H))
    stills = {int(s) for s in args.stills.split(",")}
    for i in range(int(scene.duration * scene.fps)):
        t = i / scene.fps
        boxes = {oid: b for oid, o in enumerate(scene.objects) if (b := sy.truth_box(o, scene, t)) is not None}
        dets, ids = sim.detect(boxes, classes)
        dets = [replace(d, model=f"sim:{oid}") for d, oid in zip(dets, ids)]
        state["horizon"] = horizon_for(scene, t, "imu_heading", rng, None)
        image = render(scene, t, texture)
        result, ms = step(state, image, {"env": dets}, t)
        img = draw_result(image, result, cfg, f"synthetic {args.scene}, t={t:.2f}s, simulated detector", ms)
        truth_footprints(img, scene, t, result["horizon"], cfg)
        writer.write(img)
        if i in stills:
            cv2.imwrite(str(args.out / f"demo_synthetic_{args.scene}_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    writer.release()
    print(path)


if __name__ == "__main__":
    main()
