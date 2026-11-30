#!/usr/bin/env python3
"""Sensitivity of distance and path relevance to errors in camera orientation and focal length (synthetic, exact).

A grid of poles (0.3 m wide) and surface-damage patches (0.6 x 0.4 m) stands at lateral offsets -2.5..2.5 m and
distances 2..14 m in front of a camera 1.4 m high, pitched down 15 deg (640 x 360, f = 480 px). Their true boxes are
observed with a horizon that is wrong by a known amount:
  pitch     horizon from a pose pitched by +-delta (the horizon row moves by about f tan(delta))
  roll      horizon rolled by +-delta
  yaw       camera turned by +-delta from the walking direction, heading unknown (the corridor follows the camera)
  focal     focal length assumed wrong by a factor (scales every distance and the corridor's lateral width)
The horizon is labelled "imu" (1-sigma pitch 0.5 deg), so the reported ranges can be checked: coverage = share of
objects whose distance and relevance under the true horizon (same box) lie inside the ranges reported under the
wrong one. The ranges cover horizon errors up to one sigma, so coverage should be high up to 0.5 deg of pitch.
False / missed in-path decisions compare with the true geometry (gap >= margin / gap = 0).

  python models/hazards/experiments/spatial_sensitivity.py --out results/hazards/spatial_v1/sensitivity.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import synthetic as sy  # noqa: E402
from models.hazards.spatial.observation import observe  # noqa: E402
from ped_assist.contracts.types import Detection  # noqa: E402

POSE = (15.0, 0.0, 0.0)
SWEEPS = {"none": [0.0], "pitch": [0.25, 0.5, 1, 2, 4, 8], "roll": [1, 2, 4, 8], "yaw": [2, 5, 10, 20],
          "focal": [0.8, 0.9, 1.1, 1.2]}


def grid():
    objs = []
    for x in np.arange(-2.5, 2.51, 0.25):
        for z in np.arange(2.0, 14.1, 1.0):
            objs += [sy.Obj("pole", float(x), float(z), 0.3, 0.3, 2.0),
                     sy.Obj("surface_damage", float(x), float(z), 0.6, 0.4, 0.0)]
    return objs


def evaluate(kind, delta, objs, cfg):
    truth_scene = sy.Scene("grid", objs, 0.0, lambda t: POSE)
    rows = []
    for sign in ((1, -1) if kind in ("pitch", "roll", "yaw") else (1,)):
        pose = list(POSE)
        if kind in ("pitch", "roll", "yaw"):
            pose[("pitch", "roll", "yaw").index(kind)] += sign * delta
        # The pipeline's view: for pitch and roll a wrong horizon on the true image; for yaw the true image of a
        # turned camera with the heading unknown
        seen = sy.Scene("grid", objs, 0.0, lambda t, p=tuple(pose): p)
        image_scene = seen if kind == "yaw" else truth_scene
        hz = sy.truth_horizon(seen, 0)._replace(source="imu", heading=0.0)
        c = replace(cfg, focal_ratio=cfg.focal_ratio * delta) if kind == "focal" else cfg
        for obj in objs:
            box = sy.truth_box(obj, image_scene, 0)
            dist, _, gap, rel = sy.truth_geometry(obj, truth_scene, 0, cfg)
            if box is None or dist > cfg.lookahead:
                continue
            det = Detection(obj.cls, 0.9, box)
            o = observe(det, hz, sy.W, sy.H, c)
            ref = observe(det, sy.truth_horizon(image_scene, 0)._replace(source="truth"), sy.W, sy.H, cfg)
            rows.append((ref, dist, gap, o))
    return summarise(rows, cfg)


def summarise(rows, cfg):
    err = np.array([abs(math.log(o.distance / d)) if math.isfinite(o.distance) else np.inf for _, d, _, o in rows])
    outside = [o for _, _, g, o in rows if g >= cfg.path_margin]
    inside = [o for _, _, g, o in rows if g == 0]
    covered_d = [o.distance_range[0] - 1e-6 <= ref.distance <= o.distance_range[1] + 1e-6 for ref, _, _, o in rows]
    covered_r = [o.relevance_range[0] - 1e-6 <= ref.relevance <= o.relevance_range[1] + 1e-6 for ref, _, _, o in rows]
    return {"objects": len(rows), "distance_abs_log_err_median": round(float(np.median(err)), 4),
            "distance_err_over_20pct": round(float((err > math.log(1.2)).mean()), 4),
            "false_in_path": round(float(np.mean([o.relevance >= 0.6 for o in outside])), 4),
            "missed_in_path": round(float(np.mean([o.relevance < 0.6 for o in inside])), 4),
            "distance_range_coverage": round(float(np.mean(covered_d)), 4),
            "relevance_range_coverage": round(float(np.mean(covered_r)), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg, objs, results = geo.SpatialConfig(), grid(), {}
    for kind, deltas in SWEEPS.items():
        for delta in deltas:
            results[f"{kind}_{delta:g}"] = evaluate(kind, delta, objs, cfg)
            print(kind, delta, json.dumps(results[f"{kind}_{delta:g}"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
