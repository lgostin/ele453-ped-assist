#!/usr/bin/env python3
"""Long objects (railings, barriers, parked cars): footprint representations compared (CPU only).

Representations of an upright object's ground footprint:
  box      lateral interval of the box's bottom corners (phase 2; conservative)
  profile  ground-contact profile: per column of the box, the lowest pixel that the ground region does not take for
           walkable ground (observation.contact_profile)
  class_width  the outer bottom corner plus a class width prior in metres, for boxes wholly on one side of the walking
           line (needs an assumed camera height of 1.4 m); not in the pipeline, evaluated to show its failure mode
Evaluations:
  temporal   synthetic LONG_SCENES (railing and parked cars beside the path; a barrier and a car across it), full
             pipeline with the ground region, box vs profile (exact truth)
  static_synthetic  every 5th frame of the same scenes, true boxes, all three representations (exact truth)
  walkscapes  WalkScapes val photos (real images, static) with cached Model 3A detections and the vanishing-point
             horizon; truth relevance from the labels: per box column, the lowest pixel labelled non-walkable
             (wall, obstacle, person, vehicle, vegetation, animal, train, water)
In-path errors: false = relevance >= 0.6 although truly outside the margin; missed = relevance < 0.6 although truly in
the corridor.

  python models/hazards/experiments/spatial_long_objects.py --dets artifacts/hazards/spatial/det_3a_walkscapes_val.json --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import spatial_temporal as st  # noqa: E402
from models.hazards.experiments.spatial_detections import load_frame  # noqa: E402
from models.hazards.experiments.spatial_eval import NON_WALKABLE, load_mask, to_detections  # noqa: E402
from models.hazards.experiments.spatial_render import ground_texture, render  # noqa: E402
from models.hazards.experiments.spatial_scenes import LONG_SCENES  # noqa: E402
from models.hazards.spatial import geometry as geo, observation as obsv, synthetic as sy  # noqa: E402
from models.hazards.spatial.classes import profile  # noqa: E402
from models.hazards.spatial.ground_region import ground_mask  # noqa: E402
from models.hazards.spatial.horizon import estimate_horizon  # noqa: E402
from ped_assist.contracts.types import Detection  # noqa: E402

WIDTH_M = {"person": 0.5, "two_wheeler": 0.7, "vehicle": 1.8, "dog": 0.4, "pole": 0.3, "bollard": 0.3,
           "cone_barrel": 0.5, "barrier": 0.2, "trash_bin": 0.6, "fire_hydrant": 0.4, "tree": 0.5}
ASSUMED_HC = 1.4


def relevance_of(lateral, cfg):
    lo, hi = lateral
    gap = max(0.0, lo - cfg.corridor_half_width, -cfg.corridor_half_width - hi)
    return 1.0 - min(gap / cfg.path_margin, 1.0)


def representations(det, hz, W, H, cfg, ground):
    """Relevance of one upright box under each footprint representation."""
    out = {"box": obsv.observe(det, hz, W, H, cfg).relevance,
           "profile": obsv.observe(det, hz, W, H, cfg, ground=ground).relevance}
    _, lateral, rel, _ = obsv.place(det, hz, W, H, cfg)
    if det.cls in WIDTH_M and np.isfinite(lateral[0]) and lateral[0] * lateral[1] > 0:
        width = WIDTH_M[det.cls] / ASSUMED_HC
        outer = lateral[1] if lateral[0] > 0 else lateral[0]
        rel = relevance_of((outer - width, outer) if outer > 0 else (outer, outer + width), cfg)
    out["class_width"] = rel
    return out


def score(rows, truth_key="truth_rel"):
    """False and missed in-path shares per representation, overall and for vehicles / barriers."""
    out = {}
    for name in ("box", "profile", "class_width"):
        for subset, keep in (("all", lambda r: True), ("vehicle_barrier", lambda r: r["cls"] in ("vehicle", "barrier"))):
            sel = [r for r in rows if keep(r)]
            outside = [r for r in sel if r[truth_key] == 0]
            inside = [r for r in sel if r[truth_key] == 1]
            out[f"{name}/{subset}"] = {
                "objects": len(sel),
                "false_in_path": round(float(np.mean([r[name] >= 0.6 for r in outside])), 4) if outside else None,
                "missed_in_path": round(float(np.mean([r[name] < 0.6 for r in inside])), 4) if inside else None,
                "mean_abs_relevance_err": round(float(np.mean([abs(r[name] - r[truth_key]) for r in sel])), 4)}
    return out


def static_synthetic(cfg, texture):
    rows = []
    for name, make in LONG_SCENES.items():
        scene = make()
        for i in range(0, int(scene.duration * scene.fps), 5):
            t = i / scene.fps
            image = render(scene, t, texture)
            hz = sy.truth_horizon(scene, t)._replace(source="truth")
            mask, scale, _ = ground_mask(image, hz)
            for obj in scene.objects:
                box = sy.truth_box(obj, scene, t)
                if box is None or profile(obj.cls).kind != "upright":
                    continue
                dist, _, gap, rel = sy.truth_geometry(obj, scene, t, cfg)
                if not 0 < dist <= cfg.lookahead:
                    continue
                truth = 1.0 if gap == 0 else (0.0 if gap >= cfg.path_margin else rel)
                rows.append(dict(cls=obj.cls, scene=name, truth_rel=truth,
                                 **representations(Detection(obj.cls, 0.9, box), hz, sy.W, sy.H, cfg, (mask, scale))))
    return score(rows)


def label_relevance(det, labels, hz, W, H, cfg):
    """Relevance from the labels: per column, the lowest non-walkable labelled pixel inside the box."""
    x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
    solid = np.isin(labels[max(y1, 0):min(y2, H), max(x1, 0):min(x2, W)], NON_WALKABLE)
    cols = np.nonzero(solid.any(0))[0]
    if len(cols) < 2:
        return None
    lowest = solid.shape[0] - 1 - np.argmax(solid[::-1, cols], 0)
    lat, _ = geo.ground_position(max(x1, 0) + cols + 0.5, max(y1, 0) + lowest + 1.0, hz, W, H, cfg)
    if np.all(np.isnan(lat)):
        return None
    return relevance_of((float(np.nanmin(lat)), float(np.nanmax(lat))), cfg)


def walkscapes(dets_path, cfg, min_conf=0.35):
    cache = json.loads(Path(dets_path).read_text())
    rows = []
    for path, entry in sorted(cache["images"].items()):
        frame = load_frame(path)
        H, W = frame.shape[:2]
        hz = estimate_horizon(frame, geo.prior_horizon(W, H, cfg), geo.focal_px(W, H, cfg))
        labels = load_mask(path, frame.shape)
        mask, scale, _ = ground_mask(frame, hz)
        for det in to_detections(entry):
            if det.conf < min_conf or profile(det.cls).kind != "upright":
                continue
            truth = label_relevance(det, labels, hz, W, H, cfg)
            if truth is None or not math.isfinite(obsv.place(det, hz, W, H, cfg)[0]):
                continue
            rows.append(dict(cls=det.cls, truth_rel=truth, **representations(det, hz, W, H, cfg, (mask, scale))))
    return score(rows), len(cache["images"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", required=True, help="cached Model 3A detections on WalkScapes val (v0)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg, texture, out = geo.SpatialConfig(), ground_texture(), {"temporal": {}}
    keys = ["false_in_path", "missed_in_path", "path_in_false", "path_out_missed", "path_uncertain_share",
            "excess_flips_min", "continuity_missed"]
    for footprint in ("box", "profile"):
        opt = dict(st.BASE, ground=True, footprint=footprint)
        for name, make in LONG_SCENES.items():
            c, err, lat = defaultdict(float), defaultdict(list), []
            for seed in range(args.seeds):
                ci, ei, li = st.run(make(), seed, opt, cfg, texture)
                for k, v in ci.items():
                    c[k] += v
                for k, v in ei.items():
                    err[k] += v
                lat += li
            m = st.summarise(c, err, lat)
            out["temporal"][f"{footprint}/{name}"] = {k: m[k] for k in keys} | {"latency_ms": m["latency_ms"]}
            print(footprint, name, json.dumps(out["temporal"][f"{footprint}/{name}"]))
    out["static_synthetic"] = static_synthetic(cfg, texture)
    print(json.dumps(out["static_synthetic"]))
    out["walkscapes"], out["walkscapes_images"] = walkscapes(args.dets, cfg)
    print(json.dumps(out["walkscapes"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
