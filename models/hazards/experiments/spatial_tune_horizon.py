#!/usr/bin/env python3
"""Choose the line-segment parameters of the vanishing-point horizon on WalkScapes *train* (val stays untouched).

No detector is needed. For a horizon line, the violation rate is the share of labelled walkable pixels above it
plus sky pixels below it, over all walkable and sky pixels: on flat ground the true horizon has none. A grid
of Canny / Hough settings is scored by how often a vanishing point is accepted, and by the violation rate
(lower is better) relative to the prior horizon at the image centre.

  python models/hazards/experiments/spatial_tune_horizon.py --images <walkscapes>/dataset/imgs/train --limit 200
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.spatial_detections import list_images, load_frame  # noqa: E402
from models.hazards.experiments.spatial_eval import SKY, WALKABLE, load_mask  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial.horizon import PARAMS, estimate_horizon  # noqa: E402

GRID = {"canny": [(30, 90), (40, 120), (60, 160)], "min_length": [0.03, 0.05, 0.08],
        "hough_threshold": [15, 25], "work_width": [320, 480]}


def violation(hz, gt, cfg):
    H, W = gt.shape
    ys, xs = np.mgrid[0:H:4, 0:W:4]
    _, v = geo.image_to_horizon(xs, ys, hz, W, H)
    g = gt[::4, ::4]
    walk, sky = np.isin(g, WALKABLE), g == SKY
    return ((walk & (v < 0)).sum() + (sky & (v > 0)).sum()) / max(walk.sum() + sky.sum(), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cv2.setNumThreads(4)
    cfg = geo.SpatialConfig()
    frames = []
    for path in list_images(args.images, args.limit):
        frame = load_frame(path)
        frames.append((frame, load_mask(path, frame.shape)))
    H0, W0 = frames[0][0].shape[:2]
    prior_viol = np.mean([violation(geo.prior_horizon(f.shape[1], f.shape[0], cfg), gt, cfg) for f, gt in frames])
    results = []
    for canny, min_length, threshold, width in itertools.product(*GRID.values()):
        p = {**PARAMS, "canny_low": canny[0], "canny_high": canny[1], "min_length": min_length,
             "hough_threshold": threshold, "work_width": width}
        found, viol = [], []
        for frame, gt in frames:
            H, W = frame.shape[:2]
            hz = estimate_horizon(frame, geo.prior_horizon(W, H, cfg), geo.focal_px(W, H, cfg), p)
            found.append(hz.source == "vp")
            viol.append(violation(hz, gt, cfg))
        results.append({"canny": canny, "min_length": min_length, "hough_threshold": threshold,
                        "work_width": width, "found": float(np.mean(found)), "violation": float(np.mean(viol)),
                        "violation_when_found": float(np.mean([v for v, f in zip(viol, found) if f] or [np.nan]))})
        print(results[-1])
    summary = {"images": len(frames), "prior_violation": float(prior_viol), "grid": results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
    print("prior violation", prior_viol)


if __name__ == "__main__":
    main()
