#!/usr/bin/env python3
"""Diagnostic overlays chosen by fixed rules from cached detections, and surface-damage path relevance (Model 3B).

WalkScapes val, Model 3A, vanishing-point horizon, conf >= 0.35. Each case takes the first image (sorted by
name) with the highest value of its rule, so the selection is reproducible:
  in_vs_out      most objects both inside and outside the corridor (min of the two counts)
  near_vs_far    largest distance ratio between two path-relevant objects with visible contact
  uncertain      most objects whose contact is truncated, occluded or above the horizon
  blob_only      a labelled corridor obstacle that the non-ground blobs find and the detector misses
  ground_failure lowest ground-region IoU (a limitation)
IndianFootpath val, Model 3B: labelled damage regions (mask components, as in prepare_hazards_3b.py) are split
by whether they reach the corridor margin; region recall (30 % of the region covered by 3B boxes) is reported
for both groups, with the 3B detections' relevance.

  python models/hazards/experiments/spatial_examples.py --dets-3a <json> --static-3a <per_image.json> --dets-3b <json> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.common import data_root  # noqa: E402
from models.hazards.experiments.spatial_detections import load_frame  # noqa: E402
from models.hazards.experiments.spatial_eval import covered, polygon_mask, to_detections  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import observation as obsv  # noqa: E402
from models.hazards.spatial.ground_region import corridor_blobs, ground_mask  # noqa: E402
from models.hazards.spatial.horizon import estimate_horizon  # noqa: E402
from models.hazards.spatial.overlay import draw  # noqa: E402
from models.hazards.spatial.temporal import CONTACT_FACTOR, hazard_score, rank  # noqa: E402

INDIAN_FOOTPATH = data_root() / "datasets" / "IndianFootpath" / "Final Indian Footpath Damage Segmentation Dataset1"


def analyse(path, entry, cfg, min_conf=0.35):
    frame = load_frame(path)
    H, W = frame.shape[:2]
    hz = estimate_horizon(frame, geo.prior_horizon(W, H, cfg), geo.focal_px(W, H, cfg))
    dets = [d for d in to_detections(entry) if d.conf >= min_conf]
    items = []
    for d in dets:
        obs = obsv.observe(d, hz, W, H, cfg, dets)
        # One frame only: certainty without track maturity, smoothed relevance = relevance, no time to contact
        cert = d.conf * CONTACT_FACTOR[obs.contact] * (0.6 + 0.4 * hz.conf)
        items.append({"obs": obs, "box": d.xyxy, "certainty": cert,
                      "score": hazard_score(obs, {"rel": obs.relevance, "ttc": math.inf}, cert, cfg)})
    items = rank(items)
    for i, it in enumerate(items):
        it["rank"] = f"#{i + 1}" if it["score"] > 0 else ""
    return frame, hz, items


def render(path, entry, cfg, title, ground=True):
    frame, hz, items = analyse(path, entry, cfg)
    mask, blobs = None, []
    if ground:
        mask, scale, _ = ground_mask(frame, hz)
        blobs = corridor_blobs(mask, scale, geo.corridor_polygon(hz, *frame.shape[1::-1], cfg))
    return draw(frame, hz, cfg, items, mask, blobs, title)


def pick(scores):
    """Name with the highest score (first by name on ties), or None when no image qualifies."""
    best = sorted((-s, n) for n, s in scores.items() if s > 0)
    return best[0][1] if best else None


def walkscapes_cases(cache, per_image, cfg):
    scores = {k: {} for k in ("in_vs_out", "near_vs_far", "uncertain")}
    for path, entry in sorted(cache["images"].items()):
        _, _, items = analyse(path, entry, cfg)
        obs = [it["obs"] for it in items]
        name = Path(path).name
        vis = [o for o in obs if o.contact == "visible"]
        scores["in_vs_out"][name] = min(sum(o.relevance == 1 for o in vis), sum(o.relevance == 0 for o in vis))
        rel = [o.distance for o in vis if o.relevance > 0]
        scores["near_vs_far"][name] = max(rel) / min(rel) if len(rel) >= 2 else 0
        scores["uncertain"][name] = sum(o.contact != "visible" for o in obs)
    chosen = {case: pick(s) for case, s in scores.items()}
    chosen["blob_only"] = next((r["image"] for r in per_image if any(not d and b for d, b in r["coverage"])), None)
    grounds = [(r["ground"]["iou"], r["image"]) for r in per_image if "ground" in r]
    chosen["ground_failure"] = min(grounds)[1]
    return chosen


def damage_regions(jpg_path, shape):
    """Labelled damage components at the frame size (threshold 128, >= 0.05 % of the image)."""
    mask = cv2.imread(str(jpg_path.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) >= 128
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return [labels == i for i in range(1, count) if (labels == i).sum() >= 0.0005 * mask.size]


def original_footpath_image(prepared):
    # prepared name: indian_footpath__<folder with _ for spaces>__<split>__<stem>.jpg
    _, _, split, stem = Path(prepared).name.split("__")
    return INDIAN_FOOTPATH / split / stem


def surface_damage(cache, cfg):
    stats = {"in_margin": [0, 0], "outside": [0, 0]}
    det_rel, examples, vp_found = [], {}, 0
    for path, entry in sorted(cache["images"].items()):
        frame, hz, items = analyse(path, entry, cfg)
        H, W = frame.shape[:2]
        vp_found += hz.source == "vp"
        margin = polygon_mask(geo.corridor_polygon(hz, W, H, cfg, cfg.corridor_half_width + cfg.path_margin), (H, W))
        boxes = [it["box"] for it in items]
        for region in damage_regions(original_footpath_image(path), (H, W)):
            group = "in_margin" if (region & margin).any() else "outside"
            stats[group][0] += 1
            stats[group][1] += covered(region, boxes)
        rels = [it["obs"].relevance for it in items]
        det_rel += rels
        if rels and max(rels) == 1 and min(rels) == 0 and "mixed" not in examples:
            examples["mixed"] = path
        if rels and max(rels) == 0 and "outside_only" not in examples:
            examples["outside_only"] = path
    rel = np.array(det_rel)
    summary = {"images": len(cache["images"]), "vp_found_share": vp_found / len(cache["images"]),
               "detections": len(rel), "detections_in_path": float((rel == 1).mean()),
               "detections_in_margin": float(((rel > 0) & (rel < 1)).mean()), "detections_outside": float((rel == 0).mean())}
    for group, (n, found) in stats.items():
        summary[f"regions_{group}"] = {"labelled": n, "region_recall": found / max(n, 1)}
    return summary, examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets-3a", type=Path, required=True)
    ap.add_argument("--static-3a", type=Path, required=True, help="per_image.json from spatial_eval.py")
    ap.add_argument("--dets-3b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = geo.SpatialConfig()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = json.loads(args.dets_3a.read_text())
    by_name = {Path(p).name: (p, e) for p, e in cache["images"].items()}
    chosen = walkscapes_cases(cache, json.loads(args.static_3a.read_text()), cfg)
    for case, name in chosen.items():
        if name:
            img = render(*by_name[name], cfg, f"{case}: {name} (3A, vp horizon)")
            cv2.imwrite(str(args.out / f"{case}.jpg"), cv2.resize(img, None, fx=0.75, fy=0.75), [cv2.IMWRITE_JPEG_QUALITY, 80])
    cache_3b = json.loads(args.dets_3b.read_text())
    summary, examples = surface_damage(cache_3b, cfg)
    for case, path in examples.items():
        img = render(path, cache_3b["images"][path], cfg, f"surface damage {case}: {Path(path).name[-12:]} (3B)", ground=False)
        cv2.imwrite(str(args.out / f"damage_{case}.jpg"), cv2.resize(img, None, fx=0.75, fy=0.75), [cv2.IMWRITE_JPEG_QUALITY, 80])
    result = {"walkscapes_examples": chosen, "surface_damage": summary,
              "surface_damage_examples": {k: Path(v).name for k, v in examples.items()}}
    (args.out / "examples.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
