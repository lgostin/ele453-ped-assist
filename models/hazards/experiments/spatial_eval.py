#!/usr/bin/env python3
"""Spatial perception on WalkScapes val (pedestrian-view photos with pixel labels), from cached CPU detections.

Measures, for the prior horizon (image centre) and the vanishing-point horizon:
  horizon     spread of h / v over people with visible feet (h box height, v offset of the feet below the
              horizon). On flat ground h / v = person height / camera height, so a better horizon gives a
              smaller spread. Robust coefficient of variation = 1.4826 MAD / median.
  corridor    share of the near corridor (d < 6 camera heights) that is labelled walkable, obstacle or sky
  contact     box bottom vs the lowest labelled pixel of the object (rows and distance ratio)
  ground      appearance region vs the labelled surface under the user's feet; obstacle pixels it calls ground
  coverage    labelled obstacles in the corridor found by the detector, by the non-ground blobs, or by either
  latency     CPU time per stage, one thread, at the 960 px frame and at 640 px

  python models/hazards/experiments/spatial_eval.py --dets artifacts/hazards/spatial/det_3a_walkscapes_val.json --out results/hazards/spatial_v0/static_3a
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.spatial_detections import load_frame  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import observation as obsv  # noqa: E402
from models.hazards.spatial.ground_region import corridor_blobs, ground_mask  # noqa: E402
from models.hazards.spatial.horizon import estimate_horizon  # noqa: E402
from ped_assist.contracts.types import Detection  # noqa: E402

# WalkScapes label ids (configs/datasets/sources.yaml)
WALKABLE = [0, 1, 4, 9, 10]                 # road, sidewalk, ground, bike path, zebra
NON_WALKABLE = [2, 3, 6, 7, 8, 11, 12, 13]  # wall, obstacle, person, vehicle, vegetation, animal, train, water
OBSTACLES = [3, 6, 7, 11]                   # compact things in the way (walls and vegetation are not counted)
SKY, VOID = 5, 255
DET_TO_LABEL = {"person": 6, "vehicle": 7, "car": 7, "bus": 7, "truck": 7,
                **{c: 3 for c in ("pole", "bollard", "cone_barrel", "trash_bin", "fire_hydrant", "fire hydrant",
                                  "bench", "parking meter", "chair", "suitcase", "potted plant")}}


def load_mask(image_path, shape):
    p = Path(image_path)
    mask = cv2.imread(str(p.parents[2] / "masks" / p.parent.name / f"{p.stem}_mask.png"), cv2.IMREAD_UNCHANGED)
    return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def to_detections(entry):
    return [Detection(c, conf, (x1, y1, x2, y2), "hazard") for c, conf, x1, y1, x2, y2 in entry["dets"]]


def polygon_mask(poly, shape):
    out = np.zeros(shape[:2], np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(out, [np.round(poly).astype(np.int32)], 1)
    return out.astype(bool)


def labelled_bottom(gt, det, label):
    """Lowest image row of the object's labelled pixels under its box, or None if it is not labelled there."""
    x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
    H = gt.shape[0]
    window = gt[max(y1, 0):min(H, int(y2 + 0.15 * (y2 - y1)) + 1), max(x1, 0):x2] == label
    if window.sum() < 0.15 * max((x2 - x1) * (y2 - y1), 1):
        return None
    rows = np.nonzero(window.sum(1) >= 3)[0]
    return max(y1, 0) + rows.max() if len(rows) else None


def covered(component, boxes, min_share=0.3):
    if not boxes:
        return False
    union = np.zeros(component.shape, bool)
    for x1, y1, x2, y2 in boxes:
        union[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = True
    return (union & component).sum() >= min_share * component.sum()


def run_stages(frame, dets, cfg):
    """One frame of the static pipeline with per-stage CPU times (ms)."""
    H, W = frame.shape[:2]
    t0 = time.perf_counter()
    hz = estimate_horizon(frame, geo.prior_horizon(W, H, cfg), geo.focal_px(W, H, cfg))
    t1 = time.perf_counter()
    corridor = geo.corridor_polygon(hz, W, H, cfg)
    obs = [obsv.observe(d, hz, W, H, cfg, dets) for d in dets]
    t2 = time.perf_counter()
    mask, scale, _ = ground_mask(frame, hz)
    blobs = corridor_blobs(mask, scale, corridor)
    t3 = time.perf_counter()
    ms = {"horizon": 1000 * (t1 - t0), "geometry": 1000 * (t2 - t1), "ground": 1000 * (t3 - t2)}
    return hz, corridor, obs, mask, scale, blobs, ms


def evaluate_image(path, entry, cfg, min_conf):
    frame = load_frame(path)
    H, W = frame.shape[:2]
    assert [H, W] == entry["shape"], path
    gt = load_mask(path, frame.shape)
    dets = [d for d in to_detections(entry) if d.conf >= min_conf]
    vp, corridor, _, mask, scale, blobs, ms = run_stages(frame, dets, cfg)
    small = cv2.resize(frame, None, fx=640 / max(H, W), fy=640 / max(H, W), interpolation=cv2.INTER_AREA)
    s = 640 / max(H, W)
    small_dets = [Detection(d.cls, d.conf, tuple(v * s for v in d.xyxy)) for d in dets]
    ms640 = run_stages(small, small_dets, cfg)[-1]
    row = {"image": Path(path).name, "ms960": ms, "ms640": ms640, "vp_conf": vp.conf, "vp_y": vp.y / H}
    labelled = gt != VOID
    for name, hz in (("prior", geo.prior_horizon(W, H, cfg)), ("vp", vp)):
        near = polygon_mask(geo.corridor_polygon(hz, W, H, replace(cfg, lookahead=cfg.mid)), gt.shape) & labelled
        n = max(near.sum(), 1)
        row[f"{name}_corridor"] = {"walkable": np.isin(gt[near], WALKABLE).sum() / n,
                                   "non_walkable": np.isin(gt[near], NON_WALKABLE).sum() / n,
                                   "sky": (gt[near] == SKY).sum() / n, "pixels": int(near.sum())}
        ratios, contacts = [], []
        for d in dets:
            label = DET_TO_LABEL.get(d.cls)
            if label is None or obsv.contact_state(d, H, cfg, dets) != "visible":
                continue
            bottom = labelled_bottom(gt, d, label)
            if bottom is None:
                continue
            _, v_det = geo.image_to_horizon(d.cx, d.xyxy[3], hz, W, H)
            _, d_det = geo.ground_position(d.cx, d.xyxy[3], hz, W, H, cfg)
            _, d_gt = geo.ground_position(d.cx, bottom, hz, W, H, cfg)
            contacts.append({"cls": d.cls, "row_err": (d.xyxy[3] - bottom) / H,
                             "dist_ratio": float(d_det / d_gt) if np.isfinite(d_det * d_gt) else None})
            # Upright people with the feet on the box bottom (within 2 % of H) for the horizon check
            if label == 6 and d.conf >= 0.5 and d.h >= 0.08 * H and abs(d.xyxy[3] - bottom) < 0.02 * H and v_det > 0:
                ratios.append(float(d.h / v_det))
        row[f"{name}_person_ratio"] = ratios
        row[f"{name}_contacts"] = contacts
    # Ground region against the labelled surface under the feet (the majority label of the seed patch)
    ground = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    seed = gt[int(0.88 * H):, int(0.35 * W):int(0.65 * W)]
    seed_labels, counts = np.unique(seed[seed != VOID], return_counts=True)
    surface = int(seed_labels[np.argmax(counts)]) if len(counts) else VOID
    if surface in WALKABLE:
        truth = gt == surface
        row["ground"] = {"surface": surface, "iou": (ground & truth).sum() / max((ground | truth).sum(), 1),
                         "obstacle_called_ground": np.isin(gt[ground], NON_WALKABLE).mean() if ground.any() else 0.0}
    # Labelled obstacles inside the corridor: found by the detector, by the non-ground blobs, or by either
    inside = polygon_mask(corridor, gt.shape)
    count, comps = cv2.connectedComponents((np.isin(gt, OBSTACLES) & inside).astype(np.uint8))
    det_boxes = [d.xyxy for d in dets]
    blob_boxes = [b[:4] for b in blobs]
    found = []
    for i in range(1, count):
        comp = comps == i
        if comp.sum() >= 0.002 * H * W:
            found.append((covered(comp, det_boxes), covered(comp, blob_boxes)))
    row["coverage"] = found
    obstacle_like = np.isin(gt, NON_WALKABLE)
    row["blob_on_obstacle"] = [bool(obstacle_like[int(y1):int(y2) + 1, int(x1):int(x2) + 1].mean() >= 0.3)
                               for x1, y1, x2, y2, _ in blobs]
    return row


def robust_cv(values):
    v = np.array(values)
    med = np.median(v)
    return float(1.4826 * np.median(np.abs(v - med)) / med)


def summarize(rows):
    out = {"images": len(rows)}
    for name in ("prior", "vp"):
        ratios = [r for row in rows for r in row[f"{name}_person_ratio"]]
        out[f"{name}_horizon"] = {"people": len(ratios), "median_h_over_v": float(np.median(ratios)),
                                  "robust_cv": robust_cv(ratios)}
        corr = [row[f"{name}_corridor"] for row in rows if row[f"{name}_corridor"]["pixels"] > 0]
        out[f"{name}_near_corridor"] = {f"mean_{k}": float(np.mean([c[k] for c in corr]))
                                        for k in ("walkable", "non_walkable", "sky")}
        out[f"{name}_near_corridor"]["images_mostly_not_walkable"] = int(sum(c["walkable"] < 0.5 for c in corr))
        out[f"{name}_near_corridor"]["images_with_sky_over_5pct"] = int(sum(c["sky"] > 0.05 for c in corr))
        cts = [c for row in rows for c in row[f"{name}_contacts"]]
        errs = np.abs([c["row_err"] for c in cts])
        logr = np.abs(np.log([c["dist_ratio"] for c in cts if c["dist_ratio"]]))
        out[f"{name}_contact"] = {"objects": len(cts), "median_abs_row_err_pct_H": float(100 * np.median(errs)),
                                  "p90_abs_row_err_pct_H": float(100 * np.percentile(errs, 90)),
                                  "distance_within_10pct": float(np.mean(logr < np.log(1.1)))}
    out["vp_found_share"] = float(np.mean([row["vp_conf"] > 0 for row in rows]))
    grounds = [row["ground"] for row in rows if "ground" in row]
    out["ground_region"] = {"images": len(grounds), "median_iou": float(np.median([g["iou"] for g in grounds])),
                            "median_obstacle_called_ground": float(np.median([g["obstacle_called_ground"] for g in grounds]))}
    found = np.array([f for row in rows for f in row["coverage"]] or np.zeros((0, 2)), bool)
    blobs = [b for row in rows for b in row["blob_on_obstacle"]]
    out["corridor_obstacles"] = {"labelled": len(found), "found_by_detector": float(found[:, 0].mean()),
                                 "found_by_blobs": float(found[:, 1].mean()),
                                 "found_by_either": float((found[:, 0] | found[:, 1]).mean()),
                                 "blobs_per_image": len(blobs) / len(rows),
                                 "blobs_on_labelled_obstacle": float(np.mean(blobs)) if blobs else None}
    for size in ("ms960", "ms640"):
        out[f"latency_{size}"] = {k: {"median": float(np.median([r[size][k] for r in rows])),
                                      "p95": float(np.percentile([r[size][k] for r in rows], 95))}
                                  for k in rows[0][size]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--min-conf", type=float, default=0.35, help="the runtime detector threshold")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)                 # edge-like: latency on one core
    cache = json.loads(args.dets.read_text())
    cfg = geo.SpatialConfig()
    rows = [evaluate_image(p, e, cfg, args.min_conf) for p, e in sorted(cache["images"].items())]
    summary = {"detections": cache["info"], "min_conf": args.min_conf, "config": vars(cfg), **summarize(rows)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    (args.out / "per_image.json").write_text(json.dumps(rows, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
