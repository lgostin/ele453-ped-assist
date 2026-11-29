#!/usr/bin/env python3
"""Camera motion and changing orientation: synthetic sequences rendered from WalkScapes val photos (CPU only).

A pure camera rotation R maps the image exactly by the homography H = K_out R K_in^-1, whatever the scene depth,
so orientation changes are known exactly: the reference horizon of frame 0 maps to l_t = G_t^-T l_0 with
G_t = H_t H_0^-1, and every base detection box maps to a known box. The reference is the vanishing-point estimate
of frame 0, checked against the labels (share of walkable pixels above it and sky below it). Errors are therefore
errors in *following* orientation changes; absolute horizon accuracy is measured on the static set. K_out zooms 1.5x so the rotated view stays inside the photo. Model 3A
runs on every rendered frame; the spatial state follows the frames as the runtime would.

Motions (30 fps, 3 s): gait sway (pitch 3 deg at 2 Hz, roll 2.5 deg and yaw 2 deg at 1 Hz), a slow tilt down to
10 deg and back (the horizon moves by about 20 % of the frame), and a fast head shake (yaw 6 deg at 1.5 Hz, up to
57 deg/s, about 30 px per frame).
Horizon methods: fixed (the base estimate, as a mount calibrated once), raw vanishing point per frame, smoothed.
Measured against the truth: horizon row and roll error, in-path decisions and distance band of the same tracks
(decided with the true horizon and walking direction), and tracking ID switches with and without motion
compensation.

  python models/hazards/experiments/spatial_motion.py --weights <3A best.pt> --out results/hazards/spatial_v0/motion
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.common import data_root  # noqa: E402
from models.hazards.experiments.spatial_detections import list_images, load_frame  # noqa: E402
from models.hazards.experiments.spatial_eval import VOID, load_mask  # noqa: E402
from models.hazards.experiments.spatial_tune_horizon import violation  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial.frame import new_state, step  # noqa: E402
from models.hazards.spatial.horizon import estimate_horizon  # noqa: E402
from models.hazards.spatial.overlay import draw  # noqa: E402
from ped_assist.perception.detectors import UltralyticsDetector  # noqa: E402
from ped_assist.tracking.iou_tracker import iou  # noqa: E402

FPS, FRAMES, ZOOM = 30, 90, 1.5
MOTIONS = {  # (pitch, roll, yaw) in degrees at time t (s); positive pitch looks down, positive yaw looks right
    "sway": lambda t: (3 * math.sin(2 * math.pi * 2 * t), 2.5 * math.sin(2 * math.pi * t), 2 * math.cos(2 * math.pi * t)),
    "tilt": lambda t: (10 * math.sin(math.pi * t / 3) ** 2, 0.0, 0.0),
    "turn": lambda t: (0.0, 0.0, 6 * math.sin(2 * math.pi * 1.5 * t)),
}
METHODS = ("fixed", "vp", "vp_smooth")


def rotation(pitch, roll, yaw):
    p, r, y = (math.radians(a) for a in (pitch, roll, yaw))
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
    return Rz @ Rx @ Ry


def warp_points(Hm, pts):
    p = np.hstack([np.asarray(pts, float), np.ones((len(pts), 1))]) @ Hm.T
    return p[:, :2] / p[:, 2:]


def true_horizon(ref, Hm, W, H):
    """The base reference horizon and walking direction mapped into the rendered frame."""
    xs, ys = geo.horizon_to_image([-W / 2, W / 2], [0, 0], ref, W, H)
    (x1, y1), (x2, y2) = warp_points(Hm, np.stack([xs, ys], 1))
    roll = math.atan2(y2 - y1, x2 - x1)
    hz = geo.Horizon(y1 + (W / 2 - x1) * math.tan(roll), roll, 1.0, "truth")
    walk = warp_points(Hm, [geo.apex(ref, W, H)])[0]
    cam = np.array(geo.apex(hz, W, H))
    return hz._replace(heading=float((walk - cam) @ [math.cos(roll), math.sin(roll)]))


def warp_box(Hm, box, W, H):
    x1, y1, x2, y2 = box
    p = warp_points(Hm, [(x1, y1), (x2, y1), (x1, y2), (x2, y2)])
    b = (max(p[:, 0].min(), 0), max(p[:, 1].min(), 0), min(p[:, 0].max(), W), min(p[:, 1].max(), H))
    # Objects mostly outside the rendered view are not counted
    return b if (b[2] - b[0]) * (b[3] - b[1]) > 0.5 * np.ptp(p[:, 0]) * np.ptp(p[:, 1]) else None


def id_switches(per_frame_matches):
    """CLEAR-MOT identity switches: a ground-truth object matched to a different track than before."""
    last, switches, matched, total = {}, 0, 0, 0
    for matches in per_frame_matches:
        for gt_id, track_id in matches.items():
            total += 1
            if track_id is None:
                continue
            matched += 1
            if gt_id in last and last[gt_id] != track_id:
                switches += 1
            last[gt_id] = track_id
    return switches, matched / max(total, 1)


def match_tracks(gt_boxes, tracks):
    pairs = sorted(((iou(g, tr.det.xyxy), gi, tr.id) for gi, g in gt_boxes.items() for tr in tracks), reverse=True)
    out, used = {gi: None for gi in gt_boxes}, set()
    for v, gi, tid in pairs:
        if v >= 0.3 and out[gi] is None and tid not in used:
            out[gi] = tid
            used.add(tid)
    return out


def render(base, Hm):
    return cv2.warpPerspective(base, Hm, base.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def run_sequence(base, labels, detector, motion, cfg_base, cfg):
    H, W = base.shape[:2]
    f_in = geo.focal_px(W, H, cfg_base)
    K_in = np.array([[f_in, 0, W / 2], [0, f_in, H / 2], [0, 0, 1]])
    K_out = K_in.copy()
    K_out[:2, :2] *= ZOOM
    homography = [K_out @ rotation(*MOTIONS[motion](i / FPS)) @ np.linalg.inv(K_in) for i in range(FRAMES)]
    frame0 = render(base, homography[0])
    ref = estimate_horizon(frame0, geo.prior_horizon(W, H, cfg), geo.focal_px(W, H, cfg))
    labels0 = cv2.warpPerspective(labels, homography[0], (W, H), flags=cv2.INTER_NEAREST, borderValue=VOID)
    base_ref = estimate_horizon(base, geo.prior_horizon(W, H, cfg_base), f_in)
    base_dets = detector.detect(base)
    states = {m: new_state(W, H, cfg, "external" if m == "fixed" else m) for m in METHODS}
    states["truth"] = new_state(W, H, cfg, "external")
    states["no_comp"] = new_state(W, H, cfg, "external", motion_comp=False, ground=False)
    log = {m: [] for m in METHODS}
    decisions = {m: [] for m in METHODS}
    matches = {"comp": [], "no_comp": []}
    latency, snapshots = [], []
    for i, Hm in enumerate(homography):
        frame = render(base, Hm)
        dets = detector.detect(frame)
        truth = true_horizon(ref, Hm @ np.linalg.inv(homography[0]), W, H)
        if i == 0:
            states["fixed"]["horizon"] = truth._replace(heading=0.0, source="fixed")
        states["truth"]["horizon"] = truth
        states["no_comp"]["horizon"] = truth
        results = {}
        for name, state in states.items():
            results[name], ms = step(state, frame, dets, i / FPS)
            if name == "vp_smooth":
                latency.append(ms)
        truth_by_id = {it["obs"].track_id: it for it in results["truth"]["hazards"]}
        for m in METHODS:
            hz = results[m]["horizon"]
            log[m].append(((hz.y - truth.y) / H, math.degrees(hz.roll - truth.roll)))
            for it in results[m]["hazards"]:
                ref_it = truth_by_id.get(it["obs"].track_id)
                if ref_it is not None and math.isfinite(it["obs"].distance) and math.isfinite(ref_it["obs"].distance):
                    decisions[m].append((it["state"]["in_path"] == ref_it["state"]["in_path"],
                                         it["obs"].band == ref_it["obs"].band,
                                         abs(math.log(it["obs"].distance / ref_it["obs"].distance))))
        gt_boxes = {j: b for j, d in enumerate(base_dets) if (b := warp_box(Hm, d.xyxy, W, H))}
        matches["comp"].append(match_tracks(gt_boxes, results["truth"]["tracks"]))
        matches["no_comp"].append(match_tracks(gt_boxes, results["no_comp"]["tracks"]))
        if i in (0, 22, 45, 67):
            snapshots.append((frame, results["vp_smooth"], truth))
    # The uncropped photo's own estimate, mapped into frame 0, shows how much cropping alone moves the estimate
    base_in_frame0 = true_horizon(base_ref, homography[0], W, H)
    summary = {"reference_vp_conf": ref.conf, "reference_label_violation": float(violation(ref, labels0, cfg)),
               "prior_label_violation": float(violation(geo.prior_horizon(W, H, cfg), labels0, cfg)),
               "uncropped_estimate_offset_pct_H": float(100 * (base_in_frame0.y - ref.y) / H),
               "base_objects": len(base_dets)}
    for m in METHODS:
        err = np.array(log[m])
        dec = np.array(decisions[m]) if decisions[m] else np.zeros((0, 3))
        summary[m] = {"horizon_abs_err_pct_H_median": float(100 * np.median(np.abs(err[:, 0]))),
                      "horizon_abs_err_pct_H_p95": float(100 * np.percentile(np.abs(err[:, 0]), 95)),
                      "roll_abs_err_deg_median": float(np.median(np.abs(err[:, 1]))),
                      "track_frames": len(dec), "in_path_agreement": float(dec[:, 0].mean()) if len(dec) else None,
                      "band_agreement": float(dec[:, 1].mean()) if len(dec) else None,
                      "distance_abs_log_err_median": float(np.median(dec[:, 2])) if len(dec) else None}
    for k, v in matches.items():
        sw, cov = id_switches(v)
        summary[f"tracking_{k}"] = {"id_switches": sw, "matched_share": cov}
    summary["latency_ms"] = {k: float(np.median([ms[k] for ms in latency])) for k in latency[0]}
    return summary, snapshots, cfg


def contact_sheet(snapshots, cfg, title):
    tiles = []
    for frame, res, truth in snapshots:
        H, W = frame.shape[:2]
        items = [{"obs": it["obs"], "box": tr.det.xyxy, "certainty": it["certainty"]}
                 for it in res["hazards"] for tr in res["tracks"] if tr.id == it["obs"].track_id]
        img = draw(frame, res["horizon"], cfg, items, res["ground"], res["blobs"], title)
        xs, ys = geo.horizon_to_image([-W, W], [0, 0], truth, W, H)
        cv2.line(img, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (360, int(360 * H / W))))
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path,
                    default=data_root() / "datasets" / "walkscapes-dataset-data-main" / "dataset" / "imgs" / "val")
    ap.add_argument("--names", required=True, help="comma-separated base image file names")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    detector = UltralyticsDetector(args.weights, role="hazard", conf=0.35, imgsz=640, device="cpu")
    cfg_base = geo.SpatialConfig()
    cfg = replace(cfg_base, focal_ratio=cfg_base.focal_ratio * ZOOM)
    names = [n for n in args.names.split(",") if n]
    paths = [p for p in list_images(args.images) if p.name in names]
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for path in paths:
        base = load_frame(path)
        labels = load_mask(path, base.shape)
        for motion in MOTIONS:
            summary, snaps, cfg_r = run_sequence(base, labels, detector, motion, cfg_base, cfg)
            results[f"{path.stem}/{motion}"] = summary
            cv2.imwrite(str(args.out / f"{path.stem}_{motion}.jpg"),
                        contact_sheet(snaps, cfg_r, f"{motion}: vp_smooth (magenta) vs truth (green)"),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
            print(path.stem, motion, json.dumps(summary))
    (args.out / "motion_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
