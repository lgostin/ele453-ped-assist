#!/usr/bin/env python3
"""Real detector behaviour over time: WalkScapes val photos animated by a walking camera's rotation (CPU only).

As in spatial_motion.py (v0), each frame is the photo seen through a rotated camera, H_t = K_out R_t K_in^-1, so the
true image motion of every object is known. The motion combines gait sway (pitch 3 deg at 2 Hz, roll 2.5 deg and
yaw 2 deg at 1 Hz), a slow look down by 6 deg and back, and a head turn of +-8 deg at 0.5 Hz; 6 s at 30 fps.
Model 3A and Model 3B run on every rendered frame (cached), so box jitter, intermittent misses and false positives
are the real detectors'. Truth objects are the 3A and 3B detections of frame 0 (conf >= 0.4), mapped to frame t;
the true horizon is frame 0's vanishing-point estimate mapped the same way.
Not tested here: walking forward (translation, parallax) and moving objects; the synthetic scenes cover those.

Base photos: per photo series, the first two val photos (by name) with vanishing-point confidence >= 0.9, at least
two 3A objects in the corridor and one outside (v0 rule, artifacts/hazards/spatial/det_3a_walkscapes_val.json).

  python models/hazards/experiments/spatial_sequences.py detect --weights-3a <3a.pt> --weights-3b <3b.pt> --out <dir>
  python models/hazards/experiments/spatial_sequences.py evaluate --out <dir> [--video <name>]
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
from models.hazards.experiments.spatial_detections import load_frame  # noqa: E402
from models.hazards.experiments.spatial_eval import to_detections  # noqa: E402
from models.hazards.experiments.spatial_motion import ZOOM, render, rotation, true_horizon, warp_box  # noqa: E402
from models.hazards.experiments.spatial_seq_eval import CONFIGS_V2, evaluate_sequence, write_video  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import observation as obsv  # noqa: E402
from models.hazards.spatial.horizon import estimate_horizon  # noqa: E402
from models.hazards.spatial.classes import group  # noqa: E402
from ped_assist.contracts.types import Detection  # noqa: E402
from ped_assist.tracking.iou_tracker import iou  # noqa: E402

FPS, SECONDS = 30, 6
VAL = data_root() / "datasets" / "walkscapes-dataset-data-main" / "dataset" / "imgs" / "val"
DET_CACHE = REPO_ROOT / "artifacts" / "hazards" / "spatial" / "det_3a_walkscapes_val.json"


def walk(t):
    """(pitch, roll, yaw) in degrees: gait sway, a slow look down and back, a head turn."""
    pitch = 3 * math.sin(2 * math.pi * 2 * t) + 6 * math.sin(math.pi * t / SECONDS) ** 2
    return pitch, 2.5 * math.sin(2 * math.pi * t), 2 * math.cos(2 * math.pi * t) + 8 * math.sin(math.pi * t)


def choose_bases(cfg, per_series=2, exclude=(), min_vp_conf=0.9):
    """exclude: photo names that may not be chosen (phase 6: E3's selection negatives and the earlier bases)."""
    cache = json.loads(DET_CACHE.read_text())
    chosen = {}
    for path, entry in sorted(cache["images"].items()):
        name = Path(path).name
        if name in exclude:
            continue
        series = name.rsplit("_", 1)[0]
        if len(chosen.get(series, [])) >= per_series:
            continue
        frame = load_frame(VAL / name)
        H, W = frame.shape[:2]
        hz = estimate_horizon(frame, geo.prior_horizon(W, H, cfg), geo.focal_px(W, H, cfg))
        dets = [d for d in to_detections(entry) if d.conf >= 0.4]
        obs = [obsv.observe(d, hz, W, H, cfg, dets) for d in dets]
        vis = [o for o in obs if o.contact == "visible"]
        if hz.conf >= min_vp_conf and sum(o.relevance == 1 for o in vis) >= 2 and sum(o.relevance == 0 for o in vis) >= 1:
            chosen.setdefault(series, []).append(name)
    return sorted(n for names in chosen.values() for n in names)


def homographies(W, H, cfg_base):
    f = geo.focal_px(W, H, cfg_base)
    K_in = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    K_out = K_in.copy()
    K_out[:2, :2] *= ZOOM
    return [K_out @ rotation(*walk(i / FPS)) @ np.linalg.inv(K_in) for i in range(FPS * SECONDS)]


def detect(args, cfg_base):
    import torch
    from ped_assist.perception.detectors import UltralyticsDetector
    torch.set_num_threads(4)
    models = {s: UltralyticsDetector(w, role="hazard", conf=0.25, imgsz=640, device="cpu")
              for s, w in (("3a", args.weights_3a), ("3b", args.weights_3b))}
    for name in choose_bases(cfg_base):
        base = load_frame(VAL / name)
        frames = []
        for Hm in homographies(base.shape[1], base.shape[0], cfg_base):
            image = render(base, Hm)
            frames.append({s: [[d.cls, round(d.conf, 4), *(round(v, 1) for v in d.xyxy)] for d in m.detect(image)]
                           for s, m in models.items()})
        (args.out / f"{Path(name).stem}.json").write_text(json.dumps({"base": name, "frames": frames}))
        print(name, sum(len(f["3a"]) for f in frames), sum(len(f["3b"]) for f in frames))


def sequence(path, cfg_base, cfg, dedupe=False):
    """Frames, per-frame detections by source, truth boxes and true horizons of one cached sequence. dedupe (phase 3):
    merge frame-0 truth objects of the same class group that overlap (IoU >= 0.5)."""
    cache = json.loads(path.read_text())
    base = load_frame(VAL / cache["base"])
    H, W = base.shape[:2]
    hs = homographies(W, H, cfg_base)
    frames = [render(base, Hm) for Hm in hs]
    dets = [{s: [Detection(c, conf, tuple(b), s) for c, conf, *b in f[s]] for s in f} for f in cache["frames"]]
    ref = estimate_horizon(frames[0], geo.prior_horizon(W, H, cfg), geo.focal_px(W, H, cfg))
    objects = [d for s in ("3a", "3b") for d in dets[0][s] if d.conf >= 0.4]
    if dedupe:
        # One physical object, one truth object: frame 0 often has a bollard box and a cone_barrel box on one post
        kept = []
        for d in sorted(objects, key=lambda d: -d.conf):
            if not any(group(k.cls) == group(d.cls) and iou(k.xyxy, d.xyxy) >= 0.5 for k in kept):
                kept.append(d)
        objects = kept
    truth = []
    for Hm in hs:
        G = Hm @ np.linalg.inv(hs[0])
        boxes = {i: b for i, d in enumerate(objects) if (b := warp_box(G, d.xyxy, W, H))}
        truth.append((boxes, true_horizon(ref, G, W, H)))
    return frames, dets, objects, truth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["detect", "evaluate"])
    ap.add_argument("--weights-3a")
    ap.add_argument("--weights-3b")
    ap.add_argument("--video", default="", help="sequence name to render as the diagnostic video")
    ap.add_argument("--phase3", action="store_true", help="evaluate the phase 3 configurations (CONFIGS_V2)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg_base = geo.SpatialConfig()
    cfg = replace(cfg_base, focal_ratio=cfg_base.focal_ratio * ZOOM)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "detect":
        return detect(args, cfg_base)
    results = {}
    for path in sorted(args.out.glob("*.json")):
        if path.stem == "sequence_metrics":
            continue
        seq = sequence(path, cfg_base, cfg, dedupe=args.phase3)
        results[path.stem] = evaluate_sequence(seq, cfg, FPS, CONFIGS_V2 if args.phase3 else None)
        print(path.stem, json.dumps(results[path.stem]["v2" if args.phase3 else "v1"]))
        if path.stem == args.video:
            write_video(seq, cfg, FPS, args.out / f"demo_{path.stem}.mp4")
    (args.out / "sequence_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
