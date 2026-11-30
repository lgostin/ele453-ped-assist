#!/usr/bin/env python3
"""Cache Model 3A / COCO / 3B detections on CPU for the spatial-perception evaluation (no GPU).

Each image is first resized to a long side of 960 px (a runtime-like frame); boxes are stored in those
coordinates. Images are processed one at a time, so memory stays bounded. Run from the repository root:

  $env:CUDA_VISIBLE_DEVICES = "-1"   # an empty string deletes the variable in PowerShell
  python models/hazards/experiments/spatial_detections.py --images <folder or .txt list> --weights <best.pt> --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.obstacles.inference import IMAGE_EXTS  # noqa: E402
from ped_assist.perception.detectors import UltralyticsDetector  # noqa: E402

LONG_SIDE = 960


def list_images(source: Path, limit: int = 0):
    if source.suffix == ".txt":
        files = [Path(line.strip()) for line in source.read_text().splitlines() if line.strip()]
    else:
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return files[:limit] if limit else files


def load_frame(path, long_side=LONG_SIDE):
    """Image resized so its long side is long_side (the evaluation frame), or None if unreadable."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    scale = long_side / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--classes", default="", help="comma-separated class names to keep (default: all)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (the desktop is shared)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    keep = [c.strip() for c in args.classes.split(",") if c.strip()] or None
    detector = UltralyticsDetector(args.weights, role="hazard", conf=args.conf, imgsz=args.imgsz,
                                   keep=keep, device="cpu")
    images, latencies = {}, []
    for path in list_images(args.images, args.limit):
        frame = load_frame(path)
        if frame is None:
            print(f"[skip] unreadable: {path}")
            continue
        start = time.perf_counter()
        dets = detector.detect(frame)
        latencies.append(1000 * (time.perf_counter() - start))
        images[str(path)] = {"shape": list(frame.shape[:2]),
                             "dets": [[d.cls, round(d.conf, 4), *(round(v, 1) for v in d.xyxy)] for d in dets]}
    latencies.sort()
    info = {"weights": args.weights, "sha256": sha256(args.weights), "imgsz": args.imgsz, "conf": args.conf,
            "long_side": LONG_SIDE, "device": "cpu", "threads": args.threads, "images": len(images),
            "median_detector_ms": round(latencies[len(latencies) // 2], 1) if latencies else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"info": info, "images": images}))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
