#!/usr/bin/env python3
"""Latency and GPU-memory benchmark of the pretrained Model 3A detector at several input sizes.

  python models/hazards/experiments/benchmark.py --source <image folder> --device 0
  python models/hazards/experiments/benchmark.py --source <folder> --device cpu --sizes 320 640 --max-images 20
  python models/hazards/experiments/benchmark.py --source <folder> --weights 3a.pt 3b.pt --sizes 640   # separate models

With several --weights, every frame goes through all models one after the other (a separate-model pipeline:
one letterbox, inference and NMS per model); the stage times are summed per frame.

Timing method:
- Images are decoded into RAM first, so disk reads are not timed.
- Each size gets warm-up calls first (CUDA kernel loading, cuDNN algorithm search, memory pool growth).
- Ultralytics times preprocess / inference / postprocess and calls torch.cuda.synchronize() at every
  boundary, so asynchronous GPU work is charged to the stage that launched it.
- End-to-end is a perf_counter around predict(), with a synchronize before and after.
- Peak GPU memory is torch.cuda.max_memory_allocated(): tensors held by PyTorch's caching
  allocator. It excludes the CUDA context (a few hundred MB), so it is a lower bound.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_images(folder: Path, max_images: int) -> list[np.ndarray]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)[:max_images]
    return [cv2.imread(str(p)) for p in paths]


def sync(device: str):
    if device != "cpu":
        torch.cuda.synchronize()


def benchmark_size(models, images, imgsz, conf, device, warmup) -> dict:
    for image in images[:warmup]:
        for model in models:
            model.predict(image, imgsz=imgsz, conf=conf, device=device, verbose=False)
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()

    stages = {"preprocess": [], "inference": [], "postprocess": []}
    end_to_end, detections = [], []
    for image in images:
        sync(device)
        start = time.perf_counter()
        results = [model.predict(image, imgsz=imgsz, conf=conf, device=device, verbose=False)[0] for model in models]
        sync(device)
        end_to_end.append(1000 * (time.perf_counter() - start))
        for stage in stages:
            stages[stage].append(sum(r.speed[stage] for r in results))
        detections.append(sum(len(r.boxes) for r in results))

    row = {"imgsz": imgsz, "device": device, "images": len(images)}
    row.update({f"{stage}_ms": round(float(np.mean(v)), 2) for stage, v in stages.items()})
    row.update({f"{stage}_ms_p95": round(float(np.percentile(v, 95)), 2) for stage, v in stages.items()})
    row["end_to_end_ms_mean"] = round(float(np.mean(end_to_end)), 2)
    row["end_to_end_ms_p50"] = round(float(np.percentile(end_to_end, 50)), 2)
    row["end_to_end_ms_p95"] = round(float(np.percentile(end_to_end, 95)), 2)
    row["fps_mean"] = round(1000 / row["end_to_end_ms_mean"], 1)
    row["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1) if device != "cpu" else ""
    row["detections_per_image"] = round(float(np.mean(detections)), 2)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="folder of images")
    ap.add_argument("--weights", nargs="+", default=[str(REPO_ROOT / "artifacts" / "weights" / "pretrained" / "yolov8n.pt")],
                    help="one model, or several run one after the other on every frame")
    ap.add_argument("--sizes", type=int, nargs="+", default=[320, 416, 640, 960])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0", help="cuda index such as 0, or cpu")
    ap.add_argument("--max-images", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "hazards" / "benchmark.csv")
    args = ap.parse_args()

    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    images = load_images(args.source, args.max_images)
    models = [YOLO(w) for w in args.weights]
    print(f"{len(images)} images of shape {images[0].shape}, {args.weights}, "
          f"{torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'}")

    rows = [benchmark_size(models, images, s, args.conf, device, args.warmup) for s in args.sizes]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Markdown table so the summary can be pasted into a results README
    print("| " + " | ".join(rows[0]) + " |")
    print("|" + "---|" * len(rows[0]))
    for row in rows:
        print("| " + " | ".join(str(v) for v in row.values()) + " |")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
