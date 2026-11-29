#!/usr/bin/env python3
"""Model 3A: pretrained COCO YOLO obstacle detection on still images (no training).

Reuses the shared runtime detector (ped_assist/perception/detectors.py), so the output is the
same list of Detection objects the pipeline consumes. Run from the repository root:

  python models/hazards/obstacles/inference.py --source <image or folder> --device 0
  python models/hazards/obstacles/inference.py --source <folder> --imgsz 640 --conf 0.25 --classes person,car,bench

COCO has no pole, bollard, barrier, curb or stairs class: those need the incoming datasets.
An image with no detections is never evidence that the path is clear.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from ped_assist.perception.detectors import UltralyticsDetector  # noqa: E402

DEFAULT_WEIGHTS = REPO_ROOT / "artifacts" / "weights" / "pretrained" / "yolov8n.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# COCO classes that can be a physical obstacle for a pedestrian. The baseline uses only the
# first six (people and vehicles); the static street furniture here is new for Model 3A.
OBSTACLE_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck",
                    "fire hydrant", "stop sign", "parking meter", "bench",
                    "dog", "chair", "potted plant", "suitcase"]


def list_images(source: Path, max_images: int = 0) -> list[Path]:
    files = [source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return files[:max_images] if max_images else files


def load_detector(weights, imgsz, conf, classes, device) -> UltralyticsDetector:
    # A path whose file is missing is downloaded there by Ultralytics if it is an official model name
    detector = UltralyticsDetector(str(weights), role="hazard", conf=conf, imgsz=imgsz,
                                   keep=classes, device=device)
    unknown = set(classes) - set(detector.model.names.values())
    if unknown:
        print(f"[warn] not classes of this model, they can never be detected: {sorted(unknown)}")
    return detector


def draw_detections(image, detections):
    out = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 140, 255), 3)
        cv2.putText(out, f"{det.cls} {det.conf:.2f}", (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="image file or folder")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--imgsz", type=int, default=640, help="input size (long side, pixels)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--classes", default=",".join(OBSTACLE_CLASSES), help="comma-separated class names")
    ap.add_argument("--device", default="0", help="cuda index such as 0, or cpu")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "hazards" / "obstacles")
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    detector = load_detector(args.weights, args.imgsz, args.conf, classes, args.device)
    images = list_images(args.source, args.max_images)
    args.out.mkdir(parents=True, exist_ok=True)

    class_counts, latencies_ms = Counter(), []
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"[skip] unreadable: {path}")
            continue
        start = time.perf_counter()
        detections = detector.detect(image)
        latencies_ms.append(1000 * (time.perf_counter() - start))
        class_counts.update(d.cls for d in detections)
        cv2.imwrite(str(args.out / f"{path.stem}.jpg"), draw_detections(image, detections))
        print(f"{path.name}: {len(detections)} detections " + ", ".join(
            f"{d.cls} {d.conf:.2f}" for d in detections))

    if latencies_ms:
        # The first call includes CUDA initialization, so the median is the useful number
        latencies_ms.sort()
        print(f"\n{len(latencies_ms)} images, median latency {latencies_ms[len(latencies_ms) // 2]:.1f} ms "
              f"(imgsz {args.imgsz}, device {args.device}); annotated images in {args.out}")
        print("detections per class:", dict(class_counts.most_common()))


if __name__ == "__main__":
    main()
