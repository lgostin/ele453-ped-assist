#!/usr/bin/env python3
"""Fine-tune Model B (infrastructure detector) on the merged dataset.

  python train/train_infra.py                       # GPU if available
  python train/train_infra.py --epochs 5 --fraction 0.1   # quick sanity run

No local GPU? Run this in Google Colab (Runtime -> GPU): clone the repo,
upload datasets/merged as a zip, `pip install ultralytics`, run this script.

Small input (320) and a nano model keep it Edge-TPU friendly. Test-set mAP
is printed at the end - that number goes in the report.
"""
from __future__ import annotations

import argparse
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/merged/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="COCO-pretrained start point")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of train set")
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="infra", help="run folder under runs/ (keep infra for the main model)")
    a = ap.parse_args()

    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                fraction=a.fraction, device=a.device, project=os.path.abspath("runs"), name=a.name,
                exist_ok=True, patience=15,
                fliplr=0.0)   # no horizontal flip: left/right direction cues matter
    best = YOLO(os.path.join("runs", a.name, "weights", "best.pt"))
    metrics = best.val(data=a.data, split="test", imgsz=a.imgsz)
    print("\nTEST mAP50:", round(metrics.box.map50, 4), " mAP50-95:", round(metrics.box.map, 4))
    for i, n in best.names.items():
        try:
            print(f"  {n:15s} AP50={metrics.box.ap50[i]:.3f}")
        except IndexError:
            pass


if __name__ == "__main__":
    main()
