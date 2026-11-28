#!/usr/bin/env python3
"""Export a trained YOLO model to INT8 TFLite and compile it for the Coral.

  python train/export_edgetpu.py --weights runs/infra/weights/best.pt --name infra
  python train/export_edgetpu.py --weights yolov8n.pt --name yolov8n   # hazard model

Requirements: Linux x86-64 (Colab works) with the Edge TPU compiler.
ultralytics installs edgetpu_compiler itself on Debian/Ubuntu if it's missing.

Writes to models/:
  <name>_float32.tflite                     float baseline (CPU)
  <name>_full_integer_quant.tflite          INT8 (CPU)
  <name>_full_integer_quant_edgetpu.tflite  INT8 compiled for the Edge TPU
and prints the compiler log: check how many ops were "Mapped to Edge TPU".
Ops not mapped run on the host CPU and slow everything down.

The float vs INT8 vs Edge TPU comparison is one of the report's evaluation
items: run `yolo val model=<file> data=datasets/merged/data.yaml split=test imgsz=320`
on each file.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--data", default="datasets/merged/data.yaml",
                    help="representative images for INT8 calibration")
    a = ap.parse_args()
    os.makedirs("models", exist_ok=True)

    m = YOLO(a.weights)
    data = a.data if os.path.exists(a.data) else None   # None -> ultralytics uses coco8
    path = m.export(format="edgetpu", imgsz=a.imgsz, data=data)
    out_dir = os.path.dirname(str(path))
    for f in glob.glob(os.path.join(out_dir, "*.tflite")) + glob.glob(os.path.join(out_dir, "*.log")):
        base = os.path.basename(f)
        stem = os.path.splitext(os.path.basename(a.weights))[0]
        dst = os.path.join("models", base.replace(stem, a.name, 1))
        shutil.copy2(f, dst)
        print("->", dst)
    for log in glob.glob(os.path.join(out_dir, "*edgetpu*.log")):
        print(open(log).read())


if __name__ == "__main__":
    main()
