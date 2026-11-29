#!/usr/bin/env python3
"""Model 2 (signals + APS pushbutton): YOLOv8n trained with per-source class-loss masking (masked.py).

  python models/signals/build_dataset.py      # once: prepared/signals_aps_v1
  python models/signals/train.py              # 640 px, 150 epochs, patience 30
  python models/signals/evaluate.py           # per-source test metrics + PTL go/stop check

Weights: artifacts/runs/signals/<name>/weights/best.pt, rewritten as a plain DetectionModel so the
runtime and evaluation load it without this repository's training code.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import PREPARED_DIR, REPO_ROOT  # noqa: E402
from models.signals.masked import SOURCE_MASKS, MaskedTrainer, set_masks, to_plain_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=PREPARED_DIR / "signals_aps_v1" / "data.yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    set_masks(yaml.safe_load(a.data.read_text(encoding="utf-8")))
    print("annotated classes per source:", {s: m.int().tolist() for s, m in SOURCE_MASKS.items()}, flush=True)
    name = a.name or f"{Path(a.model).stem}_{a.imgsz}_masked"
    project = REPO_ROOT / "artifacts" / "runs" / "signals"
    # fliplr=0: project-wide choice (left/right cues are spoken); mosaic stays on for the small signal boxes
    YOLO(a.model).train(trainer=MaskedTrainer, data=str(a.data), imgsz=a.imgsz, epochs=a.epochs,
                        patience=a.patience, batch=a.batch, device=a.device, fliplr=0.0,
                        project=str(project), name=name, exist_ok=True)
    for w in ("best.pt", "last.pt"):
        p = project / name / "weights" / w
        if p.exists():
            to_plain_checkpoint(p)
    print("weights:", project / name / "weights" / "best.pt")


if __name__ == "__main__":
    main()
