#!/usr/bin/env python3
"""Targeted fine-tune of the frozen Model 2 checkpoint (exp/m2-verification). The source checkpoint is only read.

    python models/signals/finetune.py --data <prepared>/signals_ft_<name>/data.yaml \
        --weights artifacts/weights/signals/yolov8s_640_masked_v2/best.pt --name ft_<name> [--epochs 30]

Per-source class-loss masking as in train.py, but with mosaic / mixup / copy-paste off so every image keeps its
own source mask (with mosaic the mask of the first tile is applied to all four). Backbone frozen (first 10 modules)
and a low learning rate, so the detector keeps what it learnt and mainly adjusts the head to the new negatives and
positives. Weights: artifacts/runs/signals/<name>/weights/best.pt (plain DetectionModel).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import REPO_ROOT  # noqa: E402
from models.signals.masked import SOURCE_MASKS, MaskedTrainer, set_masks, to_plain_checkpoint  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    before = sha(a.weights)
    set_masks(yaml.safe_load(a.data.read_text(encoding="utf-8")))
    print("annotated classes per source:", {s: m.int().tolist() for s, m in SOURCE_MASKS.items()}, flush=True)
    project = REPO_ROOT / "artifacts" / "runs" / "signals"
    YOLO(str(a.weights)).train(trainer=MaskedTrainer, data=str(a.data), imgsz=a.imgsz, epochs=a.epochs,
                               patience=a.patience, batch=a.batch, device=a.device, workers=a.workers,
                               lr0=a.lr0, lrf=0.1, warmup_epochs=1, freeze=a.freeze, optimizer="SGD",
                               mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0, fliplr=0.0,
                               project=str(project), name=a.name, exist_ok=False)
    assert sha(a.weights) == before, "the source checkpoint changed"
    for w in ("best.pt", "last.pt"):
        p = project / a.name / "weights" / w
        if p.exists():
            to_plain_checkpoint(p)
    print("weights:", project / a.name / "weights" / "best.pt", "| source checkpoint unchanged:", before[:8])


if __name__ == "__main__":
    main()
