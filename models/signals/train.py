#!/usr/bin/env python3
"""Model 2 (signals + APS pushbutton): YOLOv8n trained with per-source class-loss masking (masked.py).

  python models/signals/build_dataset.py      # once: prepared/signals_aps_v1
  python models/signals/train.py              # 640 px, 150 epochs, patience 30
  python models/signals/evaluate.py           # per-source test metrics + PTL go/stop check

Weights: artifacts/runs/signals/<name>/weights/best.pt, rewritten as a plain DetectionModel so the
runtime and evaluation load it without this repository's training code.

--loss source (default, v1 / v2 / sweep runs): masks.py's source-level mask. Wrong under mosaic, which keeps only
the first tile's file name (docs/decisions/2026-11-29-masked-loss-note-for-model2.md); kept to reproduce those runs.
--loss anchor: Model 3's corrected loss (models/hazards/masked_loss.py): a labelled box always trains its class,
and mosaic is switched off because tiles from sources with different masks cannot share one mask.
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
    ap.add_argument("--loss", default="source", choices=["source", "anchor"])
    a = ap.parse_args()
    data = yaml.safe_load(a.data.read_text(encoding="utf-8"))
    name = a.name or f"{Path(a.model).stem}_{a.imgsz}_masked"
    project = REPO_ROOT / "artifacts" / "runs" / "signals"
    # fliplr=0: project-wide choice (left/right cues are spoken)
    common = dict(data=str(a.data), imgsz=a.imgsz, epochs=a.epochs, patience=a.patience, batch=a.batch,
                  device=a.device, fliplr=0.0, project=str(project), name=name, exist_ok=True)
    if a.loss == "source":
        set_masks(data)
        print("annotated classes per source:", {s: m.int().tolist() for s, m in SOURCE_MASKS.items()}, flush=True)
        YOLO(a.model).train(trainer=MaskedTrainer, **common)
    else:
        from models.hazards.masked_loss import attach, exhaustive_masks
        # every source labels its annotated classes exhaustively, so the two lists are the same
        masks = exhaustive_masks({**data, "exhaustive_classes_by_source": data["annotated_classes_by_source"]})
        print("exhaustive classes per source:", {s: m.int().tolist() for s, m in masks.items()}, flush=True)
        yolo = YOLO(a.model)
        attach(yolo, masks)
        yolo.train(mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, **common)
    for w in ("best.pt", "last.pt"):
        p = project / name / "weights" / w
        if p.exists():
            to_plain_checkpoint(p)
    print("weights:", project / name / "weights" / "best.pt")


if __name__ == "__main__":
    main()
