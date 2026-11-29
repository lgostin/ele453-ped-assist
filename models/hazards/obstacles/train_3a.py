"""Train Model 3A (12-class obstacle detector) with the Ultralytics YOLO API.

    python models/hazards/obstacles/train_3a.py                              # full run
    python models/hazards/obstacles/train_3a.py --epochs 3 --save-period 1 --name 3a_smoke
    python models/hazards/obstacles/train_3a.py --resume artifacts/runs/hazards/3a_guidecane_v1/weights/last.pt
    python models/hazards/obstacles/train_3a.py --data <data root>/prepared/environment/yolo_v1/data.yaml --masked --mosaic 0
    python models/hazards/obstacles/train_3a.py --resume <run>/weights/last.pt --masked     # resume keeps the masks

--masked trains with per-image class-loss masking (models/hazards/masked_loss.py), read from the data.yaml key
exhaustive_classes_by_source; it requires --mosaic 0 when the sources have different masks.

Data: <data root>/prepared/hazards_3a/yolo_v1/data.yaml (data/preparation/prepare_hazards_3a.py).
Output: artifacts/runs/hazards/<name>/ (git-ignored): weights/{best,last,epochN}.pt, results.csv, plots,
run_info.json. Validation uses the val split only; the test split is kept for the final evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.common import DATA_ROOT, PREPARED_DIR  # noqa: E402

RUNS_DIR = REPO_ROOT / "artifacts" / "runs" / "hazards"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def portable(value) -> str:
    # machine-specific roots are replaced so run_info.json can be copied into results/
    s = Path(value).as_posix() if isinstance(value, Path) else str(value)
    return s.replace(DATA_ROOT.as_posix(), "<data root>").replace(REPO_ROOT.as_posix(), "<repo>")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=PREPARED_DIR / "hazards_3a" / "yolo_v1" / "data.yaml")
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "artifacts" / "weights" / "pretrained" / "yolov8n.pt",
                    help="COCO-pretrained start point")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15, help="early stopping: epochs without val fitness gain")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="ram", choices=["ram", "disk", "none"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-period", type=int, default=5, help="also keep weights/epochN.pt every N epochs")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="3a_guidecane_v1")
    ap.add_argument("--resume", type=Path, help="continue an interrupted run from its weights/last.pt")
    ap.add_argument("--masked", action="store_true", help="class-loss masking for partially annotated sources")
    ap.add_argument("--mosaic", type=float, default=1.0, help="mosaic probability (Ultralytics default 1.0)")
    ap.add_argument("--fraction", type=float, default=1.0, help="train on this fraction of the training list (smoke tests)")
    a = ap.parse_args()

    from ultralytics import YOLO, __version__  # imported after arg parsing so --help works without it
    import torch

    def with_masks(yolo, data_yaml):
        # callbacks are not stored in checkpoints, so a resumed masked run must re-attach them
        import yaml
        from models.hazards.masked_loss import attach, exhaustive_masks
        masks = exhaustive_masks(yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8")))
        attach(yolo, masks)
        print("masked loss, exhaustive classes per source:", {s: m.int().tolist() for s, m in masks.items()}, flush=True)
        return yolo

    if a.resume:
        # the checkpoint stores every training argument, so nothing else is passed
        model = YOLO(str(a.resume))
        if a.masked:
            with_masks(model, model.ckpt["train_args"]["data"])
        model.train(resume=True)
        return

    run_dir = RUNS_DIR / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    info = {"script": "models/hazards/obstacles/train_3a.py", "args": {k: portable(v) for k, v in vars(a).items()},
            "data_yaml_sha256": sha256(a.data), "start_weights_sha256": sha256(a.model),
            "ultralytics": __version__, "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    model = YOLO(str(a.model))
    if a.masked:
        with_masks(model, a.data)
    model.train(data=str(a.data), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch,
                workers=a.workers, cache=False if a.cache == "none" else a.cache, seed=a.seed,
                save_period=a.save_period, device=a.device, amp=True, project=str(RUNS_DIR), name=a.name,
                exist_ok=True, plots=True, mosaic=a.mosaic, fraction=a.fraction)


if __name__ == "__main__":
    main()
