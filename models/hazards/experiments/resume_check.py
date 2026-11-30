"""Check that an interrupted masked training run resumes with its masks, optimizer and EMA state (Phase 4 prerequisite).

    python models/hazards/experiments/resume_check.py --phase reference    # 4 epochs without interruption
    python models/hazards/experiments/resume_check.py --phase interrupt    # same run, stops after epoch 2 has been saved
    python models/hazards/experiments/resume_check.py --phase resume       # resumes like train_3a.py --resume --masked

The interruption is an exception raised right after the epoch-2 checkpoint is written, so the process ends as after a
crash. The resume phase uses the same two calls as train_3a.py (with_masks, then train(resume=True)) and, once
the trainer has loaded the checkpoint, compares its live state with the saved one. It then loads the final weights in
a separate `python -I` process, where this repository cannot be imported, to prove they need no training code.
Output: <run>/resume_check.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.common import PREPARED_DIR  # noqa: E402
from models.hazards.obstacles.train_3a import RUNS_DIR, with_masks  # noqa: E402

DATA = PREPARED_DIR / "environment" / "yolo_v1" / "data.yaml"
START = REPO_ROOT / "artifacts" / "weights" / "pretrained" / "yolov8n.pt"
STOP_AFTER = 2


def train_fresh(name: str, interrupt: bool):
    from ultralytics import YOLO
    model = with_masks(YOLO(str(START)), DATA)
    if interrupt:
        def stop(trainer):
            if trainer.epoch + 1 == STOP_AFTER:
                raise RuntimeError(f"simulated interruption after epoch {STOP_AFTER}")
        model.add_callback("on_model_save", stop)
    # the settings of a masked train_3a.py run, on 5 % of the unified training list
    model.train(data=str(DATA), epochs=4, imgsz=640, batch=16, workers=4, cache=False, seed=42, save_period=1,
                device="0", amp=True, project=str(RUNS_DIR), name=name, exist_ok=True, plots=False,
                mosaic=0.0, fraction=0.05)


def tensors_equal(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return torch.equal(a.detach().cpu().float(), b.detach().cpu().float())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tensors_equal(a[k], b[k]) for k in a)
    return a == b


def resume(name: str):
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import unwrap_model
    from models.hazards.masked_loss import MaskedDetectionLoss

    last = RUNS_DIR / name / "weights" / "last.pt"
    saved = torch.load(last, map_location="cpu", weights_only=False)
    checks = {"checkpoint_epoch": saved["epoch"] + 1, "optimizer_saved": saved["optimizer"] is not None}

    def after_load(trainer):
        # runs after train_3a's masking callback, once the trainer has restored the checkpoint
        live = trainer.optimizer.state_dict()
        checks["start_epoch"] = trainer.start_epoch + 1
        checks["optimizer_state_equal"] = tensors_equal(saved["optimizer"]["state"], live["state"])
        checks["optimizer_lr_equal"] = [g["lr"] for g in saved["optimizer"]["param_groups"]] == [g["lr"] for g in live["param_groups"]]
        checks["ema_weights_equal"] = tensors_equal(saved["ema"].float().state_dict(), trainer.ema.ema.float().state_dict())
        checks["ema_updates_equal"] = saved["updates"] == trainer.ema.updates
        checks["best_fitness_equal"] = saved["best_fitness"] == trainer.best_fitness
        checks["criterion_at_start"] = type(unwrap_model(trainer.model).criterion).__name__

    def first_batch(trainer):
        if "criterion_after_batch" not in checks:
            crit = unwrap_model(trainer.model).criterion
            checks["criterion_after_batch"] = type(crit).__name__
            # `known` is set by the masked loss on every batch: proof that the masked path ran
            checks["mask_applied_in_batch"] = isinstance(crit, MaskedDetectionLoss) and hasattr(crit, "known")

    model = with_masks(YOLO(str(last)), model_data(last))
    model.add_callback("on_train_start", after_load)
    model.add_callback("on_train_batch_end", first_batch)
    model.train(resume=True)
    checks["plain_load"] = {w: plain_load(RUNS_DIR / name / "weights" / w) for w in ("best.pt", "last.pt")}
    out = RUNS_DIR / name / "resume_check.json"
    out.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


def model_data(last: Path) -> str:
    return torch.load(last, map_location="cpu", weights_only=False)["train_args"]["data"]


def plain_load(weights: Path) -> dict:
    """Load and run the weights in an isolated interpreter (no repository on sys.path, other working directory)."""
    image = next((PREPARED_DIR / "environment" / "yolo_v1" / "images" / "val").glob("guidecane__*"))
    code = ("import sys, torch; from ultralytics import YOLO; m = YOLO(sys.argv[1]); r = m.predict(sys.argv[2], verbose=False)[0];"
            "c = torch.load(sys.argv[1], map_location='cpu', weights_only=False);"
            "print(type(m.model).__name__, len(m.names), len(r.boxes), 'models.hazards' in sys.modules,"
            " getattr(c['model'] or c['ema'], 'criterion', None))")
    with tempfile.TemporaryDirectory() as cwd:
        p = subprocess.run([sys.executable, "-I", "-c", code, str(weights), str(image)], cwd=cwd,
                           capture_output=True, text=True)
    fields = p.stdout.split()
    return {"exit_code": p.returncode, "model_class": fields[0] if fields else None,
            "classes": int(fields[1]) if len(fields) > 1 else None, "repo_module_imported": fields[3:4] == ["True"],
            "criterion_in_checkpoint": fields[4:5] != ["None"], "stderr_tail": p.stderr[-300:] if p.returncode else ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["reference", "interrupt", "resume"])
    ap.add_argument("--name", default=None, help="run name (default: resume_check, or resume_check_ref)")
    a = ap.parse_args()
    name = a.name or ("resume_check_ref" if a.phase == "reference" else "resume_check")
    if a.phase == "resume":
        resume(name)
        return
    try:
        train_fresh(name, interrupt=a.phase == "interrupt")
    except RuntimeError as e:
        if "simulated interruption" not in str(e):
            raise
        print(e, flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
