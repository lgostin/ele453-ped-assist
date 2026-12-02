"""Configuration check, effective learning-rate trace and EMA-counter option for models/hazards/finetune.py.

**Version:** written against Ultralytics 8.4.220.

**What the check copies from Ultralytics:**
- **The warm-up rule** (`BaseTrainer._do_train`): for $n_w$ warm-up iterations, bias groups fall from `warmup_bias_lr`
  and all other groups rise from 0, each to `initial_lr * lf(epoch)`. Momentum rises from `warmup_momentum` to
  `momentum`.
- **The groups** (`build_optimizer`): MuSGD builds 8 groups (weight, bn, bias and muon, each split into the
  classification head `cv3` at 3 × lr0 and the rest at lr0).

**How it is applied:** the check runs at `on_pretrain_routine_end`, after the optimizer, scheduler, EMA and any resumed
state exist, and before the first training step.
"""
import csv, json

import numpy as np

CHECKED = ("epochs", "imgsz", "batch", "workers", "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
           "warmup_bias_lr", "warmup_momentum", "mosaic", "close_mosaic", "patience", "seed", "deterministic", "amp",
           "cache", "save_period", "nbs", "cos_lr")


class ConfigMismatch(Exception):
    pass


class DryRunDone(Exception):
    pass


def group_table(optimizer, lr0):
    return [{"index": i, "param_group": g.get("param_group"), "muon": bool(g.get("use_muon")), "n_params": len(g["params"]),
             "initial_lr": g.get("initial_lr", g["lr"]), "lr_multiplier": round(g.get("initial_lr", g["lr"]) / lr0, 4),
             "lr_now": g["lr"], "momentum": g.get("momentum"), "weight_decay": g.get("weight_decay")}
            for i, g in enumerate(optimizer.param_groups)]


def warmup_table(trainer):
    """Learning rate and momentum of every group at 0, 1/4, 1/2, 3/4 and the end of warm-up (fresh starts only)."""
    a, nb = trainer.args, len(trainer.train_loader)
    nw = round(min(a.warmup_epochs, max(trainer.epochs - 1, 0)) * nb) if a.warmup_epochs > 0 else 0
    rows = []
    for ni in sorted({0, nw // 4, nw // 2, 3 * nw // 4, nw}):
        for i, g in enumerate(trainer.optimizer.param_groups):
            start, target = (a.warmup_bias_lr if g.get("param_group") == "bias" else 0.0), g["initial_lr"] * trainer.lf(0)
            rows.append({"ni": ni, "group": i, "param_group": g.get("param_group"),
                         "lr": round(float(np.interp(ni, [0, nw], [start, target])) if nw else target, 8),
                         "momentum": round(float(np.interp(ni, [0, nw], [a.warmup_momentum, a.momentum])) if nw else a.momentum, 4)})
    return nw, nb, rows


def make_check(registered, report_path, ema_updates=None, dry=False):
    """on_pretrain_routine_end: compare registered and effective arguments, optionally set the EMA counter, report."""
    def check(trainer):
        a = trainer.args
        mismatches = {k: {"registered": v, "effective": getattr(a, k, None)} for k, v in registered.items()
                      if k in CHECKED and getattr(a, k, None) != v}
        if ema_updates is not None:
            # Only the counter changes: it sets the EMA decay ramp d(n) = 0.9999 (1 - exp(-n / 2000)); no weights change
            trainer.ema.updates = ema_updates
        fresh = trainer.start_epoch == 0
        nw, nb, table = warmup_table(trainer) if fresh else (None, len(trainer.train_loader), [])
        report = {"mismatches": mismatches, "registered": registered,
                  "effective": {k: getattr(a, k, None) for k in CHECKED}, "optimizer_type": type(trainer.optimizer).__name__,
                  "groups": group_table(trainer.optimizer, a.lr0), "accumulate": trainer.accumulate, "nbs": a.nbs,
                  "batches_per_epoch": nb, "warmup_iterations": nw, "start_epoch": trainer.start_epoch,
                  "ema_updates_at_start": trainer.ema.updates,
                  "ema_decay_at_start": round(trainer.ema.decay(trainer.ema.updates), 6), "warmup_lr_table": table}
        report_path.write_text(json.dumps(report, indent=1, default=str))
        if mismatches:
            raise ConfigMismatch(mismatches)
        if dry:
            raise DryRunDone()
    return check


def make_weight_tracker(run_dir):
    """Raw training weights and weight drift, which Ultralytics checkpoints do not record (they store the EMA only).

    - At `on_pretrain_routine_end` (after any resumed state is loaded), the starting raw and EMA weights are kept on the
      CPU.
    - At every `on_model_save`:
      - the raw weights are written as `raw/epoch_NNN.pt`, loadable by `YOLO()` for validation;
      - `weight_drift.csv` gets the relative L2 change of the raw and EMA parameters from their start, the raw-to-EMA
        distance, and the same for float buffers (BatchNorm running statistics).
    """
    import copy, math
    import torch
    from ultralytics.utils.torch_utils import unwrap_model
    start = {}

    def tensors(module):
        p = {k: v.detach().float().cpu() for k, v in module.named_parameters()}
        b = {k: v.detach().float().cpu() for k, v in module.named_buffers() if v.is_floating_point()}
        return p, b

    def rel(a, b):     # ||a - b|| / ||b|| over all tensors
        num = math.sqrt(sum(float((a[k] - b[k]).pow(2).sum()) for k in b))
        return num / max(math.sqrt(sum(float(b[k].pow(2).sum()) for k in b)), 1e-12)

    def begin(trainer):
        start["raw"], start["ema"] = tensors(unwrap_model(trainer.model)), tensors(trainer.ema.ema)

    def record(trainer):
        done = trainer.epoch + 1
        raw_m = unwrap_model(trainer.model)
        snap = copy.deepcopy(raw_m).half().to(memory_format=torch.contiguous_format)
        if hasattr(snap, "criterion"):
            snap.criterion = None
        (run_dir / "raw").mkdir(exist_ok=True)
        torch.save({"epoch": trainer.epoch, "model": snap, "ema": None, "optimizer": None, "kind": "raw training weights",
                    "train_args": vars(trainer.args)}, run_dir / "raw" / f"epoch_{done:03d}.pt")
        (rp, rb), (ep, eb) = tensors(raw_m), tensors(trainer.ema.ema)
        row = {"epoch": done, "ema_updates": trainer.ema.updates, "ema_decay": round(trainer.ema.decay(trainer.ema.updates), 6),
               "raw_param_rel_change": rel(rp, start["raw"][0]), "ema_param_rel_change": rel(ep, start["ema"][0]),
               "raw_vs_ema_param_rel": rel(rp, ep), "raw_buffer_rel_change": rel(rb, start["raw"][1]),
               "ema_buffer_rel_change": rel(eb, start["ema"][1]),
               "raw_param_max_abs_change": max(float((rp[k] - start["raw"][0][k]).abs().max()) for k in rp),
               "ema_param_max_abs_change": max(float((ep[k] - start["ema"][0][k]).abs().max()) for k in ep)}
        path = run_dir / "weight_drift.csv"
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    return begin, record


def make_lr_trace(path):
    """on_train_batch_end: the learning rate and momentum actually used, per group; every batch of the first 10,
    every 25th batch of the first epoch, and the last batch of every epoch."""
    state = {"epoch": None, "i": 0}

    def trace(trainer):
        if state["epoch"] != trainer.epoch:
            state.update(epoch=trainer.epoch, i=0)
        i, nb = state["i"], len(trainer.train_loader)
        state["i"] += 1
        first = trainer.epoch == trainer.start_epoch
        if not ((first and (i < 10 or i % 25 == 0)) or i == nb - 1):
            return
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["epoch", "batch", "accumulate", "group", "param_group", "lr", "momentum"])
            for k, g in enumerate(trainer.optimizer.param_groups):
                w.writerow([trainer.epoch + 1, i, trainer.accumulate, k, g.get("param_group"), g["lr"], g.get("momentum")])
    return trace
