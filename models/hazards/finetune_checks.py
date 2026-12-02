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
