"""Configuration check and warm-up table of models/hazards/finetune_checks.py, on stand-in trainer objects."""
import json
from types import SimpleNamespace

import pytest

from models.hazards import finetune_checks as fc


def trainer(warmup_bias_lr=0.0, momentum=0.9, lr0=0.0005, warmup_epochs=1.0):
    args = SimpleNamespace(lr0=lr0, lrf=0.1, momentum=momentum, warmup_bias_lr=warmup_bias_lr, warmup_momentum=0.8,
                           warmup_epochs=warmup_epochs, nbs=64, **{k: None for k in fc.CHECKED if k not in
                           ("lr0", "lrf", "momentum", "warmup_bias_lr", "warmup_momentum", "warmup_epochs", "nbs")})
    groups = [{"params": [1, 2], "lr": 0.0, "initial_lr": lr0, "momentum": momentum, "weight_decay": 0.0005, "param_group": "weight"},
              {"params": [3], "lr": 0.0, "initial_lr": 3 * lr0, "momentum": momentum, "weight_decay": 0.0, "param_group": "bias"}]
    ema = SimpleNamespace(updates=0, decay=lambda n: 0.9999 * (1 - 2.718281828 ** (-n / 2000)))
    return SimpleNamespace(args=args, optimizer=SimpleNamespace(param_groups=groups), train_loader=range(100), epochs=20,
                           start_epoch=0, lf=lambda e: 1.0, accumulate=4, ema=ema)


def test_warmup_table_follows_the_ultralytics_rule():
    nw, nb, rows = fc.warmup_table(trainer(warmup_bias_lr=0.1))
    assert (nw, nb) == (100, 100)
    first = {r["param_group"]: r for r in rows if r["ni"] == 0}
    last = {r["param_group"]: r for r in rows if r["ni"] == 100}
    assert first["bias"]["lr"] == pytest.approx(0.1) and first["weight"]["lr"] == 0.0       # bias falls, the rest rise
    assert last["bias"]["lr"] == pytest.approx(0.0015) and last["weight"]["lr"] == pytest.approx(0.0005)
    assert first["weight"]["momentum"] == 0.8 and last["weight"]["momentum"] == 0.9


def test_a_mismatch_aborts_before_training_and_is_reported(tmp_path):
    t = trainer(momentum=0.937)
    check = fc.make_check({"momentum": 0.9, "lr0": 0.0005}, tmp_path / "c.json")
    with pytest.raises(fc.ConfigMismatch):
        check(t)
    assert json.loads((tmp_path / "c.json").read_text())["mismatches"]["momentum"] == {"registered": 0.9, "effective": 0.937}


def test_dry_run_stops_after_the_report_and_sets_only_the_ema_counter(tmp_path):
    t = trainer()
    with pytest.raises(fc.DryRunDone):
        fc.make_check({"momentum": 0.9}, tmp_path / "c.json", ema_updates=13632, dry=True)(t)
    report = json.loads((tmp_path / "c.json").read_text())
    assert report["mismatches"] == {} and report["ema_updates_at_start"] == 13632 and report["ema_decay_at_start"] > 0.99
