"""Checkpoint bookkeeping of the resumable fine-tuning script (models/hazards/finetune.py), without training."""
import json

import pytest

from models.hazards import finetune as ft


def preserved(run_dir, done, payload=b"checkpoint"):
    keep = run_dir / "resume"
    keep.mkdir(parents=True, exist_ok=True)
    ckpt = keep / f"epoch_{done:03d}.pt"
    ckpt.write_bytes(payload)
    (keep / f"epoch_{done:03d}.json").write_text(json.dumps(
        {"epoch_completed": done, "sha256": ft.sha256(ckpt), "bytes": len(payload)}))
    return ckpt


def test_newest_verified_copy_is_chosen_and_tampered_or_partial_copies_are_skipped(tmp_path):
    preserved(tmp_path, 1)
    preserved(tmp_path, 2)
    preserved(tmp_path, 3).write_bytes(b"truncated")                # bytes changed after the sidecar was written
    (tmp_path / "resume" / "epoch_004.pt.tmp").write_bytes(b"x")    # interrupted copy: no sidecar
    good = ft.verified_checkpoints(tmp_path)
    assert [m["epoch_completed"] for _, m in good] == [1, 2]


def test_no_verified_copy_means_nothing_to_resume(tmp_path):
    assert ft.verified_checkpoints(tmp_path) == []


def test_results_rows_after_the_checkpoint_are_dropped_and_backed_up(tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text("epoch,time,loss\n1,10,0.9\n2,20,0.8\n3,30,0.7\n")
    ft.trim_results(csv, 2)
    assert csv.read_text() == "epoch,time,loss\n1,10,0.9\n2,20,0.8\n"
    assert len(list(tmp_path.glob("results.before_resume_*.csv"))) == 1


def test_label_path_follows_the_ultralytics_rule():
    assert ft.label_of("D:/p/images/train/a.jpg").as_posix() == "D:/p/labels/train/a.txt"


def test_training_commands_refuse_to_run_without_the_guard(monkeypatch):
    monkeypatch.delenv("PEDASSIST_GUARD_PID", raising=False)
    with pytest.raises(SystemExit):
        ft.require_guard()
