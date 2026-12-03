"""Memory accounting between side-by-side guarded jobs (scripts/guarded_run.py headroom_gb)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the guard uses Windows Job Objects")


def guard():
    spec = importlib.util.spec_from_file_location("guarded_run", Path(__file__).resolve().parents[1] / "scripts" / "guarded_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(tmp_path, pid, cap, peak):
    log = tmp_path / "job.csv"
    log.write_text("time,ram_used_pct,avail_gb,swap_pct,job_processes,job_rss_gb,job_peak_commit_gb,vram_mb\n"
                   + ("" if peak is None else f"10:00:00,20,70,1,3,2.0,{peak},900\n"))
    lock = tmp_path / "x.lock"
    lock.write_text(f"{pid} cap={cap} log={log} python train.py")
    return lock


def test_a_running_job_reserves_its_cap_minus_its_peak_commit(tmp_path):
    assert guard().headroom_gb(write(tmp_path, os.getpid(), 40, 12.5)) == pytest.approx(27.5)


def test_an_unreadable_log_reserves_the_whole_cap(tmp_path):
    assert guard().headroom_gb(write(tmp_path, os.getpid(), 40, None)) == 40


def test_a_finished_job_reserves_nothing(tmp_path):
    assert guard().headroom_gb(write(tmp_path, 999999, 40, 1.0)) == 0
    assert guard().headroom_gb(tmp_path / "missing.lock") == 0
