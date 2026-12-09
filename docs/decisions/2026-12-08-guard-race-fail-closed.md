# 2026-12-08: guard race fix and fail-closed spill rule

## What failed

- `scripts/guarded_run.py` summed the memory of the job's processes with
  `psutil.Process(p).memory_info()` after checking `pid_exists(p)`. A process that exits between the two
  calls (an `nvidia-smi` call, a dataloader worker) raised `NoSuchProcess` and the guard crashed. Kill-on-close
  then ended the job. This stopped the I/O monitors of Phase 3 runs C0 and T3 (no `io.summary.json`) and left
  two stale `light_<pid>.lock` files. The heavy guard runs the same loop, so a training job could have been
  stopped the same way.
- `scripts/io_monitor.py` followed a stale `heavy_job.lock` (dead PID) and stopped at once, and crashed on a
  half-written (empty) lock.
- `data/autoannot/scripts/guarded_infer.py` had the same race in its telemetry thread. An exception there
  ended the thread **silently** while the job kept running, so the mandatory 512 MB shared-GPU spill rule was
  no longer enforced. A hung counter query or an unreadable counter had the same effect. This had not
  happened in a recorded run; it was found by reading the code and reproduced in a CPU-only test.

## Fix

- `guarded_run.py`: `tree_rss_gb()` counts a process that has exited as 0; the lock is also removed at exit
  on an unexpected exception.
- `io_monitor.py`: follows the heavy job only if the lock's PID is alive and is a guard process.
- `guarded_infer.py`: the spill rule now fails closed. The whole job is killed, and the reason written to
  the console and `<log>.gpu_peaks.json` (`"stopped"`), if the telemetry thread raises, ends, or is silent for
  120 s (a supervisor thread checks every 5 s and keeps ending the job after a failure), or if the job's
  shared-GPU counter is unreadable for 6 samples in a row after it worked, or never readable within 900 s.

No resource limit changed (13 GB default VRAM ceiling, 15 GB inference maximum, 512 MB spill limit, RAM
limits, commit caps). The frozen release copy and the archived ele453 guard are not modified.

## Evidence

CPU-only regression tests (Windows; no GPU, no data, real lock files untouched: `LOCALAPPDATA` points at a temp
directory) in `tests/guards/`:

    python -X utf8 tests/guards/test_guard_race.py --out <dir>                 # R1-R3: process-exit race, stale/empty lock
    python -X utf8 tests/guards/test_guard_telemetry.py --out <dir>            # T1-T8: spill rule fails closed
    python -X utf8 tests/guards/test_guard_race.py --impl main --out <dir>     # same cases against the pre-fix scripts
    python -X utf8 tests/guards/test_guard_telemetry.py --impl main --out <dir>

Against the pre-fix scripts the failure cases fail; with this fix all pass (the T7 control is never killed). Before
the fix, an end-to-end job whose telemetry thread failed ran its full 90 s unenforced with exit 0; after it, the job
was ended in 6 s.
