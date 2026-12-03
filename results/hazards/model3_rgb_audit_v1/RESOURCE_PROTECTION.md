# Resource protection for the audit (after the 2026-12-01 incident)

**Rule:** every memory-intensive audit job, CPU or GPU, runs through `scripts/guarded_run.py`. It runs one at a time,
enforced by `a machine-wide lock (%LOCALAPPDATA%/pedassist/heavy_job.lock)`.

```
python tools/guarded_run.py --job-mem-gb <cap> [--gpu] --log <run>_guard.csv -- <command ...>
```

## Enforcement

| mechanism | effect | verified |
|---|---|---|
| Windows Job Object, `JOB_OBJECT_LIMIT_JOB_MEMORY` | hard cap on the committed memory of the whole process tree; an allocation beyond it fails inside the job | yes: the same 400 MB allocation in a **grandchild** fails under a 0.25 GB cap (twice) and succeeds under a 1 GB cap and without the guard (`guard_probe*.csv`) |
| created suspended, assigned, then resumed (`NtResumeProcess`) | no child can start outside the job, not even the venv launcher's interpreter | yes: launcher, interpreter, child and grandchild all ran inside the job |
| no `BREAKAWAY_OK` flag; `KILL_ON_JOB_CLOSE` | children cannot leave the job; the whole tree ends if the guard exits, so no orphans | by construction (not stress-tested) |
| preflight | RAM < 75 %; available ≥ 14 GB + the job cap; VRAM ≤ 13 GB (the stricter existing limit); with `--gpu`, no other CUDA compute process; the lock is free | yes: the checks run before every job |
| watchdog every 2 s | terminates the whole job when RAM > 85 %, available < 14 GB, or VRAM > 13 GB; logs every sample and a peaks file | code review only: no memory-pressure test, as instructed |

## Notes

- **The job's `PeakJobMemoryUsed` counter includes a denied request,** so the sampled RSS column is used for monitoring.
- **Suggested caps:**

  | job | cap |
  |---|---|
  | review sheets | 2 GB |
  | video export (2 GB measured) | 4 GB |
  | detection cache on GPU (1.8 GB RSS measured) | 8 GB |

## Remaining risks in existing tools (not modified)

- **`models/hazards/viz/walk_viewer.py view`** (visualization owner) decodes the whole requested range into a list. That
  is about 1 GB per 30 s at 540 px, and unbounded for long ranges. Use short ranges, or `export`, which streams.
- **`models/hazards/experiments/model3_contact_sheet.py`** (in PR #6, frozen) keeps every thumbnail until the end. That
  is about 176 KB each, bounded only by the range and `--every` arguments. Run it through the guard.
