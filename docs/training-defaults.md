# Training defaults for Daniel's desktop workstation

Measured on 2026-11-30 (Ryzen 9 9950X3D, 96 GB RAM, RTX 5080 16 GB, Windows 11, Ultralytics 8.4.220); evidence in
[`results/workstation/throughput_v1/`](../results/workstation/throughput_v1/README.md). These are defaults for
**new** training runs **on this one machine**. Finished runs keep the settings recorded in their `results/` folders
and are not retrained.

**Other machines do not inherit these settings.** Worker count, batch size and memory use depend on the CPU, GPU,
RAM and operating system (each Windows worker alone cost ≈ 2.5 GB here). Contributors on other hardware calibrate
their own machine with the procedure below, or keep their training scripts' own defaults.

The safeguards in `CLAUDE.md` still apply unchanged: one GPU job at a time through `scripts/resource_monitor.py`,
this machine's budgets of GPU memory 10–12 GB (at most 13 GB sustained), RAM below 75 % (at most 85 %), no sustained paging, and a check for
leftover `python.exe` processes after every job.

## Machine-wide on this workstation (any model)

| setting | default | evidence |
|---|---|---|
| DataLoader workers | **6** (4 is the minimum that keeps up) | 4–16 workers give the same images/s; data waiting is 0.2–0.5 % of training time; each Windows worker costs ≈ 2.5 GB RAM |
| pinned memory | **on** (Ultralytics default; never set `PIN_MEMORY=False`) | off: −21 % images/s, the CPU→GPU copy takes 13× longer |
| prefetch | Ultralytics default (4 batches per training worker) | 2, 4 and 8 give the same images/s |
| image cache | **none** | data loading is not the bottleneck; a RAM cache is copied into every Windows worker |

## Per model and input size (calibrate each new one)

| model, input size | batch | images/s | job VRAM | GPU util (median) |
|---|---|---|---|---|
| yolov8n, 640 | **64** | 500 (batch 16: 377) | 8.1 GB (whole GPU ≤ 11.4 GB) | 90 % |
| yolov8n, 960 | **32** from 2026-12-01: about 225 images/s, whole GPU 10.3 GB, job commit 41.5 GB, 50.7 s per full epoch incl. val, against 57.4 s at batch 16 ([`throughput_v2`](../results/workstation/throughput_v2/README.md)). Previously 16 | 225 (16: 210) | 9.1 GB reserved (whole GPU 10.3 GB) | 91 % |

With these settings the remaining idle GPU time is inside the training step (Python and kernel-launch overhead of a
small network), so more workers or prefetching cannot raise it further.

Example (640 px): `python scripts/resource_monitor.py --suspend --log <run>_resources.csv -- python
models/hazards/obstacles/train_3a.py --data <data.yaml> --name <run> --batch 64 --workers 6 --cache none`.
`train_3a.py`'s own defaults (batch 32, 8 workers, RAM cache) are kept because they reproduce 3A v1.

## Calibration for a new machine, model or input size (≈ 10 minutes)

On a new machine, run step 1 first with `--workers 4 8` as well, since worker cost differs between systems.

1. With the workstation defaults fixed, sweep the batch size:
   `python scripts/throughput_benchmark.py --data <data.yaml> --model <weights> --imgsz <size> --workers 6 --batch 16 32 64`.
   Each configuration runs under the resource monitor; VRAM is capped at 12,000 MB (`--max-vram-mb`; on another GPU,
   about 75 % of its memory), and the sweep stops at the first
   configuration that runs out of memory (Ultralytics would otherwise halve the batch silently).
2. Choose the smallest batch within 5 % of the best images/s whose whole-GPU peak stays at or below 11 GB, leaving
   room for the desktop's other programs.
3. Only if the *wait* share in `summary.csv` exceeds 5 %: sweep `--workers 6 8 12` at that batch and take the
   smallest count within 3 % of the best, with RAM below 75 %.
4. Record the chosen batch and workers in the run's `results/` folder like every other training argument.

## Reproducibility

- Batch size is a training hyperparameter, not only a speed setting. Ultralytics accumulates gradients up to a
  nominal batch of 64, so the number of optimizer steps per epoch and the learning-rate scaling stay the same for
  batch 16–64, but BatchNorm statistics are computed over the actual batch, so results differ. Compare runs only at
  the same batch size, and keep `--optimizer` pinned.
- The worker count changes which worker draws which augmentation, so runs with different worker counts are not
  bit-identical. Keep it fixed within a comparison.
- `deterministic=True` (the Ultralytics default) stays on; disabling it, `torch.compile` and channels-last were not
  tested because they change numerics.

**Future throughput investigation (not yet tested):** channels-last memory layout for yolov8n at 960. In the 2026-12-01
profile, NCHW ↔ NHWC layout conversion kernels took about 13 % of GPU kernel time
(`results/workstation/throughput_v2/README.md` §2). It needs its own benchmark and a check of the numerics, and is
deferred until after the Model 3A optimisation diagnostics.
