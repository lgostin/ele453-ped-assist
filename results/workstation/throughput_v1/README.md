# Training throughput on the desktop workstation (2026-11-30)

Measured after the Model 3 phase 4 campaign, with `scripts/throughput_benchmark.py`. Recommended defaults derived
from these numbers: [`docs/training-defaults.md`](../../../docs/training-defaults.md). All 16 runs: `all_runs.csv`.

Hardware and software: Ryzen 9 9950X3D (16 cores / 32 threads), 96 GB RAM, RTX 5080 16 GB (driver 616.92),
Windows 11, Python 3.11.9, torch 2.11.0+cu128, Ultralytics 8.4.220.

Workload: yolov8n from COCO weights, `hazards_3a/yolo_v2` (first 5,021 training images, `fraction=0.5`), 2 epochs,
AMP, seed 42, `deterministic=True`, no image cache; epoch 1 is warm-up, epoch 2 is measured. Every configuration ran as
its own process under `scripts/resource_monitor.py --suspend` (2 s sampling), one at a time; VRAM was capped at
12,000 MB per process. No job was suspended, the pagefile stayed at 1.0–1.1 %, and no process was left over.

Columns: training images/s over the measured epoch; *wait* = share of the epoch spent waiting for the DataLoader;
*transfer* = median `preprocess_batch` time (CPU→GPU copy + normalisation) per batch; *step* = median time per batch
from receiving it to the end of the optimizer / EMA step; GPU utilisation from `nvidia-smi` every 0.5 s (mean /
median); *job VRAM* = PyTorch reserved memory; *GPU VRAM* = whole-GPU peak including the desktop's other programs
(≈ 1–2.5 GB, varying).

## 1. Workers (batch 16, 640 px, prefetch 4, pinned memory)

| workers | images/s | wait | step ms | GPU util | job RAM GB | RAM % |
|---|---|---|---|---|---|---|
| 4 | 376 | 0.5 % | 41.3 | 67 / 66 % | 13.7 | 29.3 |
| 8 | 375 | 0.5 % | 41.6 | 68 / 68 % | 23.0 | 37.5 |
| 12 | 373 | 0.5 % | 41.9 | 67 / 67 % | 32.4 | 45.9 |
| 16 | 377 | 0.5 % | 41.6 | 66 / 67 % | 42.2 | 54.5 |

Workers do not matter at batch 16: the DataLoader is never the bottleneck (0.5 % waiting). Each worker costs
≈ 2.4–2.8 GB of RAM (Windows starts every worker as a new Python process with its own copy of the dataset object).
24 workers were not tried: no gain from 4 to 16, and RAM would have reached ≈ 70 %.

## 2. Batch size (8 workers, 640 px)

| batch | images/s | step ms (per image) | transfer ms | GPU util | job VRAM MB | GPU VRAM MB | RAM % |
|---|---|---|---|---|---|---|---|
| 16 | 377 | 41.3 (2.58) | 0.85 | 62 / 64 % | 2,062 | 4,074 | 37.6 |
| 32 | 456 (+21 %) | 68.1 (2.13) | 1.59 | 77 / 79 % | 4,148 | 6,391 | 40.5 |
| 64 | **501 (+33 %)** | 125.2 (1.96) | 3.06 | 87 / 90 % | 8,134 | 10,688 | 47.3 |

The limit is the training step itself: a fixed per-step cost (Python, many small CUDA kernel launches, the loss's
target assignment, the EMA update) that a larger batch spreads over more images. Batch 128 would need ≈ 16 GB.

## 3. Batch 64: workers, prefetch, pinned memory, mosaic

| change (from batch 64, 8 workers, prefetch 4, pinned, mosaic 1) | images/s | wait | transfer ms | GPU util | job RAM GB | RAM % |
|---|---|---|---|---|---|---|
| 4 workers | 501 | 0.4 % | 3.04 | 85 / 91 % | 18.0 | 33.6 |
| 6 workers | 498 | 0.2 % | 3.09 | 85 / 89 % | 25.3 | 40.8 |
| 12 workers | 499 | 0.2 % | 3.09 | 88 / 91 % | 40.0 | 54.5 |
| prefetch 2 | 500 | 0.2 % | 3.06 | 88 / 90 % | 30.4 | 45.5 |
| prefetch 8 | 499 | 0.2 % | 3.14 | 88 / 89 % | 36.5 | 51.9 |
| **pinned memory off** | **393 (−21 %)** | 0.4 % | **38.84** | 71 / 69 % | 29.5 | 44.7 |
| mosaic 0 (6 workers) | 498 | 0.2 % | 3.05 | 86 / 90 % | 25.3 | 40.8 |

Prefetch has no effect; pinned memory is essential (without it the copy to the GPU takes 13× longer); 4 workers
already keep up at 500 images/s, 6 leave a margin. Mosaic's extra loading work is not a limit either.

## 4. 960 px (8 workers)

| batch | images/s | step ms | GPU util | job VRAM MB | GPU VRAM MB | job RAM GB | RAM % |
|---|---|---|---|---|---|---|---|
| 16 | 210 | 74.2 | 82 / 82 % | 4,610 | 7,475 | 35.0 | 50.1 |
| 24 | 217 (+3 %) | 107.5 | 87 / 90 % | 6,700 | 9,882 | 33.4 | 48.5 |

At 960 px the GPU is already busy at batch 16; batch 32 would exceed the VRAM budget.

## 5. Conclusions

- Throughput plateaus at ≈ 500 images/s for yolov8n at 640 (batch 64) and ≈ 215 images/s at 960 (batch 16–24),
  with median GPU utilisation ≈ 90 %. The remaining idle time is inside the training step, not in data loading.
- Not tried, because they change numerics or reproducibility: `deterministic=False` (lets cuDNN pick faster,
  non-deterministic algorithms), `torch.compile`, channels-last memory format. RAM / disk caching was not retested:
  with 0.2–0.5 % of training time spent waiting for data, it could only speed up validation (Phase 4 proposal:
  15 % faster epochs including validation, at the cost of one dataset copy per Windows worker).
- The "loader-only images/s" column in `all_runs.csv` is inflated at batch 64 (the pass starts with batches the
  workers had already prefetched); use the *wait* share instead.
