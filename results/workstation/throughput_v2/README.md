# Training throughput on the RTX 5080, yolov8n at 960 px (2026-12-01)

**Plan:** `docs/decisions/2026-12-01-throughput-benchmark-plan.md`.

**Setup:**
- **Tool:** `scripts/throughput_benchmark.py --guard-cap 48`. Every configuration ran as its own job under
  `scripts/guarded_run.py`, with `io_monitor.py` beside it.
- **Model and data:** the frozen E7 weights (read only) on the hard-linked view `hazards_3a/yolo_v2_bench`.
- **Fixed:** 4 workers, AMP, no cache.
- **Software:** Ultralytics 8.4.220, torch 2.11.0+cu128.

**Guard:** no job was stopped by the guard.

**Files:** the per-configuration results are the JSON files here (`clean_*`, `profile_*`, `confirm_*`).

## 1. Clean pass: batch scaling

**Setup:** 5,021 images per epoch, epoch 2 measured, with no per-batch synchronisation. Each epoch includes validation
on all 2,259 val images and a checkpoint write.

| batch | training images/s | epoch incl. val + save | val | GPU util mean / median | power | whole-GPU VRAM | job commit peak | RAM peak |
|---|---|---|---|---|---|---|---|---|
| 16 | 210.6 | 30.30 s | 6.26 s | 81 / 83 % | 208 W | 7.46 GB | 34.9 GB | 34.2 % |
| 24 | 219.1 | 29.46 s | 6.33 s | 87 / 90 % | 216 W | 9.88 GB | 37.1 GB | 35.0 % |
| 32 | 225.6 | 28.99 s | 6.51 s | 88 / 90 % | 225 W | 10.44 GB | 39.1 GB | 39.4 % |

**Data loading:** the data-loader wait was 0.2–0.4 % of the epoch, so disk caching was not run (the plan's condition
was a wait above 5 %).

## 2. Profile pass (instrumented; explains the clean numbers, slower by design)

**Setup:** synchronised per-batch timers, and a `torch.profiler` window over batches 15–34 of the measured epoch.

| batch | step (median) | transfer | optimizer per batch (per step) | forward/backward (estimated) | GPU kernel time / wall time in the window |
|---|---|---|---|---|---|
| 16 | 79.1 ms | 1.8 ms | 1.0 ms (3.8 ms, accumulation 4) | 76.3 ms (4.8 ms per image) | **72 %** |
| 24 | 111.4 ms | 2.6 ms | 1.4 ms (3.9 ms, accumulation 3) | 107.4 ms (4.5 ms per image) | **81 %** |
| 32 | 143.5 ms | 3.5 ms | 2.0 ms (3.9 ms, accumulation 2) | 138.0 ms (4.3 ms per image) | **84 %** |

**Where the time goes:**
- **Forward/backward** is about 96 % of each step. Transfer and the optimizer step are small.
- **Data-loader wait:** the median is 0.21 ms. In this pass the wait *share* (36–39 %) is an artefact: the profiler's
  own teardown is counted as wait.
- **Kernels:** the largest are cuDNN BatchNorm backward and forward (about 27 % of GPU kernel time), then NCHW ↔ NHWC
  layout conversions (about 13 %).
- **Idle GPU time** (the remaining 16–28 %) is launch and Python overhead, which falls as the batch grows.

**A lead for later, not tested:** channels-last memory format could remove most of the layout conversions. It was
excluded from this benchmark, and would need its own run and a check of the numerics.

## 3. Confirmation: batch 32, full dataset, 5 consecutive measured epochs

**Setup:** 10,042 images, 6 epochs, epoch 1 warm-up.

| epoch | training | val | save | total | training images/s |
|---|---|---|---|---|---|
| 1 (warm-up, not compared) | 62.6 s | 21.0 s | 0.5 s | 84.0 s | 160.5 |
| 2 | 44.5 s | 5.8 s | 0.2 s | 50.6 s | 225.5 |
| 3 | 44.4 s | 5.9 s | 0.2 s | 50.5 s | 225.9 |
| 4 | 44.5 s | 6.0 s | 0.2 s | 50.8 s | 225.5 |
| 5 | 44.5 s | 5.8 s | 0.2 s | 50.5 s | 225.8 |
| 6 | 44.5 s | 6.2 s | 0.2 s | 51.0 s | 225.5 |

**Steady state:**
- the whole-epoch time was **50.7 s** (min 50.5, max 51.0);
- training images/s varied by only 0.4;
- GPU at 91 % median utilisation and 232 W.

**Margins:**

| | peak | preferred target | hard limit |
|---|---|---|---|
| whole-GPU VRAM | **10.3 GB** (median 9.9 GB) | 12 GB | 13 GB |
| job commit | **41.5 GB** | 44 GB | 48 GB |
| system RAM | 43.1 % (median 39.9 %), at least 53.3 GB available | | |

**Paging:** the I/O monitor recorded bursts of up to 9,087 pages/s, only at start-up (process, workers, CUDA and the
warm-up epoch) and at the end (final validation and teardown).
- **Steady training** stayed under 500 pages/s.
- **Pagefile:** 1.2 % throughout.
- **Not heavy paging by the existing rule:** that needs 3 samples above the threshold while under 14 GB is available.

**Against batch 16 on full epochs** (the same 10,042 training and 2,259 val images): the 3A-C run, the registered arm
at batch 16, averaged **57.4 s** per steady epoch. That includes about 0.3 s per epoch of verified-copy overhead,
which the benchmark does not have.
- **Result:** batch 32 is therefore about **11–12 % faster per full epoch**.
- **Why the half-dataset sweep showed less (4.3 %):** validation is a fixed cost, so on 5,021-image epochs it weighs
  twice as much.

## 4. Recommendation for future campaigns: batch 32 at 960 px (4 workers, AMP, no cache)

**Stability:** batch 32 is stable over 5 consecutive full epochs, within both preferred targets, and with no guard
intervention.

**The fixed rule (plan §5) did not pick it on the half-dataset sweep.** The rule takes the smallest batch within 5 %
of the fastest, and there batch 32 was only 4.3 % ahead.

**Why batch 32 is chosen anyway (Daniel, 2026-12-01):**
- Measured on full epochs, it is 11–12 % faster than batch 16.
- It has comfortable resource margins.

**Recorded as a change** from the earlier rule for this decision.

**What changes and what does not:**
- **The completed arms keep batch 16.** 3A-C and 3A-X keep their recorded configuration.
- **The planned diagnostics also use batch 16,** so they stay comparable with 3A-C.
- **Optimisation is not identical at batch 32.**
  - It keeps batch 16's accumulation target (effective batch 64, 157 optimizer steps per epoch, weight decay × 1.0).
  - BatchNorm statistics are computed over 32 images instead of 16.
  - So a campaign at batch 32 is a new configuration. It registers its own control and is never compared directly with
    batch-16 runs.
