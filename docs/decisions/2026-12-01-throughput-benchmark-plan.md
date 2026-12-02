# Plan: guarded training-throughput benchmark on the RTX 5080 (2026-12-01; runs after 3A-X)

**Status:** prepared, not run.
- **When:** it runs only after the registered arms 3A-C and 3A-X have finished.
- **Scope:** it measures speed only. **Its runs are not experimental arms,** and none of their accuracy numbers is
  compared with anything.
- **The registered arms keep their configuration** (batch 16, 4 workers).
- **A future campaign** that adopts a different batch registers that batch as part of its own configuration.

## 1. Profile of the running workload (3A-C attempt 2: yolov8n E7, 960 px, batch 16, 4 workers, AMP)

**From the run's own log, `args.yaml` and passive samplers; nothing was changed in the running process.**

| item | measured |
|---|---|
| AMP | **on** (`amp: true`; Ultralytics "AMP: checks passed": torch autocast float16 with a gradient scaler) |
| dataset caching | **off** (`cache: false`); only Ultralytics' label-index `.cache` files exist |
| epoch (steady state, epoch 2 on) | about **57.2 s** in total: training pass **51.0 s** (628 batches at 12.3 batches/s, about **197 images/s**), validation **5.9 s** (71 batches), checkpoint writes plus the verified copy and metrics **about 0.3 s** |
| first epoch | training 62 s, validation 19.5 s (warm-up, loader start-up) |
| GPU (1-s samples) | utilisation **84–87 %**, power **about 205 W**, VRAM **7.7 GB** (whole GPU), SM clock 2,947 MHz |
| CPU | **about 25 %** (all 32 threads) |
| RAM, commit (guard log) | system RAM about 34–35 %; job commit peak 35.25 GB in the first two epochs (cap 40 GB) |
| paging, disk writes | `3a_c1_io.csv` and `3a_c1_io2.csv`; reported with the 3A-C results |

**What is not yet split:** the training pass into data-loader wait, CPU-to-GPU transfer, forward/backward and the
optimizer step. That needs timers inside the training process, so it is measured by the benchmark below and not by
touching the registered run.
- **Evidence from 30 November** (`results/workstation/throughput_v1/`): the data-loader wait was 0.2–0.5 % of
  training time.
- **Where the idle GPU time sits:** inside the step (Python and kernel-launch overhead of a 3 M-parameter network).
- **Batch 24 at 960 px** was only 3 % faster than batch 16.

## 2. Configurations (`scripts/throughput_benchmark.py`, extended)

**Common settings:**
- **Model:** the frozen E7 weights (read only).
- **Data:** a dedicated hard-linked view `hazards_3a/yolo_v2_bench`, so no `.npy` or `.cache` file lands in the arms'
  views.
- **Run length:** `fraction=0.5` (5,021 images), 2 epochs (the first warm-up, the second measured).
- **Validation:** `--val`, so the measured epoch includes validation on all 2,259 val images and a checkpoint write.
- **Fixed:** 960 px, 4 workers, seed 42.

| # | batch | cache | AMP | purpose |
|---|---|---|---|---|
| 1 | 16 | none | on | baseline (the registered configuration) |
| 2 | 24 | none | on | batch effect |
| 3 | 32 | none | on | batch effect |
| 4 | 16 | none | **off** | reference only: what AMP saves (not a candidate) |
| 5 | best of 1–3 | **disk** | on | **only if** that configuration's data-loader wait exceeds 5 % of the epoch. Disk caching writes about 2 MB of `.npy` per image (about 10 GB here), deleted afterwards. With the 0.2–0.5 % wait measured before, this is expected **not** to run |

**Excluded, per the instructions and the earlier evidence:**
- more workers;
- a RAM cache;
- pagefile changes;
- concurrent heavy jobs;
- `torch.compile`, channels-last and non-deterministic modes (they change numerics);
- bfloat16 (Ultralytics' trainer exposes only its float16 AMP).

**Measured per configuration:**
- training images/s, and the whole measured epoch's duration including validation and the checkpoint write;
- median data-loader wait and its share of the epoch;
- CPU-to-GPU transfer time;
- optimizer step time (per step, and spread over the batches);
- forward/backward time, estimated as step − transfer − optimizer;
- validation time and save time;
- GPU utilisation (mean and median) and mean power;
- peak reserved VRAM and whole-GPU VRAM;
- job peak commit, system RAM, paging peak, disk GB written and CPU utilisation.

## 2a. Revision (2026-12-01, Daniel): priorities and two separate passes

**Order:**
1. Batch scaling at 16, 24 and 32.
2. GPU kernel execution and idle-time analysis.
3. Training-step and validation throughput.
4. Data loading and caching, only if the profile points there.

**AMP-off (row 4):** optional, and run last if at all.

**Two separate passes per batch, so that instrumentation does not lower the measured throughput:**
- **Clean pass:**
  - **What it times:** no per-batch CUDA synchronisation. Only the epoch, validation and checkpoint write are timed,
    with one synchronisation each per epoch.
  - **Data-loader wait:** the time the CPU blocks on the loader.
  - **Counts:** these numbers are the throughput results.
- **Profile pass (`--profile`):**
  - **What it times:** synchronised timers for transfer, optimizer step and the whole step.
  - **Kernel window:** a `torch.profiler` window over 20 batches, recording total GPU kernel time against wall time
    (the GPU busy share, and so its idle share) and the 8 most expensive kernels.
  - **Purpose:** it explains the clean numbers, but is never used as one.

## 3. Resource limits (unchanged)

**Limits:**
- 48 GB job commit cap;
- 13 GB VRAM: the guard watchdog's whole-GPU limit, with a per-process VRAM cap of 10,500 MB so that the job plus the
  desktop's 1–2.5 GB stays under 13 GB;
- system RAM at most 85 %, at least 14 GB available;
- one heavy job at a time;
- paging and disk monitoring (`io_monitor.py` beside each configuration, under the light guard);
- emergency termination by the Job Object.

**A configuration that exceeds a limit:** it fails (out-of-memory, or the guard stops it), and the sweep stops there.

**Expected duration:** about 2–3 min per configuration, about 15 min in all.

## 4. Optimisation settings are not identical across batch sizes

Ultralytics accumulates gradients up to a nominal batch of 64:
- the accumulation is $\text{acc} = \max(\text{round}(64 / b), 1)$;
- weight decay is scaled by $b \cdot \text{acc} / 64$;
- the learning rate is not scaled.

| batch $b$ | accumulation | effective batch $b \cdot \text{acc}$ | optimizer steps per epoch (10,042 images) | weight decay × | BatchNorm statistics over |
|---|---|---|---|---|---|
| 16 | 4 | 64 | 157 | 1.000 | 16 images |
| 24 | 3 | **72** | **139** | **1.125** | 24 images |
| 32 | 2 | 64 | 157 | 1.000 | 32 images |

**Consequences:**
- **Batch 32** keeps the optimizer schedule of batch 16 but changes the BatchNorm statistics.
- **Batch 24** also changes the effective batch, the number of steps per epoch and the weight decay.
- **Accuracy:** no configuration in this benchmark is compared for accuracy with another, or with a registered arm.

## 5. Recommendation rule (fixed before measuring)

**Pick the fastest stable configuration,** not the one with the highest utilisation:
1. **Stable:** no guard intervention, no out-of-memory, and no paging burst above the existing threshold.
   - **Hard limits** (unchanged): 13 GB VRAM and 48 GB commit.
   - **Preferred targets** (revised by Daniel): whole-GPU VRAM at most **12 GB** and job commit at most **44 GB**.
   - **Not disqualifying:** a configuration over a preferred target but within the hard limits is not ruled out. Its
     margin to each target and limit, and the variation of VRAM and commit across training and validation, are
     reported.
2. **Fast:** among the stable configurations, take the **smallest batch whose whole-epoch time (training, validation
   and checkpoint) is within 5 % of the fastest**, from the clean pass.
3. **Warm-up excluded:** epoch 1 of every run is warm-up and is never compared. Steady state means the epochs from 2
   on.
   - **Confirmation:** the chosen configuration is re-run for **5 consecutive epochs**, and it is recommended only if
     epochs 2–5 confirm the speed: mean, minimum and maximum of the whole-epoch time, and the spread of images/s.
4. **Batch 24:** recommend it only if it beats both 16 and 32 by more than 5 %, because it alone changes the effective
   optimisation (§4).
4. **Recording:** the recommendation, with the measured numbers, goes to `results/workstation/throughput_v2/`, and
   `docs/training-defaults.md` is updated only for future campaigns.
