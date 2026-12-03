# Model 3A / 3B: complete measured compute history (2026-12-02)

**Scope:**
- **Covered:** every identifiable Model 3A / 3B training run on this workstation, from 28 November to 2 December 2026.
- **GPU and machine:** NVIDIA GeForce RTX 5080 16 GB, the only GPU used for Model 3 (Ryzen 9 9950X3D, 94 GB RAM). One
  GPU job ran at a time, so GPU hours equal wall-clock hours.
- **Software:** Ultralytics 8.4.220, torch 2.11.0+cu128.
- **How it was made:** read-only, by `models/hazards/experiments/model3_compute_history.py`, which writes
  `compute_history.json` and `runs.csv`. No run, log or checkpoint was changed.
- **Not included:** Models 1 / 2, which ran on Lola's RTX 5060 Ti.
  - **Her figure:** the latest verified and corrected campaign total is about **13.7 GPU hours across 17 runs**
    (Daniel, 2026-12-02).
  - **Superseded:** the earlier 13.4 h in `results/training_campaign_audit.md` on the integration branch.

## Presentation summary

| | runs | epochs | GPU time |
|---|---|---|---|
| Deployed models only (E7 for 3A, E3 for 3B) | 2 | 175 | **2.5 h** |
| Phase 4 campaign (E1–E7) | 7 | 629 | **8.3 h** training, + 1.4 h validation / selection = 9.7 h (the report's "≈ 9.5 GPU hours") |
| **All Model 3 training runs** | **38** | **982** | **11.8 h measured training; 12.1 h job wall time** |
| … of which outside Phase 4 (baselines, set-up, fine-tuning, diagnostics, Stage A–C) | 31 | 353 | 3.5 h training (3.8 h wall) |
| Throughput calibration runs (batch / workers / resolution benchmarks) | 24 | 52 | 0.7 h |
| Validation and checkpoint selection | 262 jobs | — | 3.4 h |
| Walking-footage inference (3A / 3B on the iPhone recordings) | 25 jobs | — | 1.4 h |
| **All measured Model 3 GPU work** | | | **≈ 17.7 h** (training 12.1 h + calibration 0.7 h + evaluation and inference 4.9 h) |

**One line for the slide:**
- **What:** 38 Model 3 training runs (982 epochs, YOLOv8n at 320 / 640 / 960 px) on one RTX 5080.
- **How long:** 11.8 GPU hours of measured training, and about 18 GPU hours in all with calibration, 262 validation
  runs and walking-footage inference.
- **Against the deployed models:** the two deployed models account for 2.5 h of that.

**Whole project, recorded training only:**
- **Models 1 / 2:** 17 runs, about 13.7 h, on Lola's RTX 5060 Ti.
- **Model 3:** 38 runs, 11.8 h, on the RTX 5080.
- **Total:** **55 training runs, about 25.5 GPU hours.**
- **Basis:** both figures exclude calibration, evaluation and inference.
  - **Model 3 and the YOLO runs of Models 1 / 2:** the `results.csv` time column.
  - **Model 1 (segmentation):** timed in Lola's audit from log file times, which include data loading.

## By phase (measured training loop / job wall time)

| phase | dates | runs | epochs | training loop | job wall | note |
|---|---|---|---|---|---|---|
| 1 initial baselines (3A v1, 3B v1, smoke and resume tests) | 28–29 Nov | 6 | 185 | 68.9 min | ≥ 69.5 min | 5 of 6 runs predate the resource monitor: wall = loop time (lower bound) |
| 2 Phase 4 set-up (data-loading benchmarks, masked-loss smoke test, resume check) | 29 Nov | 6 | 19 | 6.2 min | 8.2 min | |
| 3 Phase 4 campaign E1–E7 | 29–30 Nov | 7 | 629 | 497.8 min | 500.1 min | |
| 4 throughput calibration (benchmark runs) | 1 Dec | 24 | 52 | 41.8 min | ≥ 41.8 min | 17 of 24 have no monitor record |
| 5 fine-tune feasibility (checkpoint recovery, weight tracker) | 1 Dec | 4 | 15 | 1.9 min | 3.4 min | |
| 6 fine-tune v1 (3A-C, 3A-X, one failed start) | 1 Dec | 3 | 40 | 38.3 min | 43.2 min | |
| 7 optimisation diagnostics D1–D4 | 1 Dec | 4 | 20 | 21.8 min | 24.6 min | |
| 8 Stage A (A0, A1 pilot, same-mask smoke tests) | 2 Dec | 4 | 29 | 25.2 min | 28.4 min | |
| 9 mosaic diagnostic (M-on, M-off) | 2 Dec | 2 | 10 | 10.3 min | 12.4 min | |
| 10 Stage C (B2, A1 to epoch 20) | 2 Dec | 2 | 35 | 35.7 min | 38.3 min | |
| **total, training runs (excluding 4)** | | **38** | **982** | **706.1 min = 11.8 h** | **≥ 728.2 min = 12.1 h** | |

## How the times were measured, and how double counting is avoided

**Training loop:** the `time` column of each run's `results.csv`.
- **What it is:** seconds since the training loop started, with each epoch's validation included.
- **Resumed sessions:** each restarts the clock, so the script sums the segments (A0, `resume_check`). An epoch
  appears in exactly one run.
- **Continuation runs:** D4, M-on / M-off and A1's epochs 6–20 hold only their own new epochs, in their own folders.
  They are counted once and are not repeats.
- **Not covered:** set-up, the label scan and the final validation fall outside this column.

**Job wall time:** the job's own monitor.
- `scripts/resource_monitor.py` CSV in `ele453-ped-assist`: first to last sample.
- `scripts/guarded_run.py` peaks `minutes` in `ele453-spatial`.
- **Coverage:** start-up and the final validation are included. Every session of a resumed run is summed: A0's pilot
  and resume; the four sessions of the interrupted checkpoint test.

**Training images:** the final label-scan count, i.e. train **list lines** (repeated images counted each time:
3B v2a is 2,761 images in 3,967 lines). For fine-tune runs it is the run manifest.

**Validation and inference jobs:** counted separately, from the same monitors (next section). Data preparation,
audits, CPU replays and the automatic-annotation teacher models are not Model 3 training and are not counted.

## Every training run

| # | run | phase | objective | arch, input | batch | train images (list lines) | epochs run / set | measured training loop | job wall time | status |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `3a_smoke` | initial baselines | 3A pipeline smoke test (3 epochs) | YOLOv8n (COCO), 640 | 32 | 10,684 | 3 / 3 | 2.1 min | no monitor | completed |
| 2 | `3a_resume_test` | initial baselines | 3A interrupt / resume test | YOLOv8n (from a checkpoint), 640 | 32 | 10,684 | 2 / 2 | 1.6 min | no monitor | completed |
| 3 | `3a_guidecane_v1` | initial baselines | 3A v1 baseline, GuideCaneOD, 12 classes | YOLOv8n (COCO), 640 | 32 | 10,684 | 100 / 100 | 52.4 min | no monitor | completed |
| 4 | `3b_smoke` | initial baselines | 3B pipeline smoke test (3 epochs) | YOLOv8n (COCO), 640 | 32 | 3,340 | 3 / 3 | 0.8 min | no monitor | completed |
| 5 | `3b_surface_damage_v1` | initial baselines | 3B v1, first attempt at batch 32 (crashed) | YOLOv8n (COCO), 640 | 32 | 3,340 | 5 / 100 | 1.1 min | no monitor | ended at epoch 5 of 100 without a stop record (crash or interruption) |
| 6 | `3b_surface_damage_v1b` | initial baselines | 3B v1 baseline, surface_damage, batch 16 | YOLOv8n (COCO), 640 | 16 | 3,340 | 72 / 100 | 11.0 min | 11.6 min | early stop (patience) |
| 7 | `env_bench_cache_none` | Phase 4 set-up | data-loading benchmark, no cache | YOLOv8n (COCO), 640 | 16 | 3,200 | 3 / 3 | 1.0 min | 1.3 min | completed |
| 8 | `env_bench_cache_ram` | Phase 4 set-up | data-loading benchmark, RAM cache | YOLOv8n (COCO), 640 | 16 | 3,200 | 3 / 3 | 1.0 min | 1.1 min | completed |
| 9 | `env_bench_cache_disk` | Phase 4 set-up | data-loading benchmark, disk cache | YOLOv8n (COCO), 640 | 16 | 3,200 | 3 / 3 | 1.1 min | 1.3 min | completed |
| 10 | `env_smoke_masked` | Phase 4 set-up | masked-loss smoke test | YOLOv8n (COCO), 640 | 16 | 1,600 | 2 / 2 | 0.6 min | 0.9 min | completed |
| 11 | `resume_check_ref` | Phase 4 set-up | resume check: uninterrupted reference | YOLOv8n (COCO), 640 | 16 | not in record | 4 / 4 | 0.9 min | 1.3 min | completed |
| 12 | `resume_check` | Phase 4 set-up | resume check: interrupted and resumed | YOLOv8n (from a checkpoint), 640 | 16 | 835 | 4 / 4 | 1.7 min | 2.2 min | completed; 2 sessions (interrupted and resumed) |
| 13 | `E1_3a_v2_mosaic` | Phase 4 campaign | E1: 3A v2, mosaic | YOLOv8n (COCO), 640 | 16 | 10,042 | 100 / 100 | 57.0 min | 57.4 min | completed |
| 14 | `E2_3a_v2_nomosaic` | Phase 4 campaign | E2: 3A v2, no mosaic | YOLOv8n (COCO), 640 | 16 | 10,042 | 100 / 100 | 55.5 min | 55.9 min | completed |
| 15 | `E3_3b_v2a` | Phase 4 campaign | E3: 3B v2a (deployed 3B) | YOLOv8n (COCO), 640 | 16 | 3,967 | 76 / 100 | 57.5 min | 57.6 min | early stop (patience) |
| 16 | `E4_3b_v2b` | Phase 4 campaign | E4: 3B v2b, + RDD2022 potholes | YOLOv8n (COCO), 640 | 16 | 6,649 | 72 / 100 | 61.0 min | 61.4 min | early stop (patience) |
| 17 | `E5_env_v2b_masked` | Phase 4 campaign | E5: one 13-class network for 3A + 3B, masked loss | YOLOv8n (COCO), 640 | 16 | 16,691 | 100 / 100 | 120.3 min | 120.8 min | completed |
| 18 | `E6_3a_v3_masked` | Phase 4 campaign | E6: 3A v3, + ROD / COCO, masked loss | YOLOv8n (COCO), 640 | 16 | 11,994 | 82 / 100 | 52.9 min | 53.2 min | early stop (patience) |
| 19 | `E7_3a_v2_mosaic_960` | Phase 4 campaign | E7: E1 at 960 px (deployed 3A) | YOLOv8n (COCO), 960 | 16 | 10,042 | 99 / 100 | 93.5 min | 93.7 min | early stop (patience) |
| 20 | `ckpt_test_ref` | fine-tune feasibility | checkpoint-recovery test: reference | YOLOv8n (from a checkpoint), 320 | 16 | 512 | 6 / 6 | 0.6 min | 0.8 min | completed |
| 21 | `ckpt_test_int` | fine-tune feasibility | checkpoint-recovery test: interrupted | YOLOv8n (from a checkpoint), 320 | 16 | 512 | 6 / 6 | 0.4 min | 1.2 min | completed; 4 sessions (interrupted and resumed) |
| 22 | `smoke_tracker_fresh` | fine-tune feasibility | weight-tracker smoke test, fresh start | YOLOv8n (from a checkpoint), 320 | 16 | 512 | 2 / 2 | 0.4 min | 0.7 min | completed |
| 23 | `smoke_tracker_continue` | fine-tune feasibility | weight-tracker smoke test, continuation | YOLOv8n (from a checkpoint), 960 | 16 | 512 | 1 / 100 (epochs 87–87) | 0.5 min | 0.7 min | stopped by design after 1 epochs (pilot / diagnostic); continuation from epoch 86 |
| 24 | `3a_c1_attempt1_failed` | fine-tune v1 | 3A-C first attempt (failed at start-up: memory cap) | YOLOv8n (from a checkpoint), 960 | 16 | 10,042 | 0 / 20 | — | 2.8 min | failed before epoch 1 |
| 25 | `3a_c1` | fine-tune v1 | 3A-C: E7 fine-tuned on corrected labels, control | YOLOv8n (from a checkpoint), 960 | 16 | 10,042 | 20 / 20 | 19.5 min | 20.3 min | completed |
| 26 | `3a_x1` | fine-tune v1 | 3A-X: E7 fine-tuned, + expanded data | YOLOv8n (from a checkpoint), 960 | 16 | 9,562 | 20 / 20 | 18.8 min | 20.1 min | completed |
| 27 | `d1_corrected_lr002` | optimisation diagnostics | D1: lr0 0.002 | YOLOv8n (from a checkpoint), 960 | 16 | 10,042 | 5 / 20 | 5.4 min | 6.9 min | stopped by design after 5 epochs (pilot / diagnostic) |
| 28 | `d2_corrected_lr0005` | optimisation diagnostics | D2: lr0 0.0005 | YOLOv8n (from a checkpoint), 960 | 16 | 10,042 | 5 / 20 | 5.4 min | 5.9 min | stopped by design after 5 epochs (pilot / diagnostic) |
| 29 | `d3_lr0005_ema13632` | optimisation diagnostics | D3: lr0 0.0005, EMA counter preset | YOLOv8n (from a checkpoint), 960 | 16 | 10,042 | 5 / 20 | 5.4 min | 5.9 min | stopped by design after 5 epochs (pilot / diagnostic) |
| 30 | `d4_continue_e7ep86` | optimisation diagnostics | D4: exact continuation of E7 from epoch 86 | YOLOv8n (from a checkpoint), 960 | 16 | 10,042 | 5 / 100 (epochs 87–91) | 5.6 min | 5.9 min | stopped by design after 5 epochs (pilot / diagnostic); continuation from epoch 86 |
| 31 | `smoke_same_mask_a0` | Stage A | same-mask mosaic smoke test, A0 view | YOLOv8n (from a checkpoint), 320 | 16 | 512 | 2 / 2 | 0.4 min | 0.7 min | completed |
| 32 | `smoke_same_mask_a1` | Stage A | same-mask mosaic smoke test, A1 view | YOLOv8n (from a checkpoint), 320 | 16 | 512 | 2 / 2 | 0.2 min | 0.7 min | completed |
| 33 | `stage_a_a0` | Stage A | A0: corrected-label control (pilot 5 epochs, resumed to 20) | YOLOv8n (from a checkpoint), 960 | 32 | 10,042 | 20 / 20 | 19.3 min | 21.0 min | completed; 2 sessions (interrupted and resumed) |
| 34 | `stage_a_a1` | Stage A | A1: + restored stone bollards (5-epoch pilot) | YOLOv8n (from a checkpoint), 960 | 32 | 10,042 | 5 / 20 | 5.2 min | 6.0 min | stopped by design after 5 epochs (pilot / diagnostic) |
| 35 | `diag_a0_mosaic_off` | mosaic diagnostic | M-off: A0 epochs 16-20, mosaic closed | YOLOv8n (from a checkpoint), 960 | 32 | 10,042 | 5 / 20 (epochs 16–20) | 5.1 min | 6.7 min | completed; continuation from epoch 15 |
| 36 | `diag_a0_mosaic_on` | mosaic diagnostic | M-on: A0 epochs 16-20, mosaic kept | YOLOv8n (from a checkpoint), 960 | 32 | 10,042 | 5 / 20 (epochs 16–20) | 5.2 min | 5.7 min | completed; continuation from epoch 15 |
| 37 | `stage_c_b2` | Stage C | B2: + 1,563 new WOTR images, 20 epochs from E7 | YOLOv8n (from a checkpoint), 960 | 32 | 11,605 | 20 / 20 | 21.4 min | 23.0 min | completed |
| 38 | `stage_c_a1` | Stage C | A1 continued, epochs 6-20, mosaic kept | YOLOv8n (from a checkpoint), 960 | 32 | 10,042 | 15 / 20 (epochs 6–20) | 14.3 min | 15.3 min | completed; continuation from epoch 5 |

**Throughput calibration runs:** 24 short benchmark runs (52 epochs, 41.8 min of training loop).
- **ped-assist:** 17 under `artifacts/runs/throughput/` (s1–s7: workers, batch, prefetch, pinning, mosaic, 960 px).
- **spatial:** 7 under `artifacts/runs/throughput_v2/` (960 px batch 16 / 24 / 32, confirmation, profiling).
- **Listing:** `compute_history.json` → `throughput_benchmark_runs`.

## Evaluation and other GPU jobs (not training)

| category | jobs | measured | note |
|---|---|---|---|
| Phase 4 / baseline validation and checkpoint selection (`ele453-ped-assist`, resource-monitor CSVs) | 14 | 82.2 min | E1–E7 validation, E3 / E4 selection, 3B and ProjectSidewalk evaluations, 960 px check |
| Fine-tune and Stage A–C validation (`val_3a.py`, 4 evaluation sets, EMA and raw) | 248 | 122.3 min | |
| Walking-footage inference (frozen E7 / E3 caches, A1 / B2 comparison) | 25 | 85.6 min | |
| Fine-tune configuration dry runs | 5 | 0.9 min | |
| Latency benchmarks (`bench_*`) | 5 | not recorded | monitor CSVs hold a single sample |

**Total measured:** about 4.9 h. The 3B and ProjectSidewalk evaluations of phase 1 are in the first row.

## Missing records: what is verified and what is a lower bound

**Verified:** the training-loop time of all 38 runs, from every run's own `results.csv`. It is complete for every run
folder on disk.

**Lower bounds:**
- **Job wall time of 5 phase 1 runs** (`3a_smoke`, `3a_resume_test`, `3a_guidecane_v1`, `3b_smoke`, the crashed 3B
  batch-32 attempt): they ran before the resource monitor existed, so wall time is counted as the loop time (57.9 min).
- **17 throughput runs:** no monitor record.
- **3A v1 baseline validation:** no monitor record.
- **5 latency benchmarks:** no duration recorded.

**Not recoverable:** a run whose folder was deleted. None is mentioned in the decision records.
- **What the records do mention:** the 3B CUDA out-of-memory crash (folder kept: `3b_surface_damage_v1`) and the first
  3A-C start-up failure (folder kept). Both are counted.

**Field gaps:**
- **E6:** the GPU line appears only in its UTF-16 log; it is read correctly here.
- **`resume_check_ref`:** shares its log with `resume_check`, so its own training-image count is not in its record.
