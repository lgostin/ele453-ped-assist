# Model 3 phase 4 training campaign: results (2026-11-29 / 30)

Pre-registered plan, thresholds and every amendment: [`PLAN.md`](PLAN.md). **Stopped at the final model selection
checkpoint**: no held-out test partition was evaluated, nothing was integrated into the runtime, the runtime weights
are unchanged, nothing was pushed or merged.

## 1. Summary and recommended Model 3 configuration

| subsystem | recommendation (by the pre-registered rules) | why |
|---|---|---|
| 3A obstacles | **E7**: yolov8n, `hazards_3a/yolo_v2`, mosaic on, **960 px**, `best.pt` (epoch 84) | $A$ = 0.409 vs 0.366 at 640 (E1) and 0.376 (3A v1); section 7 criterion met (thin classes +0.079 AP50, small objects +0.105 AP50 on the same objects); +1.1 ms GPU / +7 ms CPU per frame |
| 3B surface damage | **E4** `epoch30.pt`: `hazards_3b/yolo_v2` v2b (with RDD2022 potholes), 640 px | highest $B$ (0.5565; 3B v1 0.5015): clean-sidewalk activation 21 % → 0 %, RDD2022 region recall 0.23 → 0.48 |
| unified 3A + 3B | **not recommended** | no E5 checkpoint passes the minimums (3A 0.012 below its reference, fire_hydrant −0.042); it would halve latency |

Decision for you at this checkpoint: E4 `epoch30` trades IndianFootpath **high-severity recall** (0.815 → 0.741,
2 of 27 regions) and **area precision** (0.307 → 0.264) for the gains above. E3 `epoch70` ($B$ = 0.5524, trained
without RDD2022) keeps v1's high-severity recall and area precision but finds only 9 % of RDD2022 regions. The rule
picks E4; the difference in $B$ (0.004) is below the checkpoint-to-checkpoint noise (section 7).

**Final selection (2026-11-30, after this report):** 3B = E3 `epoch70` by an explicit application-driven departure
from the rule (PLAN amendment 7), E4 `epoch30` kept as the alternative, E1 at 640 kept as the lower-compute 3A
alternative. Frozen manifest and held-out test results: [`../phase4_final/`](../phase4_final/README.md).

## 2. Experiments

All runs: yolov8n from COCO weights (`artifacts/weights/pretrained/yolov8n.pt`), seed 42, batch 16, 4 workers, no
image cache, ≤ 100 epochs, `save_period` 5, AMP, default augmentation, one GPU job at a time through
`scripts/resource_monitor.py --suspend`. Optimizers were pinned to what `auto` chose for v1 (MuSGD lr0 0.01 for 3A and
unified runs, AdamW lr0 0.002 for 3B runs, momentum 0.9). Mosaic, MixUp and CutMix are off for every run that mixes
datasets with different label sets.

| run | data (train images, list lines incl. repeats) | variable | loss | patience | epochs run / best | training time | outcome |
|---|---|---|---|---|---|---|---|
| E1 | 3A v2 (10,042) | mosaic 1.0 | plain | 15 | 100 / 85 | 57 min | $A$ 0.3665 (v1 0.3764) |
| E2 | 3A v2 (10,042) | mosaic 0 | plain | 15 | 100 / 88 | 56 min | $A$ 0.3414; E1 − E2 = 0.025 > 0.02 → same-source mosaic is worth building |
| E3 | 3B v2a (2,761; 3,967) | no RDD2022 | plain | 30 | 76 / 46 | 58 min | selected `epoch70`, $B$ 0.5524 |
| E4 | 3B v2b (5,443; 6,649) | + RDD2022 potholes | plain | 30 | 72 / 42 | 62 min | selected `epoch30`, $B$ 0.5565 → E5 uses v2b |
| E5 | environment v1, 13 classes (15,485; 16,691) | one network for 3A + 3B | masked | 30 | 100 / 99 | 121 min | no candidate passes section 5 |
| E6 | 3A v3 (11,994: + ROD 755, COCO 1,197) | + dog / hydrant / ROD data | masked | 15 | 82 / 67 | 54 min | $A$ 0.3435; misses its criterion (dog AP50 0.528 < 0.701, hydrant 0.578 < 0.625) |
| E7 | 3A v2 (10,042) | E1 at 960 px | plain | 15 | 99 / 84 | 94 min | $A$ 0.4093; 960 recommended |

Abort checks at epoch 30 (fitness ≥ 80 % of the reference run at epoch 30): E2 90 % of E1, E3 94 % of 3B v1,
E4 100 % of E3, E5 100 % of E2, E6 101 % of E2, E7 113 % of E1. No NaN in any run. Checkpoint selection and
evaluations took another ≈ 1.5 GPU hours; the campaign used ≈ 9.5 GPU hours in all.

Dataset versions (all under `<data root>/prepared/`, built by `data/preparation/prepare_hazards_v2.py` and
`prepare_hazards_v3.py`; v1 sets unchanged):

| view | train sources | val used for selection |
|---|---|---|
| `hazards_3a/yolo_v2` | GuideCaneOD 10,042 (642 leak-group images removed) | GuideCaneOD val 2,259 |
| `hazards_3a/yolo_v3` | v2 + ROD 755 (established-licence stems: Dustbin 144, Fire hydrant 255, Stairs 159, Traffic Cone 197) + COCO 2017 1,197 (CC BY / BY-SA / no known restriction; 384 COCO images identical to GuideCaneOD images left out) | same |
| `hazards_3b/yolo_v2` v2a | HRP4K 2,158, IndianFootpath 1,182 (×3), WalkScapes 627 verified clean (×3) | IndianFootpath 81, HRP4K 851, RDD2022 336, WalkScapes clean 143 |
| `hazards_3b/yolo_v2` v2b | v2a + RDD2022 official potholes 2,682 | same |
| `environment/yolo_v1` | 3A v2 + 3B v2b, 13 classes, masked per source | 3A val + 3B val as above |

## 3. Selection methodology (fixed before training, PLAN section 5)

- 3A: $A$ = mAP50-95 over the 12 classes on GuideCaneOD val; dedicated runs use Ultralytics `best.pt`.
- 3B: $B = \tfrac14\left[\overline{\text{mAP50}} + \overline{\text{region recall}} + \overline{\text{area precision}} + (1 - f)\right]$,
  where each bar is the mean over IndianFootpath and HRP4K val, and $f$ is the share of the 143 verified clean
  WalkScapes frames with any detection. Dedicated 3B runs: the candidate with the highest $B$ among
  `epoch{30,40,…}`, `best`, `last`.
- Unified: a candidate must pass every minimum (3A overall, primary and other classes; 3B region recall,
  high severity, clean sidewalks, box size); among those, maximise $S = \min(A/A^\star, B/B^\star)$, where
  $A^\star$ (E2, 0.3414) and $B^\star$ (E4 `epoch30`, 0.5565) are the dedicated models trained with the same
  augmentation regime. The min keeps the large obstacle val set from outweighing the 3B sets.
- None of these was changed after results existed. Amendment 6 (written before E7 had any result) fixes the size
  buckets of the 960 comparison at 640 input pixels, so E7 and E1 are compared on the same 8,857 small objects.

## 4. 3A results (GuideCaneOD val, 2,259 images; `val_3a.py`, conf 0.001 for AP)

| | 3A v1 | E1 | E2 | E5 `epoch95` | E6 | **E7 (960)** |
|---|---|---|---|---|---|---|
| mAP50 | 0.628 | 0.601 | 0.571 | 0.557 | 0.564 | **0.665** |
| mAP50-95 ($A$) | 0.376 | 0.367 | 0.341 | 0.330 | 0.344 | **0.409** |
| precision / recall | 0.720 / 0.572 | 0.717 / 0.552 | 0.703 / 0.523 | 0.702 / 0.520 | 0.680 / 0.523 | 0.752 / 0.610 |
| person AP50 / AP50-95 | 0.673 / 0.403 | 0.660 / 0.394 | 0.631 / 0.375 | 0.622 / 0.370 | 0.640 / 0.386 | 0.726 / 0.447 |
| two_wheeler | 0.569 / 0.305 | 0.534 / 0.288 | 0.504 / 0.256 | 0.489 / 0.247 | 0.491 / 0.254 | 0.637 / 0.355 |
| vehicle | 0.712 / 0.460 | 0.702 / 0.458 | 0.682 / 0.443 | 0.679 / 0.437 | 0.680 / 0.439 | 0.757 / 0.508 |
| dog | 0.559 / 0.392 | 0.520 / 0.357 | 0.458 / 0.310 | 0.420 / 0.279 | 0.528 / 0.374 | 0.569 / 0.350 |
| pole | 0.610 / 0.351 | 0.592 / 0.334 | 0.515 / 0.288 | 0.504 / 0.281 | 0.478 / 0.266 | 0.630 / 0.366 |
| bollard | 0.716 / 0.399 | 0.733 / 0.402 | 0.743 / 0.388 | 0.704 / 0.361 | 0.674 / 0.372 | 0.822 / 0.465 |
| cone_barrel | 0.687 / 0.385 | 0.682 / 0.382 | 0.667 / 0.374 | 0.653 / 0.364 | 0.657 / 0.369 | 0.792 / 0.473 |
| barrier | 0.603 / 0.348 | 0.578 / 0.343 | 0.566 / 0.336 | 0.522 / 0.305 | 0.527 / 0.315 | 0.613 / 0.369 |
| stairs | 0.560 / 0.290 | 0.434 / 0.281 | 0.406 / 0.259 | 0.439 / 0.278 | 0.406 / 0.262 | 0.455 / 0.287 |
| trash_bin | 0.604 / 0.427 | 0.588 / 0.415 | 0.539 / 0.365 | 0.537 / 0.365 | 0.534 / 0.378 | 0.656 / 0.469 |
| fire_hydrant | 0.625 / 0.430 | 0.584 / 0.419 | 0.573 / 0.414 | 0.543 / 0.373 | 0.578 / 0.411 | 0.677 / 0.471 |
| tree | 0.619 / 0.326 | 0.607 / 0.325 | 0.560 / 0.289 | 0.563 / 0.296 | 0.572 / 0.297 | 0.650 / 0.350 |
| small AP50 / recall@0.25 | 0.458 / 0.535 | 0.437 / 0.519 | 0.409 / 0.478 | 0.387 / 0.464 | 0.391 / 0.452 | 0.542 / 0.626 |
| medium | 0.704 / 0.770 | 0.672 / 0.761 | 0.644 / 0.739 | 0.622 / 0.729 | 0.652 / 0.740 | 0.712 / 0.781 |
| large | 0.848 / 0.855 | 0.838 / 0.860 | 0.809 / 0.843 | 0.819 / 0.843 | 0.815 / 0.848 | 0.847 / 0.863 |

Size buckets: area in 640 input pixels, small < 32², large > 96² (8,857 / 6,517 / 2,012 boxes); E7 in its own 960
buckets: small AP50 0.501 on 5,496 boxes. Observations:

- At 640, nothing beats 3A v1 (trained at batch 32 on v1 data, whose val score is slightly optimistic because of the
  PTL near-duplicates v2 removed). Only 960 px does, for every class except dog AP50-95.
- Dog and fire hydrant (the two rare classes): COCO + ROD data (E6) recovers dog AP50-95 (+0.065 over E2) but not
  hydrant; neither reaches the COCO yolov8n dog AP50 of 0.701. 960 px helps hydrant (0.677 AP50, above v1's 0.625)
  but not dog localisation.
- Without mosaic (E2), every class drops; the masked unified model E5 lands 0.012 below E2, so most of E5's 3A deficit
  against E1 is the missing mosaic, not the 3B data.

## 5. 3B results (`eval_3b.py --view v2`, conf 0.25; same partitions as the Phase 3 baseline)

| metric | 3B v1 | E3 `epoch70` | **E4 `epoch30`** | E5 `epoch55` | E5 `epoch95` |
|---|---|---|---|---|---|
| $B$ | 0.502 | 0.552 | **0.557** | 0.562 | 0.553 |
| IF mAP50 | 0.370 | 0.307 | 0.301 | 0.347 | 0.365 |
| IF region recall | 0.679 | 0.661 | 0.696 | 0.777 | 0.705 |
| IF high-severity region recall (27 regions) | 0.815 | 0.815 | 0.741 | 0.815 | 0.741 |
| IF area precision | 0.307 | 0.307 | 0.264 | 0.326 | 0.347 |
| IF predicted area share (labelled damage: 0.136) | 0.346 | 0.340 | 0.404 | 0.344 | 0.305 |
| IF found-region size ratio, median (pred / label) | 1.17 | 1.48 | 1.39 | 1.22 | 1.18 |
| IF false alarms per image | 0.75 | 0.59 | 0.73 | 0.59 | 0.52 |
| HRP4K mAP50 / region recall | 0.321 / 0.387 | 0.336 / 0.343 | 0.315 / 0.343 | 0.269 / 0.281 | 0.275 / 0.282 |
| HRP4K area precision | 0.367 | 0.493 | 0.532 | 0.548 | 0.451 |
| HRP4K undamaged images with a detection | 0.120 | 0.070 | 0.073 | 0.060 | 0.063 |
| RDD2022 mAP50 / region recall | 0.059 / 0.225 | 0.047 / 0.092 | 0.520 / 0.477 | 0.542 / 0.584 | 0.574 / 0.598 |
| WalkScapes clean frames with a detection ($f$) | **0.210** | 0.014 | **0.000** | 0.028 | 0.000 |

- **Clean-sidewalk activation is solved** by the verified WalkScapes negatives: 21 % → 0–1.4 % (both v2a and v2b).
- **Excessive area is not solved**: E4 predicts 0.404 of the IndianFootpath image area as damage where 0.136 is
  labelled (v1 0.346). IndianFootpath's boxes are coarse, so area precision has a low ceiling; this needs a label or
  output-format change (e.g. masks), not more of the same training.
- HRP4K region recall drops from v1 (0.387 → 0.343) while its precision rises: the new models are more conservative.

## 6. Unified versus separate

Accuracy: E5's 3B side equals or beats the dedicated E4 ($B/B^\star$ 0.99–1.01; better area precision and RDD2022
recall), but its 3A side misses the pre-registered minimum by 0.012 $A$ (fire_hydrant −0.042, dog −0.031 AP50-95
against E2). The unified model is therefore not recommended (PLAN section 5, last line).

Latency (`models/hazards/experiments/benchmark.py`, batch 1, 20 warm-up frames, 200 GuideCaneOD val frames decoded
into RAM first, native resolution: median long side 1,280 px, 500–4,000 px; CPU: 50 frames; Ryzen 9 9950X3D /
RTX 5080; pre-processing, inference and NMS included; files in `latency/`):

| pipeline | GPU mean / p95 ms | CPU mean / p95 ms |
|---|---|---|
| 3A E1 @640 | 5.42 / 6.45 | 10.36 / 12.12 |
| 3A E1 @960 | 6.53 / 7.80 | 17.74 / 24.52 |
| 3A E7 @960 | 6.51 / 7.87 | 17.36 / 23.69 |
| 3B E4 @640 | 4.83 / 5.54 | 10.07 / 13.53 |
| separate 3A E1 + 3B E4 @640 | 9.96 / 11.57 | 20.33 / 24.02 |
| unified E5 @640 (one pass) | 5.22 / 5.82 | 10.64 / 13.25 |
| recommended: E7 @960 + E4 @640 (sum of the rows above) | ≈ 11.3 | ≈ 27.4 |

GPU inference itself is ≈ 4 ms at both sizes (batch 1 is launch-bound); the 960 cost is mostly pre-processing.
On the CPU, 960 costs +7 ms. The unified model would save one full pass (≈ 4.7 ms GPU, ≈ 9.7 ms CPU).

## 7. Resources

| run | peak VRAM (MB, whole GPU) | peak RAM % | job RAM (GB) | pagefile % |
|---|---|---|---|---|
| E1 | 4,221 | 31.5 | 15.0 | 1.2 |
| E2 | 4,196 | 30.2 | 15.0 | 1.1 |
| E3 | 3,895 | 28.4 | 13.6 | 1.1 |
| E4 | 3,920 | 28.3 | 13.8 | 1.1 |
| E5 | 4,421 | 30.8 | 15.4 | 1.1 |
| E6 | 4,119 | 30.7 | 15.1 | 1.0 |
| E7 (960) | 7,888 | 38.2 | 22.0 | 1.0 |

No job was suspended; paging bursts above 5,000 pages/s lasted at most two 10-s samples (E5: 20 s at 20:30) with the
pagefile at 1 %. No leftover processes after any job (the two PIDs the monitor listed after E5's selection had
exited seconds later). One launch failed before reaching the GPU (relative interpreter path under Git Bash) and was
rerun with an absolute path; the first latency run was stopped to apply the planned 20 warm-up frames, its orphaned
launcher processes were ended, and the run repeated from scratch.

## 8. Limitations

- One seed per configuration: differences below ≈ 0.01 $A$ or ≈ 0.01–0.02 $B$ are within checkpoint-to-checkpoint
  noise (see the selection CSVs).
- The 3B val sets are small (IndianFootpath 81 images, 27 high-severity regions: one region = 0.037 recall).
- Pre-training contamination: 25 GuideCaneOD val images were COCO train2017 images (PLAN amendment 1); this affects all
  candidates alike.
- E5 and E6 had to run without mosaic (masked loss), so they are compared with E2, not E1. Same-source mosaic
  (justified by E1 − E2 = 0.025) would let a unified model keep mosaic; it was not built in this campaign.
- E7 changes only the input size; batch and epochs are unchanged, so 960 also saw more pixels per step.
- Latency is batch-1 desktop latency, not the deployment device's.

## 9. Files, tests and commits

Per run: `args.yaml`, `run_info.json`, `results.csv`, `results.png` (training curves), `resources_train.json`,
`weights_sha256.txt` (best, last and selected checkpoints), `metrics_val_3a.json` (3A runs) and `selection/` (3B and
unified runs). Weights stay in `artifacts/runs/hazards/<run>/weights/` (git-ignored). `python -m pytest -q`: 55 passed.
Commits on `feat/hazards-foundation` (local, not pushed): f4eab00, 27708c2, 5f6c420, 8739478, 97ffedd, 48891c5,
6b16bf8, d96fe7e and the commit adding this report.
