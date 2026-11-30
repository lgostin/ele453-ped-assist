# Model 3 Phase 4 training campaign: pre-registered plan

Written 2026-11-29 **before any campaign run started**, and committed first so it cannot be adjusted afterwards.
Approval: Phase 4 campaign approval of 2026-11-29 (E1–E5, E6 with the approved ROD / COCO sources, E7 if its
prerequisites hold). Proposal: `results/hazards/phase4_proposal/README.md`. Test splits stay closed.

## 1. Prerequisites (done before this plan)

| check | result | evidence |
|---|---|---|
| Masking gradient tests re-run | 6 / 6 pass | `tests/models/test_masked_loss.py` |
| Real interrupted + resumed masked run (unified view, 5 % of the list, 4 epochs, interrupted after epoch 2 by an exception right after the checkpoint was written, resumed with `train_3a.py`'s own `with_masks` + `train(resume=True)`) | resumes at epoch 3; masked loss attached and applied in the first batch; optimizer state, learning rates, EMA weights, EMA update count and best fitness equal the checkpoint exactly; `best.pt` and `last.pt` load and predict as a plain `DetectionModel` in an isolated `python -I` interpreter with no criterion stored | `resume_check/resume_check.json` |
| Same run without interruption | epochs 1–2 bit-identical to the interrupted run; epochs 3–4 differ slightly (mAP50 0.334 vs 0.332 at epoch 4) because the data-order RNG is not stored in checkpoints | `resume_check/results_*.csv` |

## 2. Settings shared by every run

YOLOv8n from COCO `yolov8n.pt` (sha256 `f59b3d83…`), Ultralytics 8.4.220, torch 2.11.0+cu128, seed 42,
`deterministic=True`, AMP, batch 16 (8 only if GPU memory would exceed 12 GB), 4 workers, **no image cache**,
epochs ≤ 100, `save_period=5`, default augmentation (HSV, translate 0.1, scale 0.5, fliplr 0.5, erasing 0.4),
`close_mosaic=10` when mosaic is on, nominal batch 64 (gradient accumulation 4), weight decay 0.0005, warm-up 3 epochs.
Every run goes through `scripts/resource_monitor.py --suspend`, one at a time.

**Optimizer fixed explicitly.** `optimizer=auto` picks MuSGD (lr 0.01) above 10,000 iterations and AdamW
(lr 0.002 / (4 + nc) × 5) below, so it would silently change between E3 (≈ 6,200 iterations) and E4 (≈ 10,400). Pinned
to what auto chose for the v1 baselines: **3A and unified runs: MuSGD, lr0 0.01, momentum 0.9**; **3B runs: AdamW,
lr0 0.002, momentum 0.9**; bias warm-up from 0 in both, as auto does.

Differences to the v1 baselines that are not the experiment variable: batch 16 instead of 32 (3A v1; same nominal
batch 64 through accumulation, only BatchNorm statistics differ), 4 workers and no cache instead of RAM cache (no
effect on the optimisation). Single seed: run-to-run noise is not measured, so differences below about 0.01 mAP50-95
(3A) or 0.03 region recall (3B) are not treated as evidence.

## 3. Experiments

| # | data (prepared view) | train images (listings) | changes vs its reference | loss | mosaic | patience | reference |
|---|---|---|---|---|---|---|---|
| E1 | `hazards_3a/yolo_v2/data.yaml` | 10,042 | v1 data minus 642 leak-linked images | plain | 1.0 | 15 | 3A v1 |
| E2 | same | 10,042 | mosaic off | plain (= masked: one source, all classes exhaustive) | 0 | 15 | E1 |
| E3 | `hazards_3b/yolo_v2/data_v2a.yaml` | 2,761 (3,967) | + 209 verified WalkScapes negatives (×3) | plain | 1.0 | 30 | 3B v1 |
| E4 | `hazards_3b/yolo_v2/data_v2b.yaml` | 5,443 (6,649) | + 2,682 RDD2022 D40 pothole images | plain | 1.0 | 30 | E3 |
| E5 | `environment/yolo_v1` (13 classes), 3B part as chosen in section 5 | 15,485 (16,691) with RDD, 12,803 (14,009) without | one network for 3A + 3B | **masked** | 0 | 30 | E2 + chosen 3B model |
| E6 | `hazards_3a/yolo_v3` (new, section 6) | 10,042 + ROD + COCO | + ROD established-licence photos + COCO permissive dog / hydrant | **masked** | 0 | 15 | E2 |
| E7 | the configuration chosen in section 7, at **960 px** | same | input size only | as base | as base | as base | its 640 counterpart |

Patience 30 for E5: Ultralytics stops on GuideCaneOD val fitness alone, so the 3B part gets more room to converge.
**Abort rule** (no run continues only to reach 100 epochs): stop and preserve the run if losses become NaN / inf,
or if at epoch 30 its val fitness is below 80 % of its reference run at epoch 30. Ultralytics early stopping applies otherwise.

## 4. Metrics (validation partitions only; identical images and settings for every candidate and baseline)

**3A, GuideCaneOD val (2,259 images, the v1 partition)**, `val_3a.py`, conf 0.001, NMS IoU 0.7:
$A$ = mAP50-95 over the 12 obstacle classes; per class AP50, AP50-95, precision, recall; person, vehicle and
two-wheeler separately; rare classes (dog, fire_hydrant, stairs: the fewest training boxes); AP50 and recall at
conf 0.25 by object size in input pixels (`size_ap.py`: small < 32², medium, large > 96²).

**3B, v2 validation partition**, `eval_3b.py`, conf 0.25: per source (IndianFootpath 81, HRP4K 851, RDD2022 336
supplementary, WalkScapes verified sidewalks 143) precision, recall, mAP50, mAP50-95, region recall, high-severity
region recall (IndianFootpath), predicted area share vs damage area share, area precision, best IoU and size ratio of
found regions, false alarms per damaged image, share of clean sidewalk images with a detection.

$$B = \tfrac14\left[\bar m + \bar r + \bar p + (1 - f)\right]$$

$\bar m$, $\bar r$, $\bar p$ = mean over IndianFootpath and HRP4K of mAP50, region recall and area precision (each
source weighs the same, whatever its size); $f$ = share of verified WalkScapes sidewalk images with a detection.
RDD2022 is reported, not used for selection (supplementary road imagery).

## 5. Checkpoint selection

**Dedicated 3A runs (E1, E2, E6, 3A-only E7):** Ultralytics `best.pt` (fitness = mAP50-95 on GuideCaneOD val),
the rule of 3A v1.

**Dedicated 3B runs (E3, E4):** the candidate with the highest $B$ among `epoch{30,40,50,…}.pt`, `best.pt`, `last.pt`.

**3B data for E5:** v2b (with RDD2022) if $B_{E4} \ge B_{E3}$ and $f_{E4} \le f_{E3} + 0.02$; otherwise v2a.
The reference 3B model $B^\star$ is the selected checkpoint of that run; $A^\star$ = E2's selected checkpoint.

**Unified run (E5, and E7 if unified):** candidates `epoch{30,35,40,…}.pt`, `best.pt`, `last.pt`. A candidate is
acceptable only if it passes **every** minimum below; among acceptable candidates the selected one maximises

$$S = \min\left(\frac{A}{A^\star},\ \frac{B}{B^\star}\right),$$

the performance of the weaker subsystem relative to its own dedicated model, so the 2,259-image obstacle val set
cannot outweigh the 3B sets (ties within 0.002: higher $\tfrac12(A/A^\star + B/B^\star)$). Also kept: the best-$A$ and
the best-$B$ candidates.

Minimum acceptable performance (relative to the dedicated models, and absolute against the deployed v1 models):

| subsystem | minimum |
|---|---|
| 3A overall | $A \ge A^\star - 0.01$ and $A \ge 0.355$ (3A v1 0.376 − 0.02; v1's own val score is slightly optimistic, section 3 of the proposal) |
| 3A primary classes | person, vehicle, two_wheeler AP50-95 each ≥ E2 − 0.015 |
| 3A other classes | no class AP50-95 below E2 − 0.04 (rare-class noise allowance) |
| 3B region recall | IndianFootpath and HRP4K each ≥ reference − 0.05; IndianFootpath ≥ 0.63 (v1 0.679 − 0.05) |
| 3B high severity | IndianFootpath high-severity region recall ≥ reference − 2/27 (2 of the 27 regions) |
| 3B clean sidewalks | $f \le f^\star + 0.03$ and $f \le 0.21$ (v1) |
| 3B box size | IndianFootpath area precision ≥ reference − 0.05 and ≥ 0.307 (v1); predicted area share ≤ reference + 0.05 |

If no candidate passes, the unified model is not recommended and the separate 3A + 3B models remain the
recommendation.

## 6. E6 data: `hazards_3a/yolo_v3` (new version; v2 unchanged)

3A v2 training images + ROD established-licence photos (fire hydrant 255; field `IMG_####` dustbin, traffic cone;
CC BY stairs; one image per Roboflow source photo) + COCO 2017 dog / fire hydrant images with CC BY, CC BY-SA or
no-known-restriction licences (1,581 images, `datasets/COCO2017_dog_hydrant/`). Exhaustive classes: GuideCaneOD all
12; COCO person, two_wheeler, vehicle, dog, fire_hydrant; ROD none (its boxes still train their own class). Same
leakage rule as v2 (global groups, one-hop PTL edges); COCO images are pHash-compared (≤ 6) with every audited image
first. Val / test unchanged (GuideCaneOD).

## 7. E7 configuration (decided by rule, after E1–E6)

If a unified E5 candidate passes section 5, E7 = E5's configuration at 960 px and is selected with the same rule
(references: E5's selected checkpoint for the gates' "reference", plus the dedicated models). Otherwise E7 = the
dedicated 3A configuration with the highest $A$ among E1, E2 and E6 (E6 only if it meets its own criterion below), at
960 px. **960 is recommended only if** mean AP50 of {pole, bollard, cone_barrel} and small-object AP50 each gain
≥ 0.03 over the 640 counterpart, with every section-5 minimum still met for a unified model. Its latency is reported
either way.

## 8. Success criteria per experiment (from the proposal, unchanged)

| # | criterion |
|---|---|
| E1 | honest baseline; reported against v1 on the same val |
| E2 | E1 − E2 in $A$ > 0.02 would justify building same-source mosaic later |
| E3 | $f$ 0.21 → ≤ 0.10; IndianFootpath region recall ≥ 0.629; IndianFootpath area precision ≥ 0.31 |
| E4 | IndianFootpath high-severity region recall above E3; $f$ not above E3 + 0.02 |
| E5 | per 3A class ΔAP50-95 ≥ −0.01 vs E2; region recall within −0.05 and false alarms not worse than the 3B reference; one pass instead of two |
| E6 | dog AP50 ≥ 0.701 (COCO yolov8n on the same val) and fire_hydrant AP50 ≥ 0.625 (3A v1); person, vehicle, two_wheeler AP50-95 within −0.01 of E2 |
| E7 | section 7 |

## 9. Latency (after selection)

`models/hazards/experiments/latency.py`: batch 1, images decoded into RAM first, 20 warm-up frames, 200 timed frames
(GuideCaneOD val + 3B val), RTX 5080 and CPU; mean and p95 of pre-processing, inference, post-processing and end to
end, at 640 (and 960 if E7 runs). Separate = 3A then 3B on the same frame; unified = one pass.

## 10. Amendments (logged as they happen; none changes a metric, threshold or selection rule)

1. 2026-11-29, before E6 data preparation: GuideCaneOD contains COCO photos. Of the 1,581 downloaded COCO images, 384
   are perceptually identical (pHash distance 0, or 2 after re-encoding) to GuideCaneOD images
   (`data/manifests/prepared/hazards_v3/coco_guidecane_duplicates.csv`). All 384 are left out of `hazards_3a/yolo_v3`
   (eval links, and the training copies already carry GuideCaneOD's 12-class labels): 1,197 COCO images remain.
   Pre-training contamination, kept apart from general COCO overlap (the COCO yolov8n weights were trained on
   train2017; val2017 was only used to validate them):

   | COCO split of the matched image | GuideCaneOD train | GuideCaneOD val | GuideCaneOD test |
   |---|---|---|---|
   | train2017 (**seen in pre-training**) | 328 | **25** | **30** |
   | val2017 (general overlap, not trained on) | 1 | 0 | 0 |

   Confirmed: 25 GuideCaneOD val and 30 test images were COCO pre-training images, so every COCO-initialised model
   here, 3A v1 and the frozen COCO yolov8n comparison have seen them (with COCO's labels for the shared classes).
   These are lower bounds: only the 1,581 downloaded dog / hydrant images were compared (1.3 % of train2017); the
   rest of COCO was not, and is not downloaded. Effect on comparisons: it applies to every candidate alike (same
   initialisation), but favours the frozen COCO model in dog / hydrant comparisons on those images.
2. Latency tooling: `models/hazards/experiments/benchmark.py` (Phase 3's script, extended to several models per frame
   and stage p95) instead of a new `latency.py`. Frames: 200 GuideCaneOD val images at their native resolution
   (median long side 1,280 px, up to 5,368 px); the 4–6K 3B source photos are not realistic camera frames and would
   inflate pre-processing.
3. Execution order (2026-11-29, during E1): E2, E3, E4 run back to back; then the E3 / E4 checkpoint evaluation
   (section 5), which fixes E5's 3B data and $B^\star$ by rule; then E5, then E6, then E7. E5 is not skipped:
   its configuration is the only one that depends on evaluated results, so it starts once they exist.
4. Outcome of the E3 / E4 evaluation (2026-11-29, recorded before E5 starts; no rule changed). Selected by max $B$:
   E3 `epoch70.pt` ($B$ = 0.5524, $f$ = 0.014), E4 `epoch30.pt` ($B$ = 0.5565, $f$ = 0.0). The section 5 rule gives
   **v2b** ($B_{E4} \ge B_{E3}$ and $f_{E4} \le f_{E3} + 0.02$): E5 trains on `environment/yolo_v1` unchanged, and
   $B^\star$ = E4 `epoch30.pt`. $A^\star$ = E2 `best.pt` (epoch 88), $A$ = 0.3414 with `val_3a.py`. Two pre-registered
   absolute floors are already missed by these references themselves ($A^\star$ < 0.355; E4's IF area precision
   0.264 < 0.307), so a unified candidate must beat its own references there to pass. The E3 / E4 gap in $B$ (0.004)
   is smaller than the spread between neighbouring checkpoints of one run (about 0.01–0.02).
5. Outcome of E5 / E6 and the E7 choice (2026-11-29, recorded before E7 starts; no rule changed). **E5: no candidate
   passes section 5** (`selected: null`). Every candidate fails "3A overall" (best $A$ = 0.3296 at `epoch95.pt`, below
   both $A^\star - 0.01$ = 0.3314 and 0.355) and "3A other classes" (fire_hydrant AP50-95 0.042–0.048 below E2;
   dog 0.031–0.050 below); the primary classes pass from `epoch55.pt` on, and the 3B side matches the dedicated E4
   reference ($B / B^\star$ 0.99–1.01, all 3B gates passed by `epoch65`–`epoch85`). **E6 misses its section 8
   criterion**: dog AP50 0.528 (needs 0.701) and fire_hydrant AP50 0.578 (needs 0.625); its $A$ = 0.3435. So by
   section 7, **E7 = E1's configuration (highest $A$, 0.3665) at 960 px**, batch 16, abort reference E1 at epoch 30.
6. Size buckets for the 960 comparison (2026-11-29, written during E7 epoch 1, before any E7 result). Section 7's
   "small-object AP50" compares E7 with its 640 counterpart on **the same objects**: buckets are defined in 640 input
   pixels for both (`val_3a.py` now also writes `by_size_at_640` when `--imgsz` ≠ 640). Buckets in 960 input pixels
   would move every object up by a factor 2.25 in area and compare different sets; they are reported alongside.
7. **Final selection: application-driven departure from the section 5 rule** (2026-11-30, user decision, recorded
   and committed before any test partition was opened). Frozen selection: 3A **E7** `best.pt` at 960 px (by rule),
   lower-compute 3A alternative **E1** `best.pt` at 640 px, 3B **E3 `epoch70.pt`**, alternative 3B **E4
   `epoch30.pt`**; unified E5 not selected for deployment. The section 5 rule selects E4 `epoch30` ($B$ = 0.5565
   vs 0.5524); that outcome (amendment 4) and every result stay as recorded. E3 is chosen instead because, for a
   pedestrian, IndianFootpath high-severity region recall (E3 0.815 vs E4 0.741 on val) and localisation precision
   (IF area precision 0.307 vs 0.264) matter more than vehicle-perspective road pothole detection (RDD2022 region
   recall 0.092 vs 0.477); the $B$ gap is below checkpoint-to-checkpoint noise. This is a judgement on the
   application, not a result of the composite criterion. Weights, checksums, preprocessing, thresholds, partitions
   and commands for the held-out evaluation are frozen in `../phase4_final/frozen_manifest.yaml`; leakage-reduced
   test subsets are defined by `models/hazards/experiments/test_leakage.py` (`../phase4_final/leakage/`).
