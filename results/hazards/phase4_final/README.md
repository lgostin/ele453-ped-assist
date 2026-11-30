# Model 3 final selection and held-out evaluation (2026-11-30)

Selection frozen and committed (`996fa09`) before any test partition was opened: weights, checksums, preprocessing,
thresholds, partitions and commands in [`frozen_manifest.yaml`](frozen_manifest.yaml); rationale in
[`../phase4_campaign/PLAN.md`](../phase4_campaign/PLAN.md) amendment 7. Nothing was tuned, reselected or retrained
after the test results. Integrated system evaluation is not part of this (pending team agreement). Deployment
handoff: [`docs/decisions/2026-11-30-model3-deployment-handoff.md`](../../../docs/decisions/2026-11-30-model3-deployment-handoff.md).

| subsystem | selected | alternative | baselines evaluated alongside |
|---|---|---|---|
| 3A obstacles | E7 `best.pt`, 960 px | E1 `best.pt`, 640 px (lower compute) | 3A v1 (640), frozen COCO yolov8n (5 shared classes, 640 and 960) |
| 3B surface damage | E3 `epoch70` (application-driven, amendment 7) | E4 `epoch30` (the composite rule's choice) | 3B v1 |

The unified E5 model is not selected for deployment and was not evaluated on test.

## 1. Summary

- **3A E7 is the best obstacle model on test**: mAP50-95 0.425 vs 0.401 (3A v1) and 0.375 (E1), on the full and on
  the leakage-reduced partition alike. Small objects: AP50 0.625 vs 0.574 / 0.500; thin classes (pole, bollard,
  cone_barrel): mean AP50 0.807 vs 0.770 / 0.739. **Regression: two_wheeler** AP50-95 0.323 vs 0.378 (v1), which on
  val had been 0.355 vs 0.305; stairs stay poor for every model (AP50 0.33–0.36, 101 boxes).
- **E1 (640) stays below 3A v1 on test** (0.375 vs 0.401; 0.379 vs 0.398 leakage-reduced), a larger gap than on val
  (0.367 vs 0.376). v1 was trained on 642 more images (the leak-linked ones v2 removed) at batch 32.
- **Against the runtime's COCO yolov8n**, E7 @960 is better on person, vehicle, two_wheeler and fire_hydrant, and
  worse on dog (AP50 0.53 vs 0.70), as on val.
- **3B: E3 and E4 are within the uncertainty of each other on the pedestrian-view test data.** The two val
  differences behind the E3 choice replicate only in part: localisation precision does (HRP4K area precision 0.472
  vs 0.310; IndianFootpath 0.354 vs 0.338; best IoU 0.548 vs 0.514), **high-severity recall does not** (E3 34 / 42,
  E4 35 / 42; val: E3 22 / 27, E4 20 / 27). E4 finds more IndianFootpath regions (0.707 vs 0.655), fires less on
  undamaged HRP4K images (5.0 % vs 8.3 %) and finds 3× more RDD2022 potholes. The frozen selection stands.
- **Neither v2 3B model beats 3B v1 on IndianFootpath mAP50** (0.372 / 0.377 vs 0.407), and all three still predict
  2.2–2.4× the labelled damage area. The v2 models' main val gain, clean-sidewalk false detections (21 % → 0–1.4 %),
  **cannot be checked on test**: no verified-negative test images exist.
- **Leakage:** the v2-trained models have no known group link to any test image. 93 GuideCaneOD test images are
  linked to 3A v1's training images and 30 are confirmed COCO train2017 images (seen in pre-training by every model).
  Removing them changes no ranking and no headline metric by more than 0.004. The partitions are **not fully
  independent**: COCO overlap was checked only against 1.3 % of train2017.

## 2. Partitions and leakage check (`models/hazards/experiments/test_leakage.py`, `leakage/`)

A test image is linked to a training set when its global leak group, or a group one PTL scene edge away, holds an
image of that training set (the rule that protected the v2 evaluation images). COCO overlap: GuideCaneOD images at
pHash distance ≤ 2 from a downloaded COCO 2017 dog / hydrant image (PLAN amendment 1).

| test partition | images | linked to 3A v1 train | linked to v2 (E1, E7, E3, E4) or 3B v1 train | COCO train2017 (pre-training) | COCO val2017 | leakage-reduced |
|---|---|---|---|---|---|---|
| GuideCaneOD | 2,294 (17,641 boxes) | 93 | 0 | 30 | 0 | 2,171 (15,789 boxes) |
| IndianFootpath | 86 (116 regions) | 0 | 0 | 0 | 0 | identical |
| HRP4K | 836 (788 boxes; 300 undamaged images) | 0 | 0 | 0 | 0 | identical |
| RDD2022 (supplementary road view) | 336 (591 boxes) | 0 | 0 | 0 | 0 | identical |

The 93 include all 73 PTL-adjacent images Phase 3 had flagged (`results/hazards/3a_guidecane_v1/guidecane_ptl_overlap.csv`).
The 3B leakage-reduced subsets equal the original ones, so 3B was evaluated once. Remaining, unquantified
contamination: the rest of COCO train2017 against GuideCaneOD (GuideCaneOD contains COCO photos; only the 1,581
downloaded images were compared), so the 30 are a lower bound and the "leakage-reduced" partition is reduced, not clean.

## 3. 3A results (GuideCaneOD test; `val_3a.py`, AP at conf 0.001 / NMS IoU 0.7; operating point conf 0.25)

| | 3A v1 @640 | E1 @640 | **E7 @960** | E7 − v1 |
|---|---|---|---|---|
| mAP50 | 0.664 | 0.635 | **0.690** | +0.026 |
| mAP50-95 | 0.401 | 0.375 | **0.425** | +0.024 |
| mAP50-95, leakage-reduced (2,171 images) | 0.398 | 0.379 | **0.424** | +0.026 |
| mAP50-95 on val (campaign) | 0.376 | 0.367 | 0.409 | +0.033 |
| precision / recall @0.25, all boxes | 0.650 / 0.738 | 0.620 / 0.710 | 0.649 / 0.768 | |
| small objects AP50 / recall @0.25 (8,481 boxes) | 0.574 / 0.652 | 0.500 / 0.600 | **0.625 / 0.711** | +0.051 |
| medium AP50 / recall (6,912) | 0.720 / 0.822 | 0.725 / 0.814 | 0.747 / 0.831 | |
| large AP50 / recall (2,248) | 0.769 / 0.804 | 0.779 / 0.807 | 0.772 / 0.788 | |
| pole, bollard, cone_barrel mean AP50 | 0.770 | 0.739 | **0.807** | +0.037 |

Size buckets are box areas in 640 input pixels for all three (small < 32², large > 96²), so the same objects are
compared; in its own 960 px buckets E7's small-object AP50 is 0.545 on 4,882 boxes.

Per class (boxes on test; AP50 / AP50-95, then precision / recall at conf 0.25):

| class (boxes) | 3A v1 @640 | E1 @640 | E7 @960 | 3A v1 P / R | E1 P / R | E7 P / R |
|---|---|---|---|---|---|---|
| person (3,179) | 0.734 / 0.419 | 0.722 / 0.408 | **0.783 / 0.460** | 0.699 / 0.731 | 0.681 / 0.723 | 0.705 / 0.783 |
| two_wheeler (1,268) | **0.648 / 0.378** | 0.599 / 0.349 | 0.616 / 0.323 | 0.602 / 0.641 | 0.597 / 0.589 | 0.546 / 0.640 |
| vehicle (3,441) | 0.732 / 0.490 | 0.711 / 0.470 | **0.771 / 0.531** | 0.655 / 0.748 | 0.645 / 0.732 | 0.667 / 0.777 |
| dog (179) | 0.422 / 0.262 | 0.480 / 0.307 | **0.498 / 0.318** | 0.674 / 0.346 | 0.750 / 0.419 | 0.654 / 0.475 |
| pole (3,169) | 0.761 / 0.473 | 0.720 / 0.424 | 0.758 / 0.464 | 0.631 / 0.795 | 0.578 / 0.768 | 0.618 / 0.797 |
| bollard (936) | 0.718 / 0.427 | 0.700 / 0.418 | **0.804 / 0.506** | 0.542 / 0.743 | 0.556 / 0.732 | 0.643 / 0.813 |
| cone_barrel (1,845) | 0.831 / 0.510 | 0.796 / 0.457 | **0.858 / 0.559** | 0.779 / 0.803 | 0.722 / 0.785 | 0.760 / 0.847 |
| barrier (619) | 0.650 / 0.360 | 0.623 / 0.352 | **0.665 / 0.392** | 0.589 / 0.641 | 0.585 / 0.586 | 0.616 / 0.645 |
| stairs (101) | 0.364 / 0.185 | 0.335 / 0.160 | 0.329 / 0.162 | 0.543 / 0.376 | 0.507 / 0.337 | 0.537 / 0.436 |
| trash_bin (422) | 0.733 / 0.513 | 0.690 / 0.448 | 0.728 / 0.531 | 0.742 / 0.680 | 0.732 / 0.635 | 0.691 / 0.704 |
| fire_hydrant (197) | 0.645 / 0.415 | 0.593 / 0.380 | **0.730 / 0.455** | 0.684 / 0.584 | 0.687 / 0.513 | 0.785 / 0.629 |
| tree (2,285) | 0.729 / 0.384 | 0.647 / 0.328 | **0.740 / 0.399** | 0.598 / 0.746 | 0.532 / 0.682 | 0.579 / 0.778 |

All per-class values for the leakage-reduced partition: `test/3a_*_test_leakage_reduced.json` (largest change:
dog, 149 boxes, ≤ 0.045 AP50). Ultralytics' own precision / recall (at each model's maximum-F1 confidence, chosen on
the test data itself) are in the JSON files but are not used here.

**Uncertainty** (`bootstrap_3a.py`: 1,000 paired image-level resamples, mAP50 at IoU 0.5 with `size_ap.py`'s
matching, so values differ slightly from Ultralytics'):

| partition | model | mAP50 [95 % interval] | minus 3A v1 | recall @0.25 | minus 3A v1 |
|---|---|---|---|---|---|
| full (2,294) | 3A v1 | 0.664 [0.649, 0.682] | | 0.738 [0.728, 0.748] | |
| | E1 | 0.635 [0.620, 0.652] | [−0.038, −0.020] | 0.710 [0.700, 0.720] | [−0.033, −0.022] |
| | **E7** | 0.690 [0.676, 0.707] | **[+0.016, +0.036]** | 0.768 [0.759, 0.777] | **[+0.025, +0.036]** |
| leakage-reduced (2,171) | 3A v1 | 0.660 [0.645, 0.680] | | 0.736 [0.725, 0.747] | |
| | E1 | 0.635 [0.619, 0.655] | [−0.034, −0.017] | 0.711 [0.700, 0.723] | [−0.030, −0.019] |
| | **E7** | 0.687 [0.673, 0.705] | **[+0.017, +0.037]** | 0.767 [0.758, 0.776] | **[+0.025, +0.037]** |

Neither difference interval contains 0: on this partition, E7 is better than 3A v1 and E1 is worse, beyond test-sample
noise. This bootstrap covers image sampling only, not training-seed variation.

**Against the frozen COCO yolov8n** (`compare_coco_3a.py`, the five classes both detect, COCO classes mapped to
them, same images and matching, conf 0.25 operating point; values differ from `val_3a.py` by up to 0.03 because
this script keeps only those five classes before the 300-box limit):

| class (boxes) | COCO @640 AP50 / AP50-95 | COCO @960 | E7 @960 | COCO @960 recall / precision @0.25 | E7 recall / precision | mean IoU of true positives COCO @960 / E7 |
|---|---|---|---|---|---|---|
| person (3,179) | 0.671 / 0.367 | 0.710 / 0.400 | **0.780 / 0.458** | 0.766 / 0.601 | 0.783 / 0.692 | 0.799 / 0.798 |
| two_wheeler (1,268) | 0.312 / 0.177 | 0.352 / 0.141 | **0.599 / 0.312** | 0.373 / 0.571 | 0.637 / 0.545 | 0.728 / 0.759 |
| vehicle (3,441) | 0.586 / 0.362 | 0.661 / 0.415 | **0.767 / 0.523** | 0.754 / 0.527 | 0.777 / 0.664 | 0.819 / 0.835 |
| dog (179) | 0.689 / 0.501 | **0.703 / 0.487** | 0.531 / 0.330 | 0.592 / 0.803 | 0.492 / 0.688 | 0.862 / 0.823 |
| fire_hydrant (197) | 0.488 / 0.352 | 0.538 / 0.359 | **0.679 / 0.444** | 0.548 / 0.540 | 0.594 / 0.760 | 0.830 / 0.835 |

Leakage-reduced (`test/coco_vs_e7_test_leakage_reduced.csv`): same order for every class; COCO's dog AP50 falls from
0.703 to 0.686 at 960 when its 30 pre-training images are removed, as expected if contamination favoured it.

## 4. 3B results (`eval_3b.py --view v2 --split test`, 640 px, conf 0.25, predict NMS IoU 0.5)

Region found: ≥ 30 % of the labelled region covered by predicted boxes. Area precision: share of predicted box area
on labelled damage. 95 % Wilson intervals in brackets for proportions.

**IndianFootpath (pedestrian view; 86 images, 116 regions, 42 high severity; no undamaged images):**

| metric | 3B v1 | **E3 `epoch70`** | E4 `epoch30` |
|---|---|---|---|
| mAP50 / mAP50-95 | **0.407** / 0.197 | 0.372 / 0.168 | 0.377 / 0.165 |
| precision / recall (Ultralytics) | 0.559 / 0.394 | 0.607 / 0.379 | 0.605 / 0.328 |
| region recall | 0.664 [0.574, 0.743] | 0.655 [0.565, 0.735] | **0.707** [0.618, 0.782] |
| high-severity region recall (42) | 0.810 = 34 [0.667, 0.900] | 0.810 = 34 [0.667, 0.900] | **0.833** = 35 [0.694, 0.917] |
| medium (59) / low (15) region recall | 0.610 / 0.467 | 0.610 / 0.400 | 0.610 / 0.733 |
| area precision | 0.352 | **0.354** | 0.338 |
| predicted area share (labelled damage 0.161) | 0.349 | 0.362 | 0.387 |
| found regions: best box IoU / median size ratio | **0.589** / 1.15 | 0.548 / 1.35 | 0.514 / 1.25 |
| predictions on damage | 0.509 | 0.500 | 0.549 |
| false alarms per image | 0.65 | 0.59 | 0.59 |

**HRP4K (road potholes; 836 images, 788 boxes, 300 undamaged images):**

| metric | 3B v1 | **E3 `epoch70`** | E4 `epoch30` |
|---|---|---|---|
| mAP50 / mAP50-95 | 0.328 / 0.153 | **0.332 / 0.158** | 0.304 / 0.131 |
| region recall | 0.354 [0.321, 0.388] | 0.350 [0.318, 0.384] | 0.334 [0.302, 0.367] |
| area precision | 0.376 | **0.472** | 0.310 |
| found regions: best box IoU / size ratio | 0.701 / 0.90 | 0.698 / 0.89 | 0.670 / 0.90 |
| false alarms per damaged image | 0.23 | 0.21 | 0.17 |
| undamaged images with a detection (300) | 0.127 [0.094, 0.169] | 0.083 [0.057, 0.120] | **0.050** [0.031, 0.081] |

**RDD2022 (supplementary vehicle-view road potholes; 336 images, 591 boxes; not a selection criterion):**
region recall 0.232 (v1) / 0.139 (E3) / **0.457** (E4) [0.417, 0.497]; mAP50 0.062 / 0.065 / 0.490; area precision
0.074 / 0.075 / 0.629.

**False detections on verified negatives:** none can be measured on test. The 143 + 209 WalkScapes frames verified
by eye are val and train images; no WalkScapes test frame was reviewed, and IndianFootpath test has no undamaged
image. The HRP4K undamaged images above are labelled-negative road photos (exhaustive HRP4K labels, not checked by
eye). The campaign's val estimate on the 143 verified sidewalk frames remains the only verified figure (3B v1 21.0 %,
E3 1.4 %, E4 0.0 %).

The composite $B$ cannot be computed on test (its $1 - f$ term needs the verified negatives). Its other three terms
(mean over IndianFootpath and HRP4K of mAP50, region recall, area precision) average 0.413 (v1), 0.423 (E3) and
0.395 (E4).

## 5. Limitations

- One training seed per configuration; the intervals above cover test-sample variation only, not training variation.
- Small pedestrian-view 3B test set: one IndianFootpath high-severity region is 0.024 recall, and every
  E3 / E4 / v1 interval overlaps.
- GuideCaneOD test scores are higher than val for every model (+0.008 to +0.025 mAP50-95): the partition differs in
  difficulty, so test numbers are not comparable with the campaign's val numbers, only with each other.
- Contamination: see section 2. All models start from COCO weights, so the 30 known pre-training images favour no
  trained candidate over another, but favour the frozen COCO model on its own classes.
- Labels follow each dataset's conventions (GuideCaneOD's vehicle and two-wheeler definitions, IndianFootpath's coarse
  masks with a median inter-annotator IoU of 0.55), which bounds AP50-95 and area precision.
- 3B box area is still 2.2–2.4× the labelled area on IndianFootpath for every model.
- Desktop latency only (campaign README §6); no device measurement.

## 6. Files

`frozen_manifest.yaml` (serialization-only correction after the freeze: two values quoted so the file parses as
YAML; text, checksums and settings unchanged, original in commit `996fa09`); `leakage/` (summary, flagged images and reasons, exclusion list); `test/` (every metric JSON /
CSV, resources.json with each job's RAM, VRAM and paging peaks); `bootstrap_3a_test.json`,
`bootstrap_3a_test_reduced.json`. Prediction files stay in `artifacts/runs/hazards/final_test/` (git-ignored).
Resources: 11 jobs, one at a time through `scripts/resource_monitor.py --suspend`, peak VRAM 5.6 GB (whole GPU),
peak RAM 26 %, pagefile 1 %, paging bursts at most two 3-s samples while images were read, none suspended, no
leftover processes; total ≈ 12 minutes of GPU time.
