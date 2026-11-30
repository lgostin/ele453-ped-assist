# 0009: Shared leakage-aware external evaluation partition

**Status:** Proposed (2026-11-29, Daniel). Numbered 0007 until the 2026-11-30 merge of `main`, whose 0007 is
Models 1 / 2 v1 (0008 is the spatial perception proposal); earlier handoffs that cite "ADR 0007" for the shared
evaluation partition mean this record. Needs agreement from the owners of Models 1 and 2.

## Context

Each subsystem regroups its own datasets by leak group (pixel near-duplicates, consecutive shots, metadata
groups; `data/preparation/splits.py`), so each subsystem's own test split is leak-free *for that subsystem*.
The datasets overlap across subsystems, which the per-subsystem splits cannot see. The cross-dataset check
(`data/audit/cross_dataset_duplicates.py`, 107,230 images from 12 datasets, `results/hazards/ground_audit_v1/`) found:

| overlap | size | effect |
|---|---|---|
| **GuideCaneOD (3A) contains 1,078 PTL photos** (PTL is used by Models 1 and 2) | GuideCaneOD train holds 528 PTL-train, **132 PTL-validation and 85 PTL-test** photos; GuideCaneOD val 62, test 271 | 3A has trained on 85 photos of the PTL test split that Model 1 (739 PTL test images) and the baseline signal evaluation (PTL is test-only) report on |
| ROD + RDD2022, ROD + Roboflow pedestrian lights, ROD + TLoNY | 11, 4 and 1 ROD images | none today (ROD is not used); must be removed before ROD is |
| GuideCaneOD internal | 28 val / 73 test PTL-derived images have a train shot of the same crossing within 2 frames | 3A val/test scores are slightly optimistic; reported with and without them |

Consequence for integrated evaluation: running the whole runtime on PTL test frames would mix a Model 1 / 2
result measured on unseen images with a 3A result measured partly on training images. The integrated
score would be optimistic in a way no single subsystem's report shows. The same holds in reverse for GuideCaneOD
test images if Model 1 or 2 ever train on PTL train images that GuideCaneOD test contains (187 of them).

## Proposal

One external evaluation partition, `eval_external_v1`, shared by all subsystems and the integrated system:

1. **Global leak groups.** Join the per-audit leak groups with the cross-dataset pairs at pHash distance ≤ 6
   (all confirmed same-photo pairs) using union–find. A global group is one physical scene or photo series,
   whatever datasets its copies sit in.
2. **Membership.** A global group joins the partition when it contains an image of an official (or regrouped)
   test split of any dataset and **no image that any subsystem trains or selects models on**. Candidate sources:

   | subsystem | test data in the partition |
   |---|---|
   | Model 1 | CeyMo test, PTL test, WalkScapes test, FPV real test videos |
   | Model 2 | PTL test, Roboflow pedestrian-light test |
   | Model 3A | GuideCaneOD test (minus PTL-linked groups that are in any training split) |
   | Model 3B | IndianFootpath test (regrouped), HRP4K test (road, reported separately), ProjectSidewalk test (points only) |
   | integrated runtime | FPV real test videos (sequences, so tracking and alert timing can be judged), PTL test frames |

3. **Enforcement.** One script writes `data/manifests/eval_external_v1.csv` (uid, dataset, global group,
   subsystems it is valid for). Every `prepare_*.py` excludes any image whose global group is in the
   manifest from train and val, and fails if one slips in. The manifest is frozen before any test evaluation.
4. **Use.** Development uses each subsystem's own val split. The partition is evaluated once per model
   selection round, per subsystem and integrated, with results kept per source dataset.

## Decision needed now (cheapest first)

- **A (recommended):** drop the 85 PTL-test photos in GuideCaneOD train from the integrated PTL evaluation (and
  the 132 PTL-validation photos from any integrated model selection). No retraining; PTL test shrinks by 85 of 739.
- **B:** retrain 3A without those groups (3A v2). Cleaner, costs one 1-hour training run; do it together with the next 3A change.
- Under either option, Model 2 must not train on GuideCaneOD light boxes, and ROD must drop its 16 overlapping images.

## Consequences

- One place answers "has any model seen this scene?", for every subsystem.
- Training sets shrink slightly (the partition removes linked train images); test sets shrink where they were contaminated.
- Limits: pHash is not flip-aware, and datasets without revealing file names (GuideCaneOD's non-PTL sources) can
  still hide same-scene shots. The partition reduces leakage; it cannot prove its absence.
