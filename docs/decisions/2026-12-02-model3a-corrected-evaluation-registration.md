# Registration: class-aware corrected evaluation v1 for corrected-supervision experiments (2026-12-02)

**Status:** approved by Daniel and registered **before** any corrected-evaluation result is computed.
- **Scope:** it becomes the **primary** evaluation for future corrected-supervision experiments.
- **What does not change:**
  - The overnight registered gates and outcomes. A1 pilot failed; A0 failed at epoch 20; the dependents were
    skipped.
  - The original registrations.
- **Original validation:** still computed and reported for historical comparison.

## 1. What is scored where

**Each class is scored only on images whose source annotates it exhaustively.** These are the versioned sets of
`hazards_3a/yolo_v2_eval_v1` (`view_eval_v1_accounting.json`).

| class | evaluation images | images | ground-truth boxes |
|---|---|---|---|
| person, two_wheeler, vehicle, pole, cone_barrel, tree | full original val (both sources label them) | 2,259 | person 3,132, two_wheeler 1,395, vehicle 3,510, pole 3,174, cone_barrel 1,267, tree 2,210 |
| dog, trash_bin, fire_hydrant | `val_wotr` | 1,098 | dog 116, trash_bin 422, fire_hydrant 202 |
| barrier, stairs | `val_other` | 1,161 | barrier 622, stairs 100 |
| **bollard (thin posts)** | `val_other` (exhaustive) | 1,161 | 1,236 |
| **bollard (stone)** | `val_wotr_restored`: the 542 restored stone bollards (thin posts there stay unlabelled, so precision on this set is a lower bound) | 1,098 | 542 |

**Bollard is not excluded.** Its corrected AP is the **mean of the thin and stone components**. Both components are
also reported separately, with their precision and recall.

## 2. Metrics and gates

**Corrected mAP50-95** (cmAP) is the mean over the 12 classes of each class's AP50-95 on its row above, with bollard as
the mean of its two components. The same is computed for AP50.

**Gates for corrected-supervision arms,** each checked for **EMA and raw** weights:
- cmAP ≥ E7's cmAP − 0.005;
- **person, vehicle and pole** AP50-95 on the full val each ≥ E7 − 0.01, the existing preservation criterion.

**Always reported alongside:**
- the original-val mAP50-95 and its original gate result;
- per-class AP, precision and recall at conf 0.25, for every row above;
- eligible image and box counts.

**Procedure:**
- **Identical for E7 and every arm:** `val_3a.py`, 960 px, 4 workers, on the four sets of
  `results/hazards/model3a_expanded_v1/overnight/` (original, `val_other`, `val_wotr`, `val_wotr_restored`).
- **Already measured:** E7, A0 (epochs 1–5, 10, 15, 20) and A1 (epochs 1–5) were measured this way overnight. Their
  corrected scores are a recombination of those measurements, with no new inference.
- **Script:** `models/hazards/experiments/model3a_corrected_eval.py`.

## 3. Limits

- **The `val_wotr_restored` component** penalises correct thin-post detections on WOTR-derived images, which have no
  thin-post labels. Its precision is a lower bound and its recall is the reliable part.
- **No class-aware metric fixes errors inside a source's own labels.**
- **GuideCaneOD val is not the deployment domain.** Walking-footage evaluation stays separate and reserved.
