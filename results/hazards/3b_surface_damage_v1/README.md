# Model 3B v1: single-class `surface_damage` detector (initial supervised baseline)

Approved 2026-11-29: YOLOv8n, one class, IndianFootpath (primary, pedestrian view) + HRP4K (supplementary road
potholes), ProjectSidewalk for separate point-level external evaluation, RDD2022 excluded until its official
annotations are recovered (its HF export's class 3 is mostly manholes and lane paint, `ground_audit_v1`).
**Validation results only; the test splits are untouched.**

```powershell
python data/preparation/prepare_hazards_3b.py --audit-dir <data root>/reports/audit_ground
python scripts/resource_monitor.py --suspend --log <log> -- python models/hazards/obstacles/train_3a.py --data <data root>/prepared/hazards_3b/yolo_v1/data.yaml --name 3b_surface_damage_v1b --patience 30 --batch 16 --workers 4
python scripts/resource_monitor.py --log <log> -- python models/hazards/ground/eval_3b.py --weights <best.pt>
python scripts/resource_monitor.py --log <log> -- python models/hazards/ground/eval_sidewalk.py --weights <best.pt>
```

## 1. Dataset preparation (`prepared_stats.json`, `prepared_checksums.txt`, ontology `hazards_3b` v1)

All 4,406 prepared images are hard links to the originals; verification re-read every label: 4,761 boxes, **0 problems**.

| source | split | images | boxes | negatives | how the split was made |
|---|---|---|---|---|---|
| IndianFootpath | train | 394 (listed 3× in `train.txt`) | 596 | 0 | official test kept; train + val regrouped by leak group (17 % val) |
| | val | 81 | 112 | 0 | used alone for model selection |
| | test | 86 | 116 | 0 | official test, held out |
| HRP4K | train | 2,158 | 2,242 | 784 | official split |
| | val | 851 | 907 | 300 | reported separately, not used for selection |
| | test | 836 | 788 | 300 | held out |

- **Leakage:** any image whose leak group also has an image in a higher-priority split (test > val > train) is
  excluded: 16 IndianFootpath and 28 HRP4K images. Near-identical pairs (the re-annotated 10xx/40xx photos and
  consecutive shots) now sit inside one split. Val holds 3 such pairs and test 2, so those scenes count twice.
- **Masks → boxes** (`damage_regions` in `prepare_hazards_3b.py`). The mask is resized to a 1500 px long side and
  thresholded at 128 (47 masks have resampled edge values). It is closed with a square kernel of 2 % of the short
  side, which joins the fragments of one damaged patch (broken pavers with intact ones in between). It is then split
  into 8-connected components. Components under 0.05 % of the image are dropped (resampling specks, about
  12 × 12 px at 640), and each remaining component becomes one box. The rule was chosen on the area distribution:
  of 2,601 raw components, the median covers $10^{-5}$ of the image. 6 images whose whole mask is below the minimum
  are excluded, not turned into negatives. Boxes were checked against the masks on a contact sheet, including the
  EXIF-rotated photos (OpenCV and the masks both use the displayed orientation). Long diagonal strips become large boxes.
- **HRP4K:** 784 of 4,748 potholes have a long side under 8 px at 640, below what YOLOv8n's finest (stride-8) head
  resolves. They are dropped; 213 images whose potholes are all that small are excluded rather than kept as negatives.
- **Balance:** road images outnumber pedestrian images 5.5 : 1. Listing each IndianFootpath train image 3 times makes
  its positive images (1,182) about equal to HRP4K's (1,374).

## 2. Training configuration (`run_info.json`, `results.csv`, `weights.yaml`)

`train_3a.py` unchanged (`--data` points at the 3B set): COCO yolov8n start, 640 px, up to 100 epochs, **patience 30**
(the 81-image val set gives a noisy fitness), **batch 16, 4 workers** (resource budget), RAM cache (2.4 GB), seed 42,
AMP, checkpoint every 5 epochs. Ultralytics' automatic optimizer picked AdamW, lr 0.002. Fitness for `best.pt` is
$0.1\,\text{mAP50} + 0.9\,\text{mAP50-95}$ on IndianFootpath val.

- Smoke test (3 epochs, batch 32): 3,340 training entries, 0 corrupt, val mAP50 0.019 → 0.092 (`results_smoke_3epochs.csv`).
- First full attempt (batch 32) **crashed with CUDA out-of-memory after epoch 5**, because two evaluation processes
  shared the GPU with it (`results_crashed_attempt_b32.csv`; run folder kept). Restarted from scratch at batch 16 as `3b_surface_damage_v1b`.
- Early stopping at epoch 72; **best epoch 42**; 0.18 h (8.8 s per epoch). Peaks: GPU memory 3.2 GB, system RAM 21 %,
  training process tree 20.5 GB (each Windows worker holds a copy of the cache) (`resources_*.json`).
- Val mAP50 fluctuates between 0.28 and 0.35 from epoch 20 on. Choosing the best of 72 evaluations on 81 images
  makes the selected val score optimistic; only the test split can give an unbiased number.

## 3. Hazard-localization metric (region level)

Each labelled damage region is a target: an IndianFootpath mask component (the same regions the training boxes came
from) or an HRP4K box. With $P$ the union of the predicted boxes (conf ≥ 0.25) and $M$ a region's pixels:

$$\text{region found} \iff \frac{|P \cap M|}{|M|} \ge 0.3, \qquad \text{detection on damage} \iff \frac{|B \cap D|}{|B|} \ge 0.3,$$

where $B$ is one predicted box and $D$ the union of all labelled damage in the image. Reported: region recall
(found / regions), the share of detections on damage, false alarms per damaged image (detections not on damage)
and detections per undamaged image (HRP4K negatives).

Why not box IoU ≥ 0.5: two annotators of the same IndianFootpath photo agree only to a median mask IoU of 0.55
(`ground_audit_v1`), so box IoU mostly measures annotation style. Our boxes are also derived from closed masks, so a
correct detection of a long crack can have a low IoU. A pedestrian needs damage flagged where it is, not its exact
outline. 30 % coverage means a detection overlaps a substantial part of the region.

## 4. Results by source (val, `metrics_val_by_source.json`)

| source | images | regions | precision | recall | mAP50 | mAP50-95 | region recall | detections on damage | false alarms / damaged image | detections / undamaged image |
|---|---|---|---|---|---|---|---|---|---|---|
| **IndianFootpath** (pedestrian) | 81 | 112 | 0.521 | 0.359 | **0.370** | **0.172** | **0.679** | 0.440 | 0.75 | (no negatives) |
| HRP4K (road) | 851 | 907 | 0.534 | 0.331 | 0.321 | 0.140 | 0.387 | 0.711 | 0.26 | 0.14 |

IndianFootpath region recall by severity: high 0.815, medium 0.717, low 0.500.

Reading:

- On the target viewpoint, the detector flags about two thirds of the damaged regions, and four in five
  high-severity regions. Box-level mAP is low, mostly because detection boxes and mask-derived boxes disagree on
  extent, which is the expected effect of the ambiguous labels.
- **The 0.75 false alarms per image are an upper bound.** A contact sheet of the worst val images (kept local) shows
  that many "off-damage" boxes cover real but unlabelled hazards: missing pavers and bare soil, a hole in a drain
  cover, broken kerb edges. The masks are not exhaustive. Some boxes are genuinely wrong (leaf litter). The model
  also misses some large, wide damaged areas.
- IndianFootpath has no undamaged images, so the false-alarm rate on ordinary pedestrian footage is **unknown**.
  WalkScapes `ground` frames (pedestrian view, CC BY-NC) are the proposed negatives.
- Road potholes are harder (small and distant: region recall 0.39), with few detections on undamaged road (0.14 per image).

## 5. External evaluation: ProjectSidewalk (development split, `sidewalk_dev.json`)

7,094 point labels on 6,792 distinct Street View crops (official train minus crops byte-identical to a test crop; the
test split is kept for the final evaluation). A point is hit when it lies inside a detection with conf ≥ 0.25.

| | value |
|---|---|
| point-hit recall | **0.040** |
| chance level: mean image fraction covered by detections | 0.030 |
| crops with any detection / detections per crop | 0.26 / 0.34 |
| recall by tag | very-broken 0.090, sand-gravel 0.099, bumpy 0.059, cracks 0.054, uneven-slanted 0.038, height-difference 0.035, grass 0.036 |

**No useful transfer.** Recall is barely above what randomly placed boxes of the same total size would achieve. The
Street View viewpoint (from the road, sidewalk 5–20 m away) is far from IndianFootpath's close-range downward view.
Only `very-broken` reaches about 3× chance. This is the honest generalization result for v1: it works on the
viewpoint it was trained on, and has not yet shown it works elsewhere.

## 6. Status and next steps

Not adopted (ADR 0005: 3B is adopted only if it measurably improves hazard alerts at acceptable cost). Next:
1. Add pedestrian-view negatives (WalkScapes `ground`) to measure and train down false alarms.
2. Review the unlabelled hazards the model finds; either relabel the val masks or count them in a second region metric.
3. Try 960 px or tiling (the small-object gain seen for 3A), then evaluate the test splits once, after selection.
4. Team decisions: box vs mask output; whether 3B runs at a lower rate than 3A or merges into it as a 13th class.

Compute: same network as 3A (3.14 M parameters, 8.8 GFLOPs at 640, 5.1 ms end to end on the RTX 5080);
see `results/hazards/3a_vs_coco_v1/` §4–5 for latency and export paths.
