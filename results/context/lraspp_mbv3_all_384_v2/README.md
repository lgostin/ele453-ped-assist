# Model 1 v2: LR-ASPP MobileNetV3, crosswalk segmentation, 384 px (more data)

Same model, trainer and settings as v1 (`results/context/lraspp_mbv3_all_384`): `python models/context/train.py
--seg seg_v2 --name lraspp_mbv3_all_384_v2` (tier all, 384 px, 40 epochs, batch 16, lr 5e-4). Best epoch 28 of 40
(val crosswalk IoU 0.849 on the v2 validation set, which is not comparable to v1's). Trained 2026-11-29.
Only the data changed.

## Data added (`models/context/build_seg_v2.py` -> `prepared/crossing_context/seg_v2`)

seg_v1 is kept unchanged (same images, masks and splits). Four Roboflow Universe sets (CC BY 4.0) with crosswalk
polygons or masks were added after checking overlay sheets:

| Source | Train / val / test | Crosswalk label | Tier |
|---|---|---|---|
| janissy "Segmentation 3" v2 | 1098 / 427 / 424 (332 / 213 / 295 with no crossing) | `Crossing` polygons; footpath-only photos are negatives | strict + all |
| tcc "crosswalk seg" v1 | 397 / 330 / 373 | whole-crosswalk polygons (noise/greyscale augmented copies) | strict + all |
| addinedu "crosswalk_project" v7 | 400 / 0 / 0 | `crosswalkAll` polygon of the crosswalk being approached | all only |
| addinedu "SS_crosswalk1" v1 | 424 / 122 / 62 | pixel value 2 `crosswalk-all` (same semantics) | all only |

Training images (tier all): 4172 -> 6491. Leakage control: images are grouped by Roboflow source stem and by
perceptual hash (Hamming <= 6, across sources, which merges the two addinedu projects and the tcc augmented copies);
a group takes its highest official split. No new image is within that distance of a seg_v1 val/test image or a PTL
validation/test photo (none were found). Counts: `data/manifests/prepared/crossing_context/stats_seg_v2.json`.

Rejected: crosswalk-fx95c "crosswalk_segmentation" (stripe-level, partial and region masks mixed; heavy colour
augmentation) and zero-kpiaq "Unet_crosswalk_Detection" (mask size does not match the image, mostly empty).
segments/sidewalk-semantic (Belgium, has a `flat-crosswalk` class) is gated on Hugging Face and was not downloaded.

## 1. Pixel IoU, v1 and v2 on the same seg_v2 test images (`models/context/eval_seg.py`)

| Source | Test images | v1 | v2 |
|---|---|---|---|
| FPV | 91 | 0.898 | 0.901 |
| WalkScapes | 222 | 0.776 | 0.777 |
| janissy (new) | 424 | 0.653 | **0.876** |
| tcc (new) | 373 | 0.616 | **0.877** |
| addinedu SS (new) | 62 | 0.503 | 0.479 |
| All pixels pooled | 1172 | 0.638 | **0.861** |

addinedu labels only the crosswalk being approached; an adjacent, unlabelled crosswalk that the model segments
counts as a false positive, so its IoU understates the model and should not be read as a regression.

## 2. Image level: "is there a crosswalk?" (`evaluate.py`, same clean test images as v1)

| Source | Pos / neg | v1 recall | v2 recall | v1 specificity | v2 specificity |
|---|---|---|---|---|---|
| PTL, Shanghai, pedestrian view (unseen) | 511 / 0 | 0.994 | 0.988 | n/a | n/a |
| FPV | 91 / 0 | 1.000 | 1.000 | n/a | n/a |
| WalkScapes | 60 / 159 | 0.650 | 0.633 | 0.950 | **0.987** |
| CeyMo, car view (unseen) | 123 / 363 | 0.065 | **0.447** | 0.942 | **0.983** |

Threshold $t$ = 0.005 of valid pixels. At $t$ = 0.002, v2 gives WalkScapes recall 0.683 / specificity 0.975 and
CeyMo 0.504 / 0.956 (`eval_presence.json`).

- The big gains are on photos unlike the v1 training data: new street photos (pixel IoU 0.62-0.65 -> 0.88) and the
  unseen dashcam view (CeyMo recall 0.07 -> 0.45). False alarms drop on both negative sets.
- Pedestrian-view results that were already high (PTL, FPV, WalkScapes pixels) are unchanged within noise.
- WalkScapes presence recall stays ~0.63-0.68: its misses are small, distant crossings, which the new data does not
  target. A larger input size or a lower threshold is the next lever (trade-off with false alarms).

## 3. Latency (batch 1, 384 x 384, PyTorch fp32)

RTX 5060 Ti 4.5 ms, desktop CPU 16.8 ms (same architecture as v1).

Files: `history.csv`, `test_metrics.json`, `eval_presence.json`, `cmp_v1_on_seg_v2.json`, `cmp_v2_on_seg_v2.json`.
Reproduce: `scripts/windows/run_context_v2.bat`, then `scripts/windows/cmp_context_v2.bat`.
