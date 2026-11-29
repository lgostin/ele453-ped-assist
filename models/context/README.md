# Model 1: crossing context

**Owner:** Lola Gostin. **Status:** v1 trained (LR-ASPP MobileNetV3 segmentation); results in
[`results/context/lraspp_mbv3_all_384/`](../../results/context/lraspp_mbv3_all_384/).

## Responsibility

Recognize whether the user is approaching a crossing, and supply crossing context and geometry to the
runtime scheduler. Lightweight, low resolution, run periodically rather than every frame.

## v1 approach: crosswalk segmentation

LR-ASPP with a MobileNetV3-Large backbone (torchvision, COCO/VOC-pretrained), heads replaced with two
classes (background, crosswalk). Input: the image letterboxed to 384 x 384 (aspect ratio kept, padding
ignored). Output: a per-pixel crosswalk mask, which gives both

- **presence**: crosswalk area fraction $a = \frac{\text{crosswalk pixels}}{\text{valid pixels}}$, with "crossing ahead" when $a \ge t$;
- **geometry** (later): the mask's position and principal axis give where the crossing is and which way it runs.

Why segmentation rather than a box detector or an image classifier (`docs/datasets/DATASET_REPORT.md` §10):
perspective crosswalks are wide trapezoids that boxes describe badly, and an image classifier on these
sources can learn *which dataset* a photo came from (negatives come only from WalkScapes and CeyMo).
Pixel labels within one photo (crosswalk vs road and sidewalk) are less confounded. See ADR 0007.

## Data

`$PED_ASSIST_DATA_ROOT/prepared/crossing_context/seg_v1`, lists `*_all.txt` (WalkScapes + FPV):
train 4,172 / val 313 / test 313 images. FPV masks only the approached crosswalk, so other FPV crosswalks
count as background; the `strict` lists (WalkScapes only) avoid that (`--tier strict`).
PTL and CeyMo have no masks; they are used only to evaluate presence on unseen viewpoints and cities.

## Files

| File | What |
|---|---|
| `seg_cache.py` | decode + letterbox every image once into a uint8 `.npy` cache (`artifacts/cache/context/`) |
| `train.py` | train, keep the best epoch by val crosswalk IoU, report test IoU per source |
| `evaluate.py` | image-level presence recall/specificity per source (incl. PTL, CeyMo) and batch-1 latency |

```powershell
$env:PED_ASSIST_DATA_ROOT = "C:/ele453project/d"
python models/context/train.py                 # ~20 min on an RTX 5060 Ti
python models/context/evaluate.py --weights artifacts/runs/context/lraspp_mbv3_all_384/best.pt
```

Metric: crosswalk IoU $= \frac{TP}{TP + FP + FN}$ over valid pixels, where TP, FP and FN count
crosswalk pixels predicted correctly, predicted wrongly, and missed.

## Open

- Edge TPU export (LR-ASPP uses hard-swish and a global-pool branch; check op coverage when compiling).
- Choosing the presence threshold $t$ and the period/resolution with the scheduler (ADR 0004).
- Output contract for segmentation (`ARCHITECTURE.md` §7).
