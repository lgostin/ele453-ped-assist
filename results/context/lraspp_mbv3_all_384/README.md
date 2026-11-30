# Model 1 v1: LR-ASPP MobileNetV3, crosswalk segmentation, 384 px

Trained 2026-11-29 on an RTX 5060 Ti: `python models/context/train.py` (defaults: `--tier all --size 384
--epochs 40 --batch 16 --lr 5e-4`, AdamW + one-cycle, cross-entropy with 255 ignored). Best epoch 29 of 40
(val crosswalk IoU 0.895). 3.2 M parameters. Weights: `weights.yaml`.

Data: `prepared/crossing_context/seg_v1`, `*_all` lists (WalkScapes + FPV), reproduced from the
datasets downloaded with `data/download/download_context_signals.py`; the prepared stats match
`data/manifests/` exactly (`data/audit/compare_manifests.py`).

## 1. Pixel level (test split)

$$\text{IoU} = \frac{TP}{TP + FP + FN}$$

TP, FP and FN count crosswalk pixels predicted correctly, predicted where there is none, and missed;
padding and ignore pixels (255) are excluded.

| Source | Test images | Crosswalk IoU |
|---|---|---|
| FPV (first-person, Croatia, real + synthetic) | 91 | 0.898 |
| WalkScapes (smartphone, Poland) | 222 | 0.776 |
| All pixels pooled | 313 | **0.864** |

## 2. Image level: "is there a crosswalk?" (`evaluate.py`, clean test images)

An image is predicted "crosswalk present" when the predicted crosswalk area is at least $t$ of the valid
pixels. Recall $= \frac{TP}{TP+FN}$ on images with a crosswalk; specificity $= \frac{TN}{TN+FP}$ on images without.

| Source (never trained on?) | Positives / negatives | Recall @ $t$=0.005 | Specificity @ 0.005 | Recall @ 0.002 | Specificity @ 0.002 |
|---|---|---|---|---|---|
| PTL, Shanghai, pedestrian view (**unseen**) | 511 / 0 | **0.994** | n/a | 0.996 | n/a |
| FPV (seen) | 91 / 0 | 1.000 | n/a | 1.000 | n/a |
| WalkScapes (seen) | 60 / 159 | 0.650 | 0.950 | 0.683 | 0.943 |
| CeyMo, Sri Lanka, **car** view (**unseen**) | 123 / 363 | 0.065 | 0.942 | 0.171 | 0.906 |

- On the pedestrian viewpoint the system is built for, presence generalizes to an unseen city (PTL 99.4%).
- CeyMo is a dashcam view of road markings with distant crossings, a viewpoint the model never saw; its
  low recall is a viewpoint gap, not the target use. Its negatives still show few false alarms (94%).
- WalkScapes misses are mostly small or distant crossings (low pixel area). The threshold $t$ trades
  recall for false alarms and should be chosen with the scheduler (ADR 0004).

## 3. Latency (batch 1, 384 x 384, PyTorch fp32)

| Device | ms / image |
|---|---|
| RTX 5060 Ti | 4.4 |
| Desktop CPU | 15.2 |

Files: `history.csv` (per-epoch loss, val IoU), `test_metrics.json`, `eval_presence.json` (all thresholds).
