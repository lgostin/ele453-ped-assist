# Model 2 v3 candidate: YOLOv8s 640 with the corrected class-loss mask (mosaic off)

Same data (`prepared/signals_aps_v2`), network, input size and schedule as `yolov8s_640_masked_v2`
(`results/sweeps/2026-11-30_size_capacity/`), trained 2026-11-30 with `train.py --loss anchor`
(`scripts/windows/run_signals_v3.bat`). Only the loss and the augmentation differ:

- **Class-loss mask:** Model 3's `models/hazards/masked_loss.py`. Per image, a class trains as background only if
  the image's source labels it exhaustively, and a labelled box always trains its own class. This removes the two
  errors described in `docs/decisions/2026-11-29-masked-loss-note-for-model2.md`.
- **Mosaic, MixUp, copy-paste off:** they paste images from different sources into one sample, whose mask would
  then be wrong for all but the first tile.

Stopped early at epoch 122 (best epoch 92). Validation mAP50 in `results.csv` is not comparable with the earlier
runs: it scores every class on every image, including classes a source never labels.

## Results (same test lists, conf 0.40 for PTL)

| Test set (mAP50) | v2 masked (mosaic on) | v3 anchor mask (mosaic off) |
|---|---|---|
| Roboflow ped-light | **0.792** | 0.731 (stop 0.793 → 0.668) |
| Close-up pushbuttons | **0.759** | 0.672 |
| Pole pushbuttons (29 img) | **0.799** | 0.708 |
| TLoNY (NYC) | 0.268 | 0.262 (veh_red 0.386 → 0.470) |
| UCI | 1.000 | 0.999 |
| imagelable-a | 0.911 | 0.910 (countdown 0.882 → **0.909**) |
| PTL accuracy on lit / reject | **96.8 % / 2.9 %** | 96.4 % / 3.4 % |
| PTL unsafe GO, all / clean | 1/280 / 0/241 | 1/280 / 0/241 |

## Reading

Fixing the mask helped where the old mask hurt most (countdown, vehicle red), but switching mosaic off cost more
elsewhere, above all on pushbuttons and Roboflow stop signals. Net: not better. **Decision (Lola, pending):** keep
`yolov8s_640_masked_v2` as the deployed Model 2 for now, and document its training error. The fix that keeps
mosaic is a same-source mosaic sampler (all four tiles from sources with the same class mask), which neither
model has yet.

Weights: `weights.yaml` (binary not tracked).
