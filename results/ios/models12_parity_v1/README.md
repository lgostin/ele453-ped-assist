# Models 1 and 2 on the iPhone: handoff verification and PyTorch ↔ Core ML parity (2026-12-01)

Lola's handoff `models_1_2_for_daniel_2026-11-30.zip` (SHA-256 `5b015ca9…f4b`), kept unchanged and read-only in
`artifacts/handoffs/models_1_2_2026-11-30/` (git-ignored, with the extracted files). Model 2 is **provisional**:
Lola is retraining it with the corrected masked loss.

## Handoff verification

The ZIP holds two checkpoints and `models_1_2_selected.yaml`. **It contains no Core ML exports** (the YAML names
`crosswalk512.mlpackage` and `signals_yolov8s_640_masked_v2.mlpackage`, which are not in it), so both models were
exported here with `deployment/ios/export_coreml.py` from the supplied checkpoints.

| | Model 1 (crosswalk) | Model 2 (signals) |
|---|---|---|
| file | `model1_crosswalk_lraspp_mbv3_all_512_v2.pt` | `model2_signals_yolov8s_640_masked_v2.pt` |
| SHA-256 | `d6bf7675b555512b7f08ce606d3aa539a744efa2fff61818e2d32c3a65f5257d` ✓ | `76159fc4b4938eb08c12ed5e7014369316e1b2c4f4ff611ac3edf4c9812e6754` ✓ |
| architecture | torchvision LR-ASPP MobileNetV3-Large, both heads 2 classes (319 tensors load strictly) | Ultralytics `DetectionModel` from `yolov8s.pt`, 11.14 M parameters, Ultralytics 8.4.220 |
| input | `size` 512 in the checkpoint; square letterbox, area resize, black padding, centred (`models/context/seg_cache.py`) | `imgsz` 640; Ultralytics letterbox, grey 114 |
| normalisation | ImageNet mean / std (inside the Core ML graph; input RGB / 255) | RGB / 255 |
| classes | `background, crosswalk` | `ped_go, ped_stop, ped_countdown, ped_unknown, veh_red, veh_yellow, veh_green, veh_unknown, aps_button` (checkpoint order = YAML = catalog) |
| thresholds (YAML) | pixel P ≥ 0.5 (= argmax); presence ≥ 0.005 of valid pixels (0.002 high recall) | detector floor 0.25, NMS IoU 0.45; decision 0.40 for go / stop / countdown / button |
| training metadata | epoch 38, tier `all`, `seg_v2` | `best.pt` of a 150-epoch run (batch 32), val mAP50 0.513, mAP50-95 0.295 (`train_metrics`); trained from `feat/context-v2` at `9037473` |

Catalog changes (`deployment/ios/PedAssist/Inference/ModelCatalog.json`): Model 2 NMS IoU 0.7 → **0.45** (YAML),
status texts, and a camera-shaped variant `model2_yolov8s_480x640` (same weights and thresholds, see below). The
app's scaffold `AlertManager` uses `manager.py`'s 0.40 for signals and 0.45 for pushbuttons; the YAML says 0.40 for
buttons. Left unchanged (shared `manager.py` value); to settle with the interpretation port.

Exports (`artifacts/exports/coreml/`, float16 ML programs, coremltools 9.0, torch 2.11.0): `model1_lraspp_512`
(input `image` 512 × 512, output `logits` 1 × 2 × 512 × 512, 6.3 MB compiled), `model2_yolov8s_640` and
`model2_yolov8s_480x640` (Ultralytics export with Apple NMS, inputs `image`, `confidenceThreshold`, `iouThreshold`;
outputs `confidence`, `coordinates`; 21 MB compiled). Each carries its catalog id, classes, input shape and source
SHA-256; the app refuses a model whose metadata disagrees with the catalog.

## Parity samples

From the two **development** walks of 30 November (never the held-out 1 December sessions): one frame per second
(1,437 frames, hardware-decoded JPEG q2), screened with the Core ML models only to find relevant scenes, then 200
frames per model: every frame with a crosswalk (fraction ≥ 0.005) or a Model 2 detection first, then evenly spaced
negatives (`images_model1.txt`: 98 night frames; `images_model2.txt`: 87 night). Images stay in `artifacts/`.

## Model 1: `verify_model1_lraspp_512.json`

| Core ML vs PyTorch (same letterbox) | CPU only | all units |
|---|---|---|
| presence decision at 0.005 | 199 / 200 | **198 / 200** (both flips: PyTorch 0.0045 and 0.0049, just below) |
| presence decision at 0.002 | 200 / 200 | 200 / 200 |
| crosswalk fraction difference, median / max | 0.0001 / 0.014 | 0.00007 / 0.004 |
| min pixel agreement in the image region | 0.9856 | 0.9959 |
| pixels flipped where PyTorch is confident (\|p − 0.5\| > 0.05), all 200 frames | 1,572 | 127 |
| min mask IoU | 0.876 | 0.810 (a mask of 0.45 % of the image) |

The fixture tolerances of `verify_coreml.py` (no confident flips, mask IoU ≥ 0.99) are not met: float16 moves the
boundary of small masks by a pixel, and the lowest IoUs are on masks of a few hundred pixels. The quantity the
runtime uses, the presence decision, agrees except within 0.0006 of the threshold. Accepted for integration.

## Model 2: `verify_model2_yolov8s_640.json`, `verify_model2_yolov8s_480x640.json`, `model2_480x640_decisions.json`

The **input shape** matters more than the conversion. Ultralytics' `predict` and `val` letterbox a 1440 × 1920 frame
to a rectangle (480 × 640, no padding); the square 640 × 640 export pads it with 160 grey columns.

| comparison (op. point 0.25) | square 640 | camera-shaped 480 × 640 |
|---|---|---|
| PyTorch square / camera-shaped vs Ultralytics `predict` | 217 of 250 / 259 boxes matched, **62 / 200 images differ**, max \|Δconf\| 0.65 | identical (250 / 250, Δ 0) |
| Core ML (all units) vs PyTorch on the same input | 258 / 259 matched, classes 100 %, mean IoU 0.967, max \|Δconf\| 0.075, 4 images differ | 248 / 250 matched, classes 100 %, mean IoU 0.974, min 0.86, max \|Δconf\| 0.023, 4 images differ |
| Core ML vs Ultralytics `predict` (the whole deployment change) | 60 / 200 images differ | 4 / 200 images differ |

At the 0.40 decision threshold (go / stop / countdown / button), Core ML 480 × 640 and Ultralytics `predict` give the
same set of decided classes on **199 / 200 frames** (one `ped_go` near 0.40 missing in Core ML). The app uses
`model2_yolov8s_480x640`; the square export stays in the catalog for comparison. Box IoUs are lower than for the
Model 3 detectors because signal boxes are small (often under 30 px), where one pixel changes the IoU by several
percent; the fixture limits (mean IoU 0.98, Δconf 0.02) are not met for that reason.

## The app's own pipeline

`PedAssistTests/CoreMLParityTests.swift` runs the app's Core Image letterbox, Core ML and decoding against the same
references (`TEST_RUNNER_PEDASSIST_EXPORTS=…`): see the test log summary in `deployment/ios/README.md` (Models 1 and 2).

## Reproduce

```bash
.venv-coreml/bin/python deployment/ios/export_coreml.py model1_lraspp_512 model2_yolov8s_640 model2_yolov8s_480x640
.venv-coreml/bin/python deployment/ios/verify_coreml.py model1_lraspp_512 --images <list> --out results/ios/models12_parity_v1
.venv-coreml/bin/python deployment/ios/verify_coreml.py model2_yolov8s_480x640 --images <list> --out results/ios/models12_parity_v1
```
The lists here name repository-relative frame files (`artifacts/recordings/derived/<session>_every1s/f<frame_id>.jpg`,
extracted with `ffmpeg -hwaccel videotoolbox -vf "select=not(mod(n\,30)),transpose=1" -q:v 2`, renamed by frame id).
