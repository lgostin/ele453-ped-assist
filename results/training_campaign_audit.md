# Training campaign audit (Models 1 / 2 and the baseline; Lola's desktop)

Built 1 December 2026 from every run directory (`artifacts/runs/signals/*`, `artifacts/runs/context/*`, `runs/*`),
each run's `args.yaml` and `results.csv` / `history.csv`, the evaluation `metrics.json` files and the launcher logs
(`logs/*status.txt`, log file times). GPU for every run: NVIDIA GeForce RTX 5060 Ti (the only GPU on this machine;
`device: 0` in every `args.yaml`). YOLO durations are the cumulative `time` column of `results.csv`, which agrees with
the launcher status windows to within a few minutes (e.g. deployed run 6,841 s vs window 00:17:38–02:13:08 = 6,930 s);
Model 1 durations are the gap between log file times and include data loading. Evaluation, data preparation, audits
and replays are not training time and are not counted.

## Reconciliation: 1.9 h vs 10–12 h

| | GPU training time |
|---|---|
| Final selected Model 2 run (`yolov8s_640_masked_v2`) | **1.9 h** (6,841 s) |
| All Model 2 runs (6) | **9.3 h** (33,434 s) |
| All detector runs including the earlier baseline (6 + 4) | 10.4 h |
| Plus the fine-tunes (smoke test, F1, F2) | 10.7 h |
| All training runs including Model 1 (17) | **13.7 h** (three Model 1 durations approximate) |

The 1.9 h reported earlier was only the run that produced the deployed checkpoint. Lola's 10–12 h matches the whole
Model 2 campaign plus the baseline runs; the wall clock was longer because evaluations and data builds ran between runs.

## Correction (2 December 2026)

The deployed Model 2 checkpoint (`yolov8s_640_masked_v2/weights/best.pt`) is from **epoch 116**, not 108. Ultralytics
8.4.220 keeps `best.pt` at the best validation **mAP50-95** (`DetMetrics.fitness`, weights [0, 0, 0, 1]); epoch 108 is
only the peak validation mAP50. The early stop agrees: patience 30 after epoch 116 ends training at epoch 146
(`artifacts/runs/signals/yolov8s_640_masked_v2/args.yaml`, `results.csv`). The same rule matches the stop epoch of every
run below. Campaign totals in the reconciliation table were re-summed from `results.csv` and now include the
fine-tunes and all four Model 1 runs.

## Model 2 runs (signals + APS pushbutton, YOLOv8, per-source class-loss masking)

Datasets: `signals_aps_v1` = Roboflow pedestrian light 853 / 127 / 119, TLoNY 127 / 23 / 0, pushbutton crops
1,748 / 288 / 101 (train / val / test; 2,728 / 438 / 220). `signals_aps_v2` = v1 sources + UCI pedestrian signals,
Roboflow imagelable (rf_pedtl) and Combined Proj pole buttons: 5,684 / 993 / 632 images. Validation mAP50 = best epoch
of the training run on that run's own val split; test columns = `evaluate.py` per-source test mAP50 (TLoNY: val)
and the PTL image-level check (609 unseen images).

| Run | Purpose | Data | Model, input | Epochs (set) | Duration | Best val mAP50 (epoch); selected checkpoint epoch | Test mAP50: Roboflow / pushbutton / Combined | PTL lit accuracy, unsafe GO | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| `yolov8n_640_masked` (29 Nov) | Model 2 v1, first masked training | aps_v1 | YOLOv8n, 640 | 75 (150, early stop) | 16 min | 0.392 (48); 45 | 0.791 / 0.692 / – | 12.8 % (87 % unknown), 1/280 | Superseded by v2 |
| `yolov8n_640_masked_v2` (29 Nov) | Model 2 v2: more data (UCI, imagelable, Combined) | aps_v2 | YOLOv8n, 640 | 126 (150) | 75 min | 0.476 (96); 96 | 0.792 / 0.705 / 0.636 | 95.5 %, 1/280 | Rejected in the sweep |
| `yolov8s_640_masked_v2` (30 Nov) | Sweep: larger model | aps_v2 | YOLOv8s, 640 | 146 (150) | **114 min** | 0.520 (108); **116** | 0.793 / **0.759** / **0.799** | **96.8 %**, 1/280 | **Selected, deployed** (sha256 76159fc4…) |
| `yolov8n_832_masked_v2` (30 Nov) | Sweep: larger input | aps_v2 | YOLOv8n, 832 | 150 (150) | 110 min | 0.523 (97); 140 | 0.794 / 0.706 / 0.705 | 95.9 %, 1/280 | Rejected |
| `yolov8s_832_masked_v2` (30 Nov) | Sweep: larger model and input | aps_v2 | YOLOv8s, 832 | 120 (150) | 147 min | 0.558 (90); 90 | **0.817** / 0.705 / 0.633 | 96.6 %, 1/280 | Rejected |
| `yolov8s_640_anchor_v2` (30 Nov) | v3 candidate: corrected per-anchor loss mask, mosaic off | aps_v2 | YOLOv8s, 640 | 122 (150) | 95 min | 0.425 (92); 92 | 0.731 / 0.672 / 0.708 | 96.4 %, 1/280 | Rejected (lower Roboflow and pushbutton AP); kept on `feat/signals-v3-anchor-loss` |
| `ft_smoke_f1` (1 Dec) | Smoke test of the fine-tune scripts, from the deployed checkpoint | aps_v2 + 398 mined iPhone frames (6,082 train) | YOLOv8s, 640, backbone frozen | 2 (2) | 2 min | 0.501 (2); 2 | not evaluated | not evaluated | Not a candidate; preserved separately |

Selection: the run directories hold metrics, not a written rationale. On the recorded numbers the deployed run is the
best on pushbuttons (0.759) and Combined Proj buttons (0.799) and on PTL lit accuracy (96.8 %), and uses the 640 px
input that matches the phone's 480 × 640 letterbox; `yolov8s_832` is better on the Roboflow and TLoNY signal tests
(0.817, 0.319) but worse on both button sets. Validation mAP50 is not comparable across v1 / v2 (different val splits).

## Baseline runs (old two-model system, `datasets/merged`: 4,270 / 633 / 273 images; aps_button, ped_walk, ped_dont_walk, crosswalk)

| Run | Purpose | Model, input | Epochs (set) | Duration | Best val mAP50 (epoch) | Outcome |
|---|---|---|---|---|---|---|
| `infra` (28 Nov) | Baseline infrastructure detector | YOLOv8n, 320 | 78 (80) | 12 min | 0.809 (70) | Frozen as the comparison baseline (`results/baseline/`) |
| `cmp_n416` (28 Nov) | Input-size comparison | YOLOv8n, 416 | 79 (80) | 15 min | 0.820 (69) | Comparison only |
| `cmp_n640` (28 Nov) | Input-size comparison | YOLOv8n, 640 | 80 (80) | 29 min | 0.858 (77) | Comparison only |
| `cmp_s320` (28 Nov) | Model-size comparison | YOLOv8s, 320 | 60 (80), failed | 11 min | 0.822 (58) | Failed, not used |

A 3-epoch, 20 % setup check before `infra` left no results and is not counted.

## Model 1 runs (crosswalk segmentation, LR-ASPP MobileNetV3; for completeness)

| Run | Input | Epochs | Duration (approx.) | Best val IoU (epoch) | Test IoU | Outcome |
|---|---|---|---|---|---|---|
| `lraspp_mbv3_all_384` (29 Nov) | 384 | 40 | 18 min | 0.895 (24) | 0.864 (seg v1 test) | Superseded |
| `lraspp_mbv3_all_384_v2` (29 Nov) | 384 | 40 | 25 min | 0.849 (28) | 0.861 | Rejected |
| `lraspp_mbv3_all_512_v2` (30 Nov) | 512 | 60 | 57 min | 0.850 (38) | 0.856 | **Selected, deployed** (sha256 d6bf7675…) |
| `lraspp_mbv3_all_640_v2` (30 Nov) | 640 | 60 | 79 min | 0.849 (52) | 0.858 | Rejected |

## Data provenance of the smoke test

The 398 mined frames came from the two 30 November development walks: 221 from 20261130-185958 (night) and 177 from
20261130-151440 (day). Any model trained on them (including `ft_smoke_f1`) cannot be validated on those recordings;
they stay outside git.

## Fine-tunes from the deployed checkpoint (`models/signals/finetune.py`; backbone frozen, mosaic off)

| Run | Data (train listings; unique) | Epochs (set) | Duration | Selected epoch | Outcome |
|---|---|---|---|---|---|
| `ft_f1_v1` (1 Dec) | aps_v2 + 381 hard negatives (6,065; 6,065) | 11 (30, patience 10) | 6.8 min | 1 (best mAP50-95) | Closed, negative result |
| `ft_f2_v1` (2 Dec) | aps_v2 + 381 hard negatives + 162 positives ×3 (6,551; 6,227) | 20 (20) | 11.4 min | 20 (`last.pt`, fixed before evaluation) | Provisional experiment; see `docs/experiments/2026-12-02-m2-f1-f2.md` |

## Deployed Model 1 details (`lraspp_mbv3_all_512_v2`)

seg_v2 tier "all": 6,491 / 1,192 / 1,172 train / val / test images (all unique, `logs/r3_1_m1_train.log`); 60 / 60
epochs; checkpoint at the best validation crosswalk IoU, epoch 38 (0.8496); batch 16 (train.py default), mixed
precision (autocast + GradScaler), torchvision `LRASPP_MobileNet_V3_Large_Weights.DEFAULT` with a 2-class head, lr 5e-4.
Duration about 57 min (launcher start 23:20:11 in `logs/r3_status.txt` to `history.csv` written 00:16:40; includes the
image cache build and per-epoch validation; no per-epoch timestamps). The other Model 1 durations come from file
modification times and are approximate.
