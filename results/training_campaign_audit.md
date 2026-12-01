# Training campaign audit (all runs on Lola's desktop, RTX 5060 Ti)

Built 1 December 2026 from every run folder under `artifacts/runs/` and `runs/` and the launcher logs in `logs/`.
YOLO times are the `time` column of each run's `results.csv` (cumulative seconds, checked against the launcher
status windows); Model 1 times are the gap between the previous step's log and the training log (file times), so
they include data loading and are approximate. Evaluation, data preparation and replays are not counted, nor the
3-epoch, 20 % smoke run of the first baseline setup (28 Nov, a few minutes, no results kept).

**Totals: 15 training runs, 13.4 GPU hours** (10.4 h detector runs, 3.0 h Model 1 runs).

## Detector runs (baseline and Model 2, YOLOv8)

| Experiment | Run | Model | Data | Image size | Epochs set (run) | GPU time | Date |
|---|---|---|---|---|---|---|---|
| Baseline (old 2-model system) | `infra n320 full run` | yolov8n | datasets/merged (baseline) | 320 | 80 (78 run) | 12 min | 28 Nov |
| Baseline size comparison | `cmp_n416` | yolov8n | datasets/merged | 416 | 80 (79) | 14 min | 28 Nov |
| Baseline size comparison | `cmp_n640` | yolov8n | datasets/merged | 640 | 80 (80) | 29 min | 28 Nov |
| Baseline size comparison | `cmp_s320 (failed at the end)` | yolov8s | datasets/merged | 320 | 80 (60) | 11 min | 28 Nov |
| Model 2 v1 | `yolov8n_640_masked` | yolov8n | signals_aps_v1 (2,728 train) | 640 | 150 (75, early stop) | 16 min | 29 Nov |
| Model 2 v2 | `yolov8n_640_masked_v2` | yolov8n | signals_aps_v2 (5,684 train) | 640 | 150 (126) | 75 min | 29 Nov |
| Model 2 round 3 | `yolov8s_640_masked_v2 (deployed)` | yolov8s | signals_aps_v2 | 640 | 150 (146) | 114 min | 30 Nov |
| Model 2 round 3 | `yolov8n_832_masked_v2` | yolov8n | signals_aps_v2 | 832 | 150 (150) | 110 min | 30 Nov |
| Model 2 round 4 | `yolov8s_832_masked_v2` | yolov8s | signals_aps_v2 | 832 | 150 (120) | 147 min | 30 Nov |
| Model 2 v3 candidate (not adopted) | `yolov8s_640_anchor_v2` | yolov8s | signals_aps_v2 | 640 | 150 (122) | 95 min | 30 Nov |
| Model 2 fine-tune smoke test | `ft_smoke_f1` | yolov8s (from deployed) | signals_ft_f1 (6,082 train) | 640 | 2 (2) | 2 min | 1 Dec |
| **Total** | | | | | | **10.4 h** | |

## Model 1 runs (LR-ASPP MobileNetV3 crosswalk segmentation)

| Experiment | Run | Data | Image size | Epochs | GPU time (approx.) | Date |
|---|---|---|---|---|---|---|
| Model 1 v1 | `lraspp_mbv3_all_384` | crossing_context seg v1 | 384 | 40 | 18 min | 29 Nov |
| Model 1 v2 | `lraspp_mbv3_all_384_v2` | seg v2 | 384 | 40 | 25 min | 29 Nov |
| Model 1 round 3 | `lraspp_mbv3_all_512_v2 (deployed)` | seg v2 | 512 | 60 | 57 min | 30 Nov |
| Model 1 round 4 | `lraspp_mbv3_all_640_v2` | seg v2 | 640 | 60 | 79 min | 30 Nov |
| **Total** | | | | | **3.0 h** | |

## Deployed checkpoints

- **Model 2:** `yolov8s_640_masked_v2/best.pt` (sha256 76159fc4…), from the round-3 run on 30 November (00:17–02:13): YOLOv8s, 640 px, signals_aps_v2, 146 of 150 epochs (early stop, patience 30); best validation mAP50 0.520 at epoch 108. That single run took 1.9 h; it is one of 11 detector runs.
- **Model 1:** `lraspp_mbv3_all_512_v2/best.pt` (sha256 d6bf7675…), round 3, 512 px, 60 epochs, about 57 min.

The 1.9 h previously reported was the deployed Model 2 run alone. The whole campaign (baseline comparisons, Model 2 v1–v3, the 640 / 832 px and n / s sweeps, four Model 1 runs) is about 13.4 GPU hours, consistent with the 10–12 h of training remembered by the team. Wall-clock time was longer: evaluations, data audits and dataset builds ran between the training steps.
