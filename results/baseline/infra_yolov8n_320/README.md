# Baseline Model B — yolov8n, 320 px input (infrastructure detector)

Trained 2026-11-28 on an RTX 5060 Ti with `run_gpu_training.bat`
(`train/train_infra.py --epochs 80 --device 0 --batch 32`, imgsz 320, patience 15, `fliplr=0`).
Early-stopped at epoch 78; best epoch 63; 12.4 min total.

**Paths since the 2026-11-28 refactor.** The training script is now
`models/baseline/train_infra.py` and the batch file is `scripts/windows/run_gpu_training.bat`.
The weights are no longer tracked: `weights.yaml` in this folder records their SHA-256 and the
commit that holds them. `python scripts/restore_baseline_weights.py` puts them at
`artifacts/weights/baseline/infra_yolov8n_320/best.pt`, which `configs/runtime/desktop.yaml`
loads. `args.yaml` is the unmodified ultralytics record, so its paths are from the original machine.

## Test split (273 images, never used for training or model selection)

| Class | Precision | Recall | AP50 | AP50-95 |
|---|---|---|---|---|
| all | 0.876 | 0.827 | 0.829 | 0.549 |
| aps_button | 0.697 | 0.649 | 0.598 | 0.200 |
| ped_walk | 0.986 | 0.921 | 0.927 | 0.648 |
| ped_dont_walk | 0.912 | 0.822 | 0.844 | 0.561 |
| crosswalk | 0.910 | 0.918 | 0.948 | 0.786 |

GPU inference: 1.3 ms per image at 320 px (RTX 5060 Ti, PyTorch, batch 1).

Validation (633 images, best epoch): all AP50 0.806, AP50-95 0.539.

Files: `results.csv` (per-epoch losses and val metrics), `results.png` (training curves),
`BoxPR_curve.png`, `confusion_matrix_normalized.png`, `val_batch0_*` (labels vs predictions),
`args.yaml` (exact training arguments).
