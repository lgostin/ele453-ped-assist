# Baseline: two-model system (experimental reference)

The system as it stood on 2026-11-28, before the three-subsystem architecture. It stays runnable
and reproducible as the **experimental baseline** that the new subsystems are compared against.
Do not change its behaviour; build new work in `models/context`, `models/signals` or `models/hazards`.

| Baseline model | What | Weights | Becomes |
|---|---|---|---|
| Model A (`role: hazard`) | COCO-pretrained `yolov8n.pt`, keeps person, car, bus, truck, motorcycle, bicycle. Not trained. | auto-downloaded by ultralytics | Model 3A (obstacles) |
| Model B (`role: infra`) | `yolov8n` fine-tuned at 320 px on `aps_button, ped_walk, ped_dont_walk, crosswalk` | `artifacts/weights/baseline/infra_yolov8n_320/best.pt` | Model 2 (signals, APS) + Model 1 (crosswalk) |

Test split (273 images): mAP50 0.829, mAP50-95 0.549. Per-class numbers, curves and the exact
training arguments are in [`results/baseline/infra_yolov8n_320/`](../../results/baseline/infra_yolov8n_320/).

## Reproduce

```powershell
python scripts/restore_baseline_weights.py            # weights from git history, SHA-256 checked
python run.py --source <video|folder|0> --out demo.mp4   # demo, configs/runtime/desktop.yaml
```

Retrain from scratch (requires the baseline data; see `data/README.md`):

```powershell
python data/download/download.py                      # needs $env:ROBOFLOW_API_KEY
python data/preparation/merge_baseline.py             # -> <data root>/baseline/merged
python models/baseline/train_infra.py --epochs 80 --device 0 --batch 32   # -> artifacts/runs/infra
```

Or double-click `scripts/windows/run_gpu_training.bat` (venv + CUDA 12.8 PyTorch + tests + training).
`train_infra.py` sets `fliplr=0.0` on purpose, because mirroring would swap left/right cues.
The merged set is rebuilt deterministically from the same sources, but Roboflow `version: null`
means "latest", so pin versions in `configs/datasets/baseline_sources.yaml` before relying on an exact rebuild.

Related baseline tools: `evaluation/benchmarks/ptl_signal_eval.py` (PTL unseen-city signal
evaluation), `deployment/coral/export_edgetpu.py` (INT8 / Edge TPU export),
`scripts/windows/run_compare.bat` and `run_ptl.bat`.
