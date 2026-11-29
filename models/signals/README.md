# Model 2: signals and infrastructure

**Owner:** pending team confirmation (see `CONTRIBUTING.md`). **Status:** not started. Data prepared; baseline precursor exists.

## Responsibility

- Pedestrian WALK / DON'T WALK recognition.
- APS / pedestrian pushbutton localization.
- Optional: vehicle traffic-signal recognition.

Runs at a context-dependent frequency (more often near a crossing), with periodic fallback
monitoring when no crossing context is present.

| | |
|---|---|
| Agreed | separate subsystem; context-dependent frequency with periodic fallback |
| Initial approach | YOLOv8n |
| Open | input resolution; single- vs two-stage; box granularity (`--nested-policy`); whether to drop `ped_countdown` from v1; whether pushbuttons share the network with signals or need their own data/model |

## Starting points

- **Baseline precursor:** baseline Model B (`models/baseline/`) already detects `aps_button`,
  `ped_walk`, `ped_dont_walk` (test AP50 0.598 / 0.927 / 0.844). Use it as the comparison point.
- **Prepared data:** `$PED_ASSIST_DATA_ROOT/prepared/traffic_signals/yolo_v1/data.yaml`, an 8-class
  ontology (`configs/datasets/ontology.yaml`, `traffic_signals`). This set contains **no pushbutton
  data**; the pushbutton source is the baseline's Roboflow set (`configs/datasets/baseline_sources.yaml`).
- **Evaluation:** PTL is image-level only, so use it for signal-state evaluation, never for boxes.
  `evaluation/benchmarks/ptl_signal_eval.py` reports accuracy, reject rate and the dangerous error
  (WALK predicted when the truth is DON'T WALK).

Read `docs/datasets/DATASET_REPORT.md` §7.1, §8.2 and §9 before training. Partial labels across
sources need per-source class-loss masking (`annotated_classes_by_source` in the prepared `data.yaml`).

## Planned files

`model.py`, `dataset.py`, `train.py`, `evaluate.py`, `export.py`. Add each one when it is
implemented. Training outputs go to `artifacts/runs/`; results summaries go to `results/signals/`.
