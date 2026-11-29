# Repository migration, 2026-11-28

Reorganization of `ele453-ped-assist` from the two-model layout to the three-subsystem layout,
plus integration of the separate `IMGVID_Final` dataset workspace. Behaviour is unchanged.

## Preservation

| What | Where |
|---|---|
| Pre-refactor state (two-model baseline, weights tracked) | commit `49256e1` (= `main` = `origin/main` = `integration/dataset-engineering`), annotated local tag **`baseline/two-model-v1`** |
| Refactor | local branch `refactor/repository-structure` |
| Baseline weights | blob in `49256e1:results/infra_yolov8n_320/best.pt`; SHA-256 in `results/baseline/infra_yolov8n_320/weights.yaml`; restore with `scripts/restore_baseline_weights.py` |
| IMGVID_Final workspace | untouched; its code was copied, not moved |

## Original structure (commit 49256e1)

```text
README.md  HANDOFF.md  CLAUDE.md  requirements.txt  .gitignore
run.py  run_gpu_training.bat  run_compare.bat  run_ptl.bat  push_to_github.bat
configs/pipeline.yaml  configs/pipeline_coral.yaml
data/__init__.py  data/download.py  data/merge_datasets.py  data/sources.yaml
docs/proposal/{Final Video and Image processing project.pdf, proposal_slides.md}
eval/ptl_signal_eval.py
ped_assist/{__init__,alerts,detectors,geometry,phrases,sources,speech,tracker,types,viz}.py
results/infra_yolov8n_320/{README.md, args.yaml, best.pt, results.csv, *.png, val_batch0_*.jpg}
tests/__init__.py  tests/test_alerts.py
tools/contact_sheet.py
train/export_edgetpu.py  train/train_infra.py
```

External workspace `IMGVID_Final` (not a git repository):
`configs/{datasets,ontology}.yaml`, `scripts/{audit_datasets,make_contact_sheets,make_figures,prepare_crossing_context,prepare_traffic_signals,verify_prepared}.py`,
`scripts/imgvid/{common,dedup,export,imagescan,ontology,parsers,splits,validate,viz}.py`,
`scripts/tests/test_imgvid.py`, `reports/DATASET_REPORT.md`, `reports/audit/`, `reports/figures/`,
`datasets/` (originals), `prepared/` (hard-linked training views).

## File mapping

Moved with `git mv` (history follows):

| From | To | Changes |
|---|---|---|
| `ped_assist/types.py` | `ped_assist/contracts/types.py` | none |
| `ped_assist/detectors.py` | `ped_assist/perception/detectors.py` | imports, docstring |
| `ped_assist/tracker.py` | `ped_assist/tracking/iou_tracker.py` | imports |
| `ped_assist/geometry.py` | `ped_assist/geometry/image_zones.py` | imports |
| `ped_assist/alerts.py` | `ped_assist/alerts/manager.py` | imports |
| `ped_assist/phrases.py` | `ped_assist/alerts/phrases.py` | none |
| `ped_assist/speech.py` | `ped_assist/feedback/speech.py` | imports |
| `ped_assist/viz.py` | `ped_assist/feedback/debug_overlay.py` | none |
| `ped_assist/sources.py` | `ped_assist/acquisition/sources.py` | imports |
| `run.py` | `ped_assist/pipeline.py` | imports, default config path; new 10-line `run.py` calls it |
| `train/train_infra.py` | `models/baseline/train_infra.py` | data default → data root; output `runs/` → `artifacts/runs/`; ultralytics imported after arg parsing |
| `train/export_edgetpu.py` | `deployment/coral/export_edgetpu.py` | output `models/` → `artifacts/exports/`; data default → data root |
| `eval/ptl_signal_eval.py` | `evaluation/benchmarks/ptl_signal_eval.py` | docstring paths |
| `tools/contact_sheet.py` | `data/audit/contact_sheet.py` | docstring |
| `data/download.py` | `data/download/download.py` | raw dir → `<data root>/baseline/raw`; config path |
| `data/merge_datasets.py` | `data/preparation/merge_baseline.py` | raw/out defaults → `<data root>/baseline/{raw,merged}`; config path |
| `data/sources.yaml` | `configs/datasets/baseline_sources.yaml` | header; Ampel `path:` removed (defaults under raw/) |
| `configs/pipeline.yaml` | `configs/runtime/desktop.yaml` | Model B weights → `artifacts/weights/baseline/infra_yolov8n_320/best.pt` |
| `configs/pipeline_coral.yaml` | `configs/runtime/coral.yaml` | `models/*.tflite` → `artifacts/exports/` |
| `tests/test_alerts.py` | `tests/runtime/test_alerts.py` | imports |
| `results/infra_yolov8n_320/` | `results/baseline/infra_yolov8n_320/` | README note; `best.pt` untracked (next row) |
| `HANDOFF.md` | `docs/decisions/2026-11-28-baseline-handoff.md` | historical header |
| `run_*.bat` | `scripts/windows/run_*.bat` | `cd` to the repo root relative to the file; new paths; logs → `artifacts/logs` |

Untracked or removed:

| File | Why |
|---|---|
| `results/infra_yolov8n_320/best.pt` | model binaries are not tracked; still in history, checksummed, restorable |
| `push_to_github.bat` | one-off script that ran `git add -A`, committed and pushed. It was dangerous with the no-push policy, and on another machine its hard-coded `cd` would fail and it would commit from the wrong folder. Preserved in the tag. |

Integrated from `IMGVID_Final` (copied):

| From | To |
|---|---|
| `scripts/imgvid/common.py` | `data/common.py` (+ data root; configs read from the repo) |
| `scripts/imgvid/parsers.py` | `data/adapters/parsers.py` |
| `scripts/imgvid/{imagescan,validate,dedup,viz}.py`, `scripts/{audit_datasets,make_contact_sheets,make_figures,verify_prepared}.py` | `data/audit/` |
| `scripts/imgvid/{ontology,splits,export}.py`, `scripts/prepare_{traffic_signals,crossing_context}.py` | `data/preparation/` |
| `scripts/tests/test_imgvid.py` | `tests/data/test_dataset_tooling.py` |
| `configs/datasets.yaml` | `configs/datasets/sources.yaml` |
| `configs/ontology.yaml` | `configs/datasets/ontology.yaml` |
| `reports/DATASET_REPORT.md` | `docs/datasets/DATASET_REPORT.md` (location note + paths) |
| `reports/figures/*.png` (7) | `docs/datasets/figures/` |
| `reports/audit/` small tables, `reports/verify_prepared.json`, `prepared/*/stats.json`, prepared `data.yaml` | `data/manifests/` |
| `scripts/README.md` | merged into `data/README.md` |

Code changes in the integrated tooling are limited to import paths, the repo-root `sys.path`
bootstrap in entry scripts, and `common.py`'s path constants. `IMGVID_ROOT` is replaced by `PED_ASSIST_DATA_ROOT`.

New: `ARCHITECTURE.md`, `CONTRIBUTING.md`, `pyproject.toml`, `docs/decisions/0001–0006`,
`docs/datasets/README.md`, `docs/proposal/baseline_vs_proposal.md` (sections moved from the old README),
`models/{baseline,context,signals,hazards}/README.md`, `deployment/coral/README.md`, `data/README.md`,
`results/baseline/infra_yolov8n_320/weights.yaml`, `scripts/restore_baseline_weights.py`, `tests/data/test_data_root.py`.

## Deviations from the requested target structure

| Requested | Done | Why |
|---|---|---|
| `configs/models/{context,signals,hazards}.yaml` | not created | No training or runtime code reads per-model configs yet; empty or speculative configs would drift. The baseline's model settings live in `configs/runtime/*.yaml` and `results/baseline/*/args.yaml`. Add each one with its subsystem's `train.py`. |
| `configs/runtime/iphone.yaml`, `deployment/{desktop,ios}/` | not created | No iOS code or export exists. The desktop target needs only `configs/runtime/desktop.yaml` and `run.py`. |
| `ped_assist/scheduler/` | not created | No scheduler exists (the baseline runs every model every frame) and its design is open (ADR 0004). |
| `models/<subsystem>/{model,dataset,train,evaluate,export}.py` | README only | No models implemented yet; placeholders were explicitly not wanted. |
| `evaluation/{integration,visualization}/`, `tests/{models,integration}/`, `results/{context,signals,hazards,system}/`, `docs/final_report/` | not created | Nothing to put in them yet (git cannot track empty folders). The conventions are in `CONTRIBUTING.md`. |
| — | `models/baseline/` added | The baseline training code had to live somewhere. It is neither Model 1 nor Model 2, and it mirrors `results/baseline/`. |
| — | `ped_assist/acquisition/` added | Frame acquisition is a shared-runtime responsibility with existing code. |
| `configs/datasets/sources.yaml` | registry of the new datasets; baseline sources in `baseline_sources.yaml` | The two files describe different datasets and schemas; merging them would change the baseline. |
| `artifacts/` subfolders | created locally only when used | `artifacts/` is git-ignored. |
