# Edge-Accelerated Pedestrian Crossing Assistance

ELE 453/653 Image and Video Processing, final project, Syracuse University.
**Team:** Lola Gostin and Daniel Mejia.

A camera pipeline that helps a visually impaired pedestrian at a street crossing. It locates the
APS / pedestrian pushbutton, reads the pedestrian signal (WALK / DON'T WALK / uncertain), and
announces only path-relevant obstacles. It runs on a laptop CPU or a desktop GPU; a Coral Edge TPU
configuration is written but not yet tested.

> **Safety rule (enforced in code).** The system reports what it sees and when it is unsure. It
> never says or implies that a road is "clear", "safe" or has "no cars". Every sentence it can
> speak is listed in `ped_assist/alerts/phrases.py`; anything else raises an error, and tests check this.

## Architecture in one paragraph

Three independently developed perception subsystems feed a shared runtime (details and open
decisions: [`ARCHITECTURE.md`](ARCHITECTURE.md)):

- **Model 1, crossing context:** lightweight and periodic. Initial approach: MobileNetV3 segmentation.
- **Model 2, signals and infrastructure:** WALK / DON'T WALK, APS pushbutton, optional vehicle signals. Initial approach: YOLOv8n.
- **Model 3, environmental perception:** always on. 3A is a COCO YOLO obstacle detector; 3B is an optional ground-hazard model; plus spatial interpretation.

The shared runtime handles frame acquisition, dynamic scheduling, tracking, spatial geometry,
deterministic alert prioritization and speech.

**Status (2026-11-28).** The repository has just been reorganized for this architecture. What
runs today is the **two-model baseline**, preserved as the experimental reference:

```
frame ─► Model A (COCO yolov8n: people, vehicles) ─┐
      └► Model B (button, WALK, DON'T WALK,        ├─► IoU tracker ─► alert logic ─► speech queue
                  crosswalk)                       ─┘  (3-frame confirm)  (APS → signal → hazards)
```

Models 1, 2 and 3B are not implemented yet. Their data are prepared (`docs/datasets/`).

## Repository layout

```text
README.md, ARCHITECTURE.md, CONTRIBUTING.md, CLAUDE.md
pyproject.toml, requirements.txt
run.py                      baseline demo entry point (→ ped_assist/pipeline.py)
configs/
  datasets/                 sources.yaml (dataset registry), ontology.yaml (class mappings),
                            baseline_sources.yaml (baseline Roboflow sources)
  runtime/                  desktop.yaml (baseline, CPU/GPU), coral.yaml (Edge TPU, untested)
ped_assist/                 shared runtime
  contracts/                Detection, Track, Frame, Alert
  perception/               detector backends: ultralytics (CPU/GPU/tflite), pycoral
  acquisition/              video / webcam / image-folder frames with repeatable timestamps
  tracking/                 IoU tracker (3-frame confirmation)
  geometry/                 left/ahead/right zones, distance proxy, walking corridor
  alerts/                   alert prioritization + phrases.py (the only speakable sentences)
  feedback/                 speech queue; debug overlay
  pipeline.py               main loop: frames → detectors → tracker → alerts → speech + metrics
models/
  baseline/                 two-model baseline: train_infra.py (Model B)
  context/ signals/ hazards/   Models 1, 2, 3 (README: scope, data, owner; code to come)
data/                       dataset code (data live outside the repo; see data/README.md)
  download/ adapters/ audit/ preparation/ manifests/
evaluation/benchmarks/      ptl_signal_eval.py (signal state on an unseen city)
deployment/coral/           export_edgetpu.py + Coral notes
scripts/                    restore_baseline_weights.py; windows/*.bat (GPU training, comparisons, PTL)
tests/                      runtime/ (alert logic), data/ (dataset tooling)
results/baseline/           baseline metrics, curves, training args, weights checksum
docs/                       proposal/ (historical), datasets/ (inventory + audit report),
                            decisions/ (architecture decision records), architecture/ (migration record)
artifacts/                  NOT tracked: weights/, exports/, runs/, logs/ (and default data root)
```

## Installation (Windows, PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
# NVIDIA RTX 50-series needs PyTorch built for CUDA 12.8+ (install it before requirements):
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest -q
```

CPU-only machines can skip the PyTorch line; `ultralytics` installs a CPU build. Optional extras:
`roboflow` (baseline downloads), `pyttsx3` (laptop speech), `tflite-runtime` (Coral).

## Data configuration

Datasets are **not** in the repository. Each developer points the code at their own copy:

```powershell
$env:PED_ASSIST_DATA_ROOT = "G:/Projects/IMGVID_Final"     # this session
setx PED_ASSIST_DATA_ROOT "G:/Projects/IMGVID_Final"       # permanently (new windows)
```

If it is unset, the root is `artifacts/datasets/` inside the repo. The layout under the root,
the dataset commands and the hard-link caveat are in [`data/README.md`](data/README.md).
The dataset inventory and the full audit are in [`docs/datasets/`](docs/datasets/).

## Running the baseline

```powershell
python scripts/restore_baseline_weights.py              # trained Model B weights from git history, SHA-256 checked
python run.py --source my_walk.mp4 --out debug.mp4      # any video; also: an image folder, or 0 for a webcam
```

`run.py` prints each alert as it is spoken, writes `alerts.csv` and `alerts_summary.json` (FPS,
latency per model, alerts per minute, repeats within 10 s, loaded and missing models), and with `--out` writes an
annotated video. A model whose weights file is missing is skipped with a warning and listed under `models_missing`:
that run has none of its detections or alerts.
The COCO `yolov8n.pt` downloads automatically on first use. Other entry points:

| Task | Command |
|---|---|
| Retrain baseline Model B | `python models/baseline/train_infra.py --epochs 80 --device 0 --batch 32` (or `scripts/windows/run_gpu_training.bat`) |
| Input/model-size comparison | `scripts/windows/run_compare.bat` → `artifacts/runs/cmp_*` |
| Signal state on PTL (unseen city) | `python evaluation/benchmarks/ptl_signal_eval.py --weights ... --images ... --csv ...` (or `scripts/windows/run_ptl.bat`) |
| Rebuild baseline data | see `data/README.md` → `<data root>/baseline/merged` |
| Edge TPU export + Coral | [`deployment/coral/README.md`](deployment/coral/README.md) |

### What was verified after the 2026-11-28 reorganization

On this machine, without `ultralytics` or `pytest` installed (installing them was out of scope):

| Check | Result |
|---|---|
| Alert-logic tests (13) | pass (run through a minimal pytest stand-in) |
| Dataset-tooling tests (19 integrated + 3 new) | pass (`unittest`) |
| Every `ped_assist` / `data` module imports | pass |
| Dataset parsing against the real data root (6 datasets, 15,521 samples) | identical to the pre-move code |
| `run.py` end to end (desktop and Coral configs) with a stub detector | same summary as before the move |
| `--help` of every entry point | pass, except `make_figures.py` / `verify_prepared.py`, which take no arguments |
| Baseline weights restore + SHA-256 | pass |
| Real inference, training, export | **not run** (needs `ultralytics`) |

## Baseline results

Model B on the held-out test split (273 images):

| Class | Precision | Recall | AP50 | AP50-95 |
|---|---|---|---|---|
| **all** | 0.876 | 0.827 | **0.829** | 0.549 |
| aps_button | 0.697 | 0.649 | 0.598 | 0.200 |
| ped_walk | 0.986 | 0.921 | 0.927 | 0.648 |
| ped_dont_walk | 0.912 | 0.822 | 0.844 | 0.561 |
| crosswalk | 0.910 | 0.918 | 0.948 | 0.786 |

yolov8n at 320 px input: 3.1 M parameters, 8.6 GFLOPs, 1.3 ms/image on an RTX 5060 Ti.
Details: [`results/baseline/infra_yolov8n_320/`](results/baseline/infra_yolov8n_320/).

Definitions: precision $P = \frac{TP}{TP+FP}$ and recall $R = \frac{TP}{TP+FN}$, where a detection
is a true positive (TP) if its box overlaps a labelled box with IoU $\ge 0.5$; FP counts false
detections and FN counts missed objects. AP50 is the area under the precision–recall curve at that
IoU threshold. AP50-95 averages AP over the IoU thresholds $0.50, 0.55, \dots, 0.95$.

How the baseline compares with the original proposal, and its known limitations:
[`docs/proposal/baseline_vs_proposal.md`](docs/proposal/baseline_vs_proposal.md).
