# Edge-Accelerated Pedestrian Crossing Assistance

ELE 453/653 Image and Video Processing — final project, Syracuse University.
**Team:** Lola Gostin and Daniel Mejia.

A camera pipeline that helps a visually impaired pedestrian at a street crossing.
It looks for the APS / pedestrian pushbutton first and says where it is
(left / ahead / right), falls back to the pedestrian signal state
(WALK / DON'T WALK / unknown) when no button is found, and announces only
path-relevant people and vehicles. It runs on a laptop CPU or a GPU today; a
Coral Edge TPU configuration is written but not yet tested.

> **Safety rule (enforced in code).** The system reports what it sees and when
> it is unsure. It never says "clear", "safe" or "no cars". Every sentence it can
> speak is listed in `ped_assist/phrases.py`; anything else raises an error, and
> a test checks this.

**Status (2026-11-28):** pipeline, alert logic and tests done; Model B trained on
the desktop GPU (test mAP50 0.829). Model-size/input-size comparison and the
PTL unseen-city evaluation are running. Not done yet: demo video, INT8 /
Edge TPU export, running on the Coral.

```
frame ─► Model A (COCO yolov8n: people, vehicles) ─┐
      └► Model B (ours: button, WALK, DON'T WALK, ├─► IoU tracker ─► alert logic ─► speech queue
                  crosswalk)                       ─┘  (3-frame confirm)  (APS → signal → hazards)
```

---

## What is in this repo

```
README.md                 this file
HANDOFF.md, CLAUDE.md     working notes between work sessions (history of decisions)
docs/proposal/            the original proposal write-up (PDF) and slide text
results/infra_yolov8n_320/ main trained model: best.pt, metrics, training curves
run.py                    main loop: video/camera in → alerts (+ optional annotated video) + metrics summary
configs/
  pipeline.yaml           laptop / GPU configuration (ultralytics backend)
  pipeline_coral.yaml     Coral Edge TPU configuration (untested)
ped_assist/
  detectors.py            model wrappers: ultralytics (CPU/GPU/Edge TPU tflite) and pycoral
  tracker.py              IoU tracker; a track must be seen 3 frames before it can alert
  geometry.py             left/ahead/right zones, box-height distance proxy, walking corridor
  alerts.py               priority logic: APS first → signal fallback → hazards; cooldowns; crowd rule
  phrases.py              the only sentences the system may say (whitelist + banned words)
  speech.py               priority speech queue, drops stale alerts; print / espeak / pyttsx3
  sources.py, viz.py      video input, debug drawing
data/
  sources.yaml            which public datasets are used and how their classes map to ours
  download.py             Roboflow / PTL downloads (API key from ROBOFLOW_API_KEY, never in a file)
  merge_datasets.py       class remap, pushbutton zoom-crops, grouped val split → datasets/merged
train/
  train_infra.py          fine-tune Model B; prints per-class test AP at the end
  export_edgetpu.py       INT8 tflite + Edge TPU compile (Linux x86-64 / Colab only)
eval/
  ptl_signal_eval.py      signal-state accuracy, reject rate and dangerous-error rate on PTL (Shanghai)
tools/contact_sheet.py    image grid for checking labels by eye
tests/test_alerts.py      13 behaviour tests for the alert logic (no model needed)
run_gpu_training.bat      Windows: venv + CUDA 12.8 PyTorch + tests + quick run + full training run
run_compare.bat           Windows: comparison runs (yolov8n @416, @640; yolov8s @320)
run_ptl.bat               Windows: download PTL, then evaluate every trained model on it
```

Not in git (see `.gitignore`): `.venv/`, `datasets/` (~240 MB merged set, rebuilt with
`data/`), `runs/` (full training output), `logs/`, the Roboflow key.

## Results so far

### Model B on the held-out test split (273 images)

| Class | Precision | Recall | AP50 | AP50-95 |
|---|---|---|---|---|
| **all** | 0.876 | 0.827 | **0.829** | 0.549 |
| aps_button | 0.697 | 0.649 | 0.598 | 0.200 |
| ped_walk | 0.986 | 0.921 | 0.927 | 0.648 |
| ped_dont_walk | 0.912 | 0.822 | 0.844 | 0.561 |
| crosswalk | 0.910 | 0.918 | 0.948 | 0.786 |

yolov8n, 320 px input, 3.1 M parameters, 8.6 GFLOPs; 1.3 ms/image on an RTX 5060 Ti.
Details and curves: `results/infra_yolov8n_320/`.

Definitions: precision $P = \frac{TP}{TP+FP}$, recall $R = \frac{TP}{TP+FN}$, where a
detection is a true positive (TP) if its box overlaps a labeled box with
IoU $\ge 0.5$. AP50 is the area under the precision–recall curve at that
IoU threshold; AP50-95 averages AP over IoU thresholds $0.50, 0.55, \dots, 0.95$.

**Pushbutton size.** In the source photos the median button is 1.5 % of the frame
(≈ 4.7 px at 320 input), too small to detect. `merge_datasets.py` crops around each
button at a random 3–5× zoom (imitating a user standing near the pole). After the
crop, the longest side $\max(w,h)\times 320$ of the 1,907 training buttons is
p10 = 11.5 px, median = 18.8 px, p90 = 31.0 px. Pushbutton AP50 went from ≈ 0 in the
3-epoch pipeline check to 0.598 in the full run; its low AP50-95 (0.20) means boxes
are found but not placed tightly.

### Pending

| Item | How |
|---|---|
| Input size / model size vs accuracy and latency | `run_compare.bat` → `runs/cmp_*` |
| Signal state on an unseen city (PTL, Shanghai) | `run_ptl.bat` → `logs/ptl_*.json` |
| False / repeated alerts per minute, FPS | `run.py` on a phone video (summary JSON) |
| Quantization effect (float vs INT8 vs Edge TPU) | `train/export_edgetpu.py` in WSL/Colab, then `yolo val` on each |
| Coral latency | Daniel, with `configs/pipeline_coral.yaml` |

---

## How the result compares with the proposal

The proposal is in `docs/proposal/` (write-up PDF + slide text). Summary:
the **core safety-first pipeline was built as proposed** (APS first → signal
fallback → path-relevant hazards, tracking, a fixed phrase list with no "safe"
statements). The **scope was narrowed** in perception (fewer infrastructure
classes, no segmentation, no OCR), **data** (public only, no Syracuse
collection), and **deployment** (Coral path written but not yet run).

### Built as proposed

| Proposal | What exists |
|---|---|
| Locate the APS / pushbutton as the preferred mode, with directional guidance ("button ahead-right") | `aps_button` class in Model B; frame split into left / ahead / right thirds; "Pedestrian button detected ahead right" |
| Fall back to the pedestrian signal when no APS is confidently found; WALK / DON'T WALK / unknown | `ped_walk`, `ped_dont_walk` classes; state must agree in ≥ 70 % of a 15-frame window, otherwise "Unable to confidently determine pedestrian signal state"; signal is suppressed while a button is being tracked |
| Never infer safety from a missing detection; no "road clear" / "safe to cross" / "no cars present" | Whitelist in `phrases.py` with a banned-word check at import time; speaker refuses anything else; tested |
| Example phrases ("Vehicle detected to your left", "Pedestrian walk signal detected", ...) | Implemented almost word for word; "Aps button" became "Pedestrian button" |
| Crowd handling: call out only people in the walking path; "person ahead", "previously detected person moved left"; one "crowded area ahead" | Walking-corridor test in `geometry.py`; all three behaviours in `alerts.py` and covered by tests |
| Track objects, announce only path-relevant changes; avoid repeats | IoU tracker, 3-frame confirmation, per-track cooldowns, priority speech queue that drops stale alerts |
| Hazard awareness for people, cars, buses, trucks | Model A: pretrained COCO yolov8n (person, car, bus, truck, motorcycle, bicycle), no training |
| Train / fine-tune on a desktop GPU, edge-compatible lightweight detector | yolov8n at 320 px, trained on an RTX 5060 Ti |
| Evaluate APS precision / recall / mAP | Done (table above) |
| Generalization to intersections never seen in training | PTL / ImVisible (Shanghai) used as an unseen-city test set (running) |

### Partly done or changed

| Proposal | What changed and why |
|---|---|
| Detect an upcoming crossing from crosswalk markings, curb ramps, sidewalk ending at the road, signal poles | Only **crosswalk markings** (`crosswalk` class → "Crossing ahead"). No usable public labels for curb ramps / poles in the time available. |
| Distance priority: nearer objects first | Distance is a **proxy from box height** ($h/H$, box height over frame height), not depth. Used for thresholds and priority. |
| ImVisible / PTL as a *training* source for signal states and crosswalk geometry | Used as **test only**. PTL has image-level labels, not boxes, and keeping it out of training gives a clean unseen-city generalization test. |
| Pedestrian-infrastructure datasets (button, sign, curb ramp, crosswalk, signal) | Three Roboflow sets: US pushbuttons (only `PED_PUSHBUTTON` kept from a ~200-class street-asset set), Korean pedestrian signals + zebra crossings, US walk-person / orange-hand signals. Two sources were dropped: one with misaligned crosswalk boxes, and Ampel-Pilot (dead download link). |
| Split train / val / test by intersection, not adjacent frames | Pushbutton validation split is **grouped by original photo** (its 3 augmented copies stay together). The other sources use their publishers' splits, which were not checked for intersection-level separation. |
| Evaluate signal-state accuracy with unknown / reject behaviour | Script done (`eval/ptl_signal_eval.py`: accuracy, reject rate, and the dangerous error "WALK when truth is DON'T WALK"); results pending. |
| Evaluate false / repeated alerts per minute, latency, FPS | Computed by `run.py`; needs the demo video. GPU latency known; CPU and Coral numbers pending. |
| Research focus: accuracy vs latency vs model size | Comparison runs (yolov8n at 320 / 416 / 640, yolov8s at 320) in progress. |
| INT8 quantization + Edge TPU compilation; run on a Coral with a portable host | Export script and Coral config written; **not yet run** (needs Linux x86-64 for the compiler, and Daniel's Coral). |

### Dropped (out of scope for the deadline)

| Proposal | Status |
|---|---|
| Local Syracuse data collection and labeling | Dropped. Public datasets only; Syracuse phone video may be used **unlabeled** for the demo. |
| Free-space segmentation (sidewalk / road / curb / wall / obstacle / person) and "left blocked, right more open" | Dropped. |
| Walls, barriers, stairs, generic obstacles as hazards | Not covered: COCO has no such classes and no labeled data was added. |
| OCR / pushbutton-sign cue (stretch) | Dropped. |
| APS locator-tone confirmation (stretch) | Not attempted. |
| Richer directional audio (stretch) | Not attempted; speech is three directions (left / ahead / right). |

## Known limitations (for the report)

- **Partial labels.** Each source labels only some classes. Pedestrian signals that appear
  unlabeled in pushbutton photos count as background during training, which costs precision.
- **Domain gap.** Signal training data is Korean and US; one US source is largely fisheye
  photos of a laptop screen showing signals. PTL measures how well this transfers.
- **Small buttons.** Even after zoom-cropping, pushbuttons are ~19 px at 320 input; box
  placement is loose (AP50-95 0.20).
- **Distance** comes from box height, not a depth sensor.
- **Parked vs moving vehicles** produce the same alert; the message says "detected", never
  "approaching".

## Running it

### Windows desktop with an NVIDIA GPU (how the results above were made)

Double-click, in order (each writes progress to `logs\`):

1. `run_gpu_training.bat` — creates `.venv`, installs PyTorch for CUDA 12.8 (needed for RTX 50-series), runs the tests, a 3-epoch check, then the full training run.
2. `run_compare.bat` — model/input-size comparison runs into `runs\cmp_*`.
3. `run_ptl.bat` — downloads PTL and evaluates every model on it.

### Any machine (CPU)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                     # 13 behaviour tests
python run.py --source my_walk.mp4 --out debug.mp4      # any phone video
```

`run.py` prints each alert as it is spoken, writes `alerts.csv`, and prints a summary
(FPS, latency per model, alerts per minute, repeats). Copy
`results/infra_yolov8n_320/best.pt` to `runs/infra/weights/best.pt` to use the trained
Model B without retraining.

### Rebuilding the dataset

```bash
pip install roboflow
# set ROBOFLOW_API_KEY in the environment (never write it into a file in the repo)
python data/download.py
python data/merge_datasets.py --inspect   # check the class mapping printout
python data/merge_datasets.py             # → datasets/merged/data.yaml
python data/download.py --ptl             # PTL test set (~0.8 GB)
```

### Edge TPU export and the Coral (Daniel)

```bash
# Linux x86-64 (WSL or Colab):
python train/export_edgetpu.py --weights runs/infra/weights/best.pt --name infra
python train/export_edgetpu.py --weights yolov8n.pt --name yolov8n
# on the Coral host:
pip install tflite-runtime      # plus libedgetpu1-std; pycoral needs Python ≤ 3.9
python run.py --config configs/pipeline_coral.yaml --source 0 --speech espeak
```

The pycoral path has **not been tested yet**.
