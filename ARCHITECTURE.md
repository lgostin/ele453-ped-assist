# Architecture

Camera-based assistance for visually impaired pedestrians at street crossings. Three independently
developed perception subsystems feed one shared runtime. The runtime decides which subsystems
run, tracks what they see, and turns it into a small number of prioritized spoken (and optionally haptic) alerts.

> **Source of truth.** The "Current System Architecture" section of the team's shared Google Doc
> takes precedence over this file and over the original proposal (`docs/proposal/`, historical).
> This file was written from the architecture specification given for the 2026-11-28 refactor.
> The Google Doc itself could not be read during the refactor (it needs a sign-in). **Reconcile any differences.**

Labels used below: **[Agreed]** is an architectural requirement the team has settled.
**[Initial]** is the starting implementation choice, which may change after experiments.
**[Open]** is unresolved.

## 1. Safety constraints [Agreed]

These apply to every subsystem and every release:

1. **The system never reports that a road is clear or safe to cross**, and never implies it
   ("clear", "safe", "no cars", ...). The absence of a detection is never evidence of safety.
2. It reports **positive observations** ("Vehicle detected to your left") and **uncertainty**
   ("Unable to confidently determine pedestrian signal state").
3. Every sentence the system can say is in `ped_assist/alerts/phrases.py`. A banned-word check runs
   at import time, the speaker refuses any other text, and tests enforce both.
4. A WALK / `ped_go` detection means the signal *displays* go. It is not a statement that
   crossing is safe (turning vehicles, red-light runners, faults and blocked crossings all remain).
5. Alert prioritization is deterministic: the same frames and timestamps always give the same alerts.

## 2. Overview

```text
                ┌──────────────────────────── shared runtime (ped_assist/) ─────────────────────────────┐
 camera ──► frame acquisition ──► scheduler ──┬─► Model 1 crossing context   (periodic, low-res)          │
                │                 [Open]      ├─► Model 2 signals + APS      (context-dependent + fallback)│
                │                             └─► Model 3 environment        (always on: 3A, optional 3B) │
                │                                        │ shared contracts                               │
                │                                        ▼                                                │
                │              temporal tracking ─► spatial perception ─► alert prioritization ─► feedback │
                │              (IoU tracker)        (zones, corridor,      (deterministic, phrase   (speech,│
                │                                    distance proxy)        whitelist)             haptic)│
                └───────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. Perception subsystems

| | Model 1: crossing context | Model 2: signals and infrastructure | Model 3: environmental perception |
|---|---|---|---|
| Responsibility [Agreed] | Recognize crossing context; supply context and geometry to the scheduler | Pedestrian WALK / DON'T WALK; APS / pushbutton localization; optional vehicle signals | Obstacles and hazards around the user, independent of crossing context |
| Inference rate [Agreed] | Periodic, low resolution | Context-dependent, with periodic fallback monitoring | Always on |
| Initial approach [Initial] | MobileNetV3-based semantic segmentation | YOLOv8n | 3A: COCO-pretrained YOLO. 3B: optional (see §6) |
| Code | `models/context/` | `models/signals/` | `models/hazards/` |
| Prepared data | `prepared/crossing_context/` | `prepared/traffic_signals/` (+ baseline pushbutton set) | none yet for 3B |
| Owner | **Lola** | **Lola** | **Daniel** |
| Status | v1 trained: LR-ASPP MobileNetV3 segmentation (`results/context/`, ADR 0007) | v1 trained: YOLOv8n 640, 9 classes incl. `aps_button`, per-source loss masking (`results/signals/`, ADR 0007) | 3A (12 classes, 960 px) and 3B (surface damage) trained, selection frozen and evaluated on held-out test partitions (`results/hazards/phase4_final/`); not yet integrated (the baseline still runs COCO yolov8n) |

Each subsystem is trained, evaluated and exported independently (ADR 0002). Subsystems talk to each
other only through the runtime. Model 3 stays one *logical* subsystem even if it uses several networks.

## 4. Shared runtime (`ped_assist/`)

| Responsibility | Module | Status |
|---|---|---|
| Frame acquisition | `acquisition/sources.py`: video file, webcam, image folder; timestamps from frame index, so runs are repeatable | baseline, works |
| Dynamic inference scheduling | `scheduler/`, not created yet | **[Open]** baseline runs every model on every frame |
| Standardized model interfaces | `contracts/types.py` (`Detection`, `Track`, `Frame`, `Alert`); `perception/detectors.py` (`detect(image) -> list[Detection]`; ultralytics and pycoral backends) | baseline, boxes only |
| Temporal tracking | `tracking/iou_tracker.py`: greedy IoU matching per class; a track must be seen 3 frames before it can alert | baseline, works |
| Spatial perception | `geometry/image_zones.py`: left / ahead / right thirds; distance proxy $h/H$; walking corridor | baseline, works. Depth **[Open]** |
| Alert prioritization | `alerts/manager.py` + `alerts/phrases.py` | baseline, works |
| Audio feedback | `feedback/speech.py`: priority queue, drops alerts older than 1.5 s; print / espeak / pyttsx3 | baseline, works |
| Haptic feedback | none | **[Open]** optional |
| Debug overlay | `feedback/debug_overlay.py` | developer tool |
| Main loop | `pipeline.py` (entry: `run.py`) | baseline |

**Spatial geometry.** For a frame of width $W$ and height $H$ and a box with centre $x_c$, bottom
edge $y_2$ and height $h$:

$$u = \frac{x_c}{W}, \qquad \text{direction} = \begin{cases} \text{left} & u < 1/3 \\ \text{ahead} & 1/3 \le u \le 2/3 \\ \text{right} & u > 2/3 \end{cases}, \qquad \text{proximity} = \frac{h}{H}.$$

An object is in the walking corridor when $1/3 \le u \le 2/3$ and $y_2/H \ge 0.5$ (its bottom edge is
in the lower half of the frame, so it is near). Proximity is a proxy from box size, not a measured distance.

**Alert priority** (lower number is spoken first; all values in `alerts/manager.py`):

| Priority | Alerts |
|---|---|
| 0 | vehicle |
| 1 | APS button, WALK, DON'T WALK, signal uncertain |
| 2 | crossing ahead, crowd |
| 3 | person in path |
| 4 | previously detected person moved |

Behaviour: the APS button is preferred. The signal state is used only when no button was seen in
the last 2 s, and it must agree in $\ge 70\%$ of a 15-frame window, otherwise the system says it is
uncertain. Hazards are announced only when path-relevant, with per-track and per-direction cooldowns.

## 5. Scheduling [Agreed requirement, Open design]

- Model 3 runs on every frame.
- Model 1 runs periodically at low resolution.
- Model 2 runs often when Model 1 reports crossing context, and periodically otherwise (fallback monitoring).
- Scheduling must be deterministic for a given input, so evaluation runs are repeatable.

Open: rates and periods, the hysteresis on crossing context, the per-device budgets, and how stale
outputs are aged out. The every-frame baseline is the reference for measuring savings. See ADR 0004.

## 6. Optional Model 3B: ground hazards [Agreed as experimental]

COCO does not cover curbs, steps, holes, poles or similar ground-level hazards. Model 3B
evaluates detection, segmentation, or classical edge-based region proposals with CNN
classification. It is adopted only if it measurably improves hazard alerts at acceptable latency.
The system must work without it. See ADR 0005.

## 7. Shared interfaces

[Agreed] Everything after perception consumes only `ped_assist/contracts/`, never framework or
accelerator objects. Backends are adapters selected by `configs/runtime/*.yaml` (ADR 0006).
Changing a contract is a team decision (`CONTRIBUTING.md`).

[Open]:

- An output type for segmentation / scene-level results (Model 1), since `Detection` covers boxes only.
- Output timestamps and staleness for scheduled (skipped) subsystems.
- How Model 1 crossing geometry reaches the scheduler and the alerts.
- Subsystem tags: the baseline tags detections `hazard` / `infra`. These would become `context` / `signals` / `hazards`.

## 8. Deployment

| Target | Config | Status |
|---|---|---|
| Desktop / laptop (CPU or NVIDIA GPU, ultralytics) | `configs/runtime/desktop.yaml` | baseline works; training on the desktop RTX 5060 Ti |
| Coral Edge TPU (INT8 tflite) | `configs/runtime/coral.yaml`, `deployment/coral/` | export script and config written, **untested** |
| iPhone (Core ML) | none | **[Open]** not started; owner pending |

Strategy [Agreed]: one runtime, with platform differences limited to configs, perception backends
and `deployment/<platform>/`. Every model must stay small enough for edge hardware (the baseline is
yolov8n at 320 px: 3.1 M parameters, 8.6 GFLOPs).

## 9. Baseline

The two-model system from before this architecture is preserved as the experimental baseline
(`models/baseline/`, `results/baseline/`, tag `baseline/two-model-v1`):

- **Model A:** COCO yolov8n, people and vehicles. Becomes Model 3A.
- **Model B:** fine-tuned yolov8n for `aps_button, ped_walk, ped_dont_walk, crosswalk`.
  Split between Model 2 and Model 1 in the new architecture. Test mAP50 0.829.

## 10. Open decisions

1. Model 1: segmentation vs classifier baseline, resolution and period, output contract.
2. Model 2: input resolution, single- vs two-stage, box granularity, whether `ped_countdown` stays in v1, and where pushbutton data come from.
3. Model 3: whether 3B is adopted, and which approach; whether depth is used.
4. Scheduler policy and placement.
5. Contract extensions (segmentation output, timestamps, subsystem tags).
6. Haptic feedback; iPhone deployment path.
7. Ownership of Models 1 and 2 and of deployment (`CONTRIBUTING.md`).
8. Dataset questions from `docs/datasets/DATASET_REPORT.md` §12: licences, the CeyMo exhaustive-label assumption, extra data collection.
