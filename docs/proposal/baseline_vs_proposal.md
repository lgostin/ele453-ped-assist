# Baseline vs. proposal

How the **two-model baseline** (status 2026-11-28) compares with the original proposal in this
folder. Moved here unchanged from the pre-refactor `README.md` (only file paths updated). The
proposal is historical: the current architecture is in `ARCHITECTURE.md`, and several items
listed below as dropped (segmentation, generic obstacles) return there as Model 1 and Model 3B.

The proposal is in this folder (write-up PDF + slide text). Summary:
the **core safety-first pipeline was built as proposed** (APS first → signal
fallback → path-relevant hazards, tracking, a fixed phrase list with no "safe"
statements). The **scope was narrowed** in perception (fewer infrastructure
classes, no segmentation, no OCR), **data** (public only, no Syracuse
collection), and **deployment** (Coral path written but not yet run).

## Built as proposed

| Proposal | What exists |
|---|---|
| Locate the APS / pushbutton as the preferred mode, with directional guidance ("button ahead-right") | `aps_button` class in Model B; frame split into left / ahead / right thirds; "Pedestrian button detected ahead right" |
| Fall back to the pedestrian signal when no APS is confidently found; WALK / DON'T WALK / unknown | `ped_walk`, `ped_dont_walk` classes; state must agree in ≥ 70 % of a 15-frame window, otherwise "Unable to confidently determine pedestrian signal state"; signal is suppressed while a button is being tracked |
| Never infer safety from a missing detection; no "road clear" / "safe to cross" / "no cars present" | Whitelist in `ped_assist/alerts/phrases.py` with a banned-word check at import time; speaker refuses anything else; tested |
| Example phrases ("Vehicle detected to your left", "Pedestrian walk signal detected", ...) | Implemented almost word for word; "Aps button" became "Pedestrian button" |
| Crowd handling: call out only people in the walking path; "person ahead", "previously detected person moved left"; one "crowded area ahead" | Walking-corridor test in `ped_assist/geometry/image_zones.py`; all three behaviours in `ped_assist/alerts/manager.py` and covered by tests |
| Track objects, announce only path-relevant changes; avoid repeats | IoU tracker, 3-frame confirmation, per-track cooldowns, priority speech queue that drops stale alerts |
| Hazard awareness for people, cars, buses, trucks | Model A: pretrained COCO yolov8n (person, car, bus, truck, motorcycle, bicycle), no training |
| Train / fine-tune on a desktop GPU, edge-compatible lightweight detector | yolov8n at 320 px, trained on an RTX 5060 Ti |
| Evaluate APS precision / recall / mAP | Done (table above) |
| Generalization to intersections never seen in training | PTL / ImVisible (Shanghai) used as an unseen-city test set (running) |

## Partly done or changed

| Proposal | What changed and why |
|---|---|
| Detect an upcoming crossing from crosswalk markings, curb ramps, sidewalk ending at the road, signal poles | Only **crosswalk markings** (`crosswalk` class → "Crossing ahead"). No usable public labels for curb ramps / poles in the time available. |
| Distance priority: nearer objects first | Distance is a **proxy from box height** ($h/H$, box height over frame height), not depth. Used for thresholds and priority. |
| ImVisible / PTL as a *training* source for signal states and crosswalk geometry | Used as **test only**. PTL has image-level labels, not boxes, and keeping it out of training gives a clean unseen-city generalization test. |
| Pedestrian-infrastructure datasets (button, sign, curb ramp, crosswalk, signal) | Three Roboflow sets: US pushbuttons (only `PED_PUSHBUTTON` kept from a ~200-class street-asset set), Korean pedestrian signals + zebra crossings, US walk-person / orange-hand signals. Two sources were dropped: one with misaligned crosswalk boxes, and Ampel-Pilot (dead download link). |
| Split train / val / test by intersection, not adjacent frames | Pushbutton validation split is **grouped by original photo** (its 3 augmented copies stay together). The other sources use their publishers' splits, which were not checked for intersection-level separation. |
| Evaluate signal-state accuracy with unknown / reject behaviour | Script done (`evaluation/benchmarks/ptl_signal_eval.py`: accuracy, reject rate, and the dangerous error "WALK when truth is DON'T WALK"); results pending. |
| Evaluate false / repeated alerts per minute, latency, FPS | Computed by `run.py` (`ped_assist/pipeline.py`); needs the demo video. GPU latency known; CPU and Coral numbers pending. |
| Research focus: accuracy vs latency vs model size | Comparison runs (yolov8n at 320 / 416 / 640, yolov8s at 320) in progress. |
| INT8 quantization + Edge TPU compilation; run on a Coral with a portable host | Export script and Coral config written; **not yet run** (needs Linux x86-64 for the compiler, and Daniel's Coral). |

## Dropped (out of scope for the deadline)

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
