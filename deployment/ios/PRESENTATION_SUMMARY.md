# iPhone implementation: technical summary for the presentation (3 December 2026)

**Presentation candidate:** build `ios-2026-12-01-interp` (commit `c261866`, branch `feat/ios-interpretation-port`), on
Daniel's iPhone 16 Pro. Rollback: `ios-2026-12-01-panel`.

All figures come from the records cited and describe one device: no labelled ground truth, no accuracy claims. The app
gives no guidance and makes no safety claim.

## What runs on the phone

- **Sensors.**
  - ARKit: 1920 × 1440 camera at 30 fps, rotated to an upright 1440 × 1920 frame.
  - Per frame: intrinsics, camera pose and tracking state, gravity.
  - LiDAR scene depth.
  - CoreMotion at 100 Hz.
- **Recorder.** HEVC video plus per-frame metadata, depth and motion, for offline replay. Integrity: SHA-256
  manifests, sync checks.
- **Four networks** (Core ML float16, Neural Engine), all with frozen checkpoints and camera-shaped inputs:

  | model | task | input | rate (normal / crossing mode) |
  |---|---|---|---|
  | 3A E7 | 12 obstacle classes | 736 × 960 | 15 Hz |
  | 3B E3 | surface damage | 480 × 640 | 5 Hz |
  | Model 1 | LR-ASPP crosswalk segmentation | 512 × 512 | 3 / 5 Hz |
  | Model 2 | YOLOv8s pedestrian signals and buttons | 480 × 640 | 1 / 7.5 Hz |

  One serial worker always takes the newest frame. Each model's interval is counted from its last run.
- **LiDAR v1** level-change geometry (drops and rises) on the CPU at 30 Hz: the frozen, deployed baseline.
- **Model 3 spatial step** (Swift port of PR #6): ground-plane geometry, tracking, a walking direction from the ARKit
  pose with discontinuity rejection (PoseFilter), path relevance, and announcement eligibility. A hazard is eligible
  only if it is observed now, confirmed 3 times, in the path, at confidence ≥ 0.35, and not a duplicate.
- **Models 1 / 2 interpretation** (Swift port of PR #7):
  - crosswalk geometry on the ground;
  - crossing mode with a 3 s hold, read at each frame's capture time;
  - signal heads followed over time;
  - WALK / DON'T WALK / unknown decided over a 1.2 s window, with DON'T WALK taking precedence;
  - a stale state (no Model 2 run for 1.5 s) becomes unknown.
- **Alerts.** A whitelist of phrases; nothing says or implies "clear" or "safe", and absence is never announced.
  - **Speech gates:** seven independent gates, all **off at launch**.
  - **Spoken classes:** only 3A person, vehicle and pole, and LiDAR drops and rises ("Drop ahead", "Raised surface
    ahead", "Pole ahead"). 3B is diagnostic only.
  - **Pedestrian signal speech is hard-disabled** in every configuration.

## Correctness evidence (Swift against the Python references)

| component | evidence | result |
|---|---|---|
| Model 3 spatial step, PoseFilter | 12 PR #6 sequence fixtures; replay of a real 14-minute walk | equal |
| LiDAR v1 | 24 synthetic fixtures; 8,577 real depth frames from two walks | equal |
| Models 1 / 2 interpretation | all 36 PR #7 fixtures; every frame of both 30 November walks with matched observations (43,075 frames, 4,948 Model 1 and 3,529 Model 2 runs) | 0 mismatches |
| Hazard phrase policy | one fixture generated from Python, replayed in Swift | equal |
| Core ML conversions | 200 walk frames per model | strict parity **fails** (float16 on small boxes and mask edges); application-level acceptance passes (Model 1 presence 198 / 200, Model 2 248 / 250 boxes) |
| Test suites | Swift on the simulator with every data folder; Python | Swift 60 / 60. Python on the simulated merge of PR #6 + PR #7 + iOS: 443 passed, with 1 known Windows-path failure on macOS |

## Measured on the iPhone 16 Pro

All runs were charging unless stated otherwise.

- **Rates.** With all four networks and LiDAR at their agreed rates, every rate held in the normal and crossing
  phases. Delayed runs: at most 1.1 % in the 1 December benchmark, 0 % on the candidate. No failed runs.
- **Latency.** Capture to result, p95: 78–133 ms, of which about 60–65 ms is ARKit's own camera delivery. Per-run
  processing medians (pre-processing + inference + post-processing, candidate's crossing benchmark):

  | model | median |
  |---|---|
  | 3A | 17 ms |
  | 3B | 7 ms |
  | Model 2 | 8 ms |
  | Model 1 | 13 ms, including the probability map |

- **Interpretation on the phone:** p95 0.43 ms on Model 1 frames, 0.24 ms overall, in an **empty scene**. On real walks
  (Mac replay) it rises to about 1.8 ms per Model 1 run including the probability map.
- **Memory:** 554–641 MB across the runs of both builds.
- **Thermal:** "serious" under sustained load while charging. Nothing "critical".
- **Recording alongside:** a 48 s recording during the logged demo was intact (1,439 / 1,439 frames, 0 dropped, every
  depth map) and the pipeline held its rates.

## Limitations (say them)

- **Not a navigation aid.** No collision avoidance. Close-range RGB detection can miss pedestrians, vehicles and
  stairs. Silence does not mean a free path.
- **Signals.** The current Model 2 gives false WALK at night (Lola's review: all 11 night WALK episodes were false).
  WALK is never spoken.
- **LiDAR v1.** False drops on continuous downhills of about 20 % and steeper, and a short warning distance at stair
  tops (0.6–1 m).
- **Thermal and throttling.** A hot phone ran every network 1.5–2× slower. Unplugged, sustained figures are pending the
  2 December real-scene run.
- **Evidence.** No labelled ground truth. Two development walks; the held-out walks are kept for evaluation. One phone
  model was measured; Lola's iPhone 14 Pro had a short functional check only.
- **Signing.** A free Personal Team: the app runs only on the two registered phones, and the profile expires
  8 December 2026, 16:43 UTC.
- **Still open:** the empty-scene benchmark shows no speed or memory advantage over the previous build. The real-scene
  run and the staged speech-gate tests (2 December) are not done yet.

## Records

| topic | record |
|---|---|
| interpretation port | `results/ios/interpretation_port_v1/` |
| device acceptance | `results/ios/device_acceptance_interp_v1/` |
| baseline pipeline benchmark | `results/ios/pipeline_benchmark_v1/` |
| Models 1 / 2 parity | `results/ios/models12_parity_v1/` |
| LiDAR port | `results/ios/lidar_v1/` |
| input shapes | `results/ios/input_shape_v1/` |
| speech gates | `docs/decisions/2026-12-01-ios-speech-gates.md` |
| merge order | `docs/decisions/2026-12-01-branch-merge-order.md` |
