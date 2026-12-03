# iPhone runtime integration: Model 3 port, LiDAR geometric hazards, Models 1 / 2 (2026-11-30)

**Status:** Model 3 part done; LiDAR source ported (section 2, update); Models 1 / 2 **proposed**, for team agreement. Branch
`feat/ios-deployment`. Nothing in `ped_assist/`, `models/` or the frozen settings changed.

## 1. Model 3 spatial / temporal component in Swift (done)

`deployment/ios/PedAssist/Perception/` ports `models/hazards/perception/model3.py` and the image-free part of
`models/hazards/spatial/` (reference: `feat/model3-integration` at `eb61ee0`). **All 11 portable fixtures replay
exactly** within their tolerances (`PedAssistTests/Model3FixtureTests`; a deliberate 0.01 change of the corridor width
gives 98–203 mismatches per fixture, so the test discriminates). Run it with
`TEST_RUNNER_PEDASSIST_MODEL3_FIXTURES=<folder of the JSON files> xcodebuild test ...`; until the branches are merged
the folder is a git-ignored extract (`git archive eb61ee0 tests/fixtures/model3`). When Python behaviour changes,
regenerate the fixtures and rerun this test.

Not ported (no fixtures; need image-based checks): phase correlation, the ground region and contact profile, the
vanishing-point horizon, the depth plane. On the phone they are replaced by ARKit: gravity gives the horizon, the
visual-inertial pose gives the walking direction, and the image motion between processed frames comes from the camera
rotation (`Model3Live.imageShift`, rotation only). Footprints are therefore box footprints.

Live use (`Model3Live`): every frame on which the 3A (E7 736 × 960, 15 Hz) or 3B (E3 480 × 640, 5 Hz) detector ran is
passed in; a detector that did not run is `skipped`, never an empty `ran`. Output per frame: ranked hazards with
stable track ids, status, distance in camera heights, path state and announcement eligibility; nothing is spoken (the
alert manager and phrases are a separate team decision).

## 2. Geometric hazards from LiDAR (proposed interface; the algorithm is the Windows work)

**Available on the phone, per frame, 30 Hz** (recording format v1, `docs/datasets/IPHONE_RECORDING_FORMAT.md`): ARKit
scene depth 256 × 192 Float32 metres (sensor orientation; ARKit fills every pixel), confidence 0 / 1 / 2, per-frame
intrinsics, camera pose and gravity, all on the capture clock. The 14-minute walk has 51 % high-confidence pixels;
median depths beyond ~5 m are ARKit estimates.

**Proposed observation** the iOS runtime would accept, as an independent source `"lidar"` next to `"3a"` / `"3b"`:

| field | meaning |
|---|---|
| `id` | `"lidar:<n>"`, stable while the observation lives, never reused |
| `t_capture` | capture time of the depth frame it came from |
| `kind` | e.g. `step_down`, `step_up`, `drop_off`, `obstacle`, `unknown` (the Windows work defines the list) |
| `footprint_m` | ground polygon (x right, z forward) in metres in the camera's gravity-aligned frame |
| `region_px` | the same region in canonical image pixels (for display and association with 3A / 3B) |
| `distance_m`, `height_change_m` | metric, from depth |
| `confidence` | 0–1, including the depth confidence of the pixels used |
| `status` | `observed` / `persisted`, as Model 3 |

Rules carried over from Model 3: a frame without usable depth (no LiDAR, dropped depth, tracking not available) makes
the source `skipped`, never "no hazard"; absence of an observation is never evidence of a free path; observations are
not merged into detector tracks inside the component (the alert manager arbitrates across sources).

**Budget** (`results/ios/device_benchmark_v1`): with 3A 15 Hz + 3B 5 Hz the serial inference worker is busy about 46 %
of the time and the Neural Engine and GPU are shared with ARKit (unlimited inference stalled the camera). Proposed:
run the geometry on the CPU (Accelerate / vDSP) at ≤ 5 Hz on its own queue, with the newest-frame policy. The same
portable-fixture approach (inputs: small depth maps, intrinsics, pose; expected observations) would let the Swift port
be checked against the Python reference.

**Update (2026-11-30 evening): ported.** Windows answered this proposal with `lidar_levelchange_dev_v1` (`450bf90`,
`docs/decisions/2026-11-30-lidar-level-change-handoff.md` there). The Swift port (`DepthHazards`, `DepthLevelChanges`,
`LidarSource`) equals the Python reference on all 24 geometry fixtures, the `lidar_level_change` sequence fixture and
8,577 real depth maps of both walks; on the phone it costs about 2 ms per run and left the 15 / 5 Hz detectors, the
camera and ARKit unaffected at 5–30 Hz (`results/ios/lidar_v1`). One deviation from the proposal above: it runs on
the inference worker after the detectors, not on its own queue, so each result belongs to its own frame (as in the
Windows rate replay) and no cross-queue hand-off is needed; at 2 ms that delays nothing measurably. The demo runs it
at 15 Hz. Open, for the team (Windows handoff §3): cross-source duplicates (now the component's rule), metric
fields in the component output, and the rate.

**Team decisions (2026-11-30, late evening), applied:**
1. RGB–LiDAR duplicates are resolved inside spatial perception: the existing rule (class group `level_change`; the
   overlapping track is reported in `duplicates` and is not eligible), as in Python.
2. Geometric measurements travel with their originating observations through track association: `GeoMeta`
   (`height_change_m`, `footprint_m`) on each LiDAR detection reaches `Hazard.meta` from the track's last matched
   detection, never by box overlap. This matches Windows `d0bb296` (`interface.GeoDetection`); its updated
   `lidar_level_change.json` (17 hazards with `meta`) replays exactly, and dropping the pass-through gives 17
   mismatches. The overlay shows the height change on LiDAR boxes.
3. LiDAR runs at **30 Hz** in the demo (provisional); **15 Hz** stays the fallback (panel selector, or
   `-lidar-every 2`) if sustained load becomes a problem. To be confirmed on tomorrow's outdoor recordings.
4. Known limitation kept as is: steep continuous downhill sidewalks (17–21 %) give false `elevation_drop`s (night walk,
   Windows `a72a79c`: 10 of 15 outdoor LiDAR events). No change to the frozen geometry on the phone.

## 3. Models 1 and 2 (prepared; waiting for Lola's final checkpoints and interfaces)

In place: catalog entries (`model1_lraspp_512`, `model2_yolov8s_640`), Core ML export and verification
(`export_coreml.py`, `verify_coreml.py`, `parity_nms.py`), Swift adapters (`CrosswalkSegmenter`, `YOLODetector`), the
rate-limited runner and diagnostic toggles. Needed before integration:
1. final checkpoints (paths, SHA-256), Model 2 conf / NMS IoU, Model 1 input size and presence threshold;
2. their spatial / temporal Python references and portable fixtures (as `tests/fixtures/model3`) for a Swift port;
3. inference rates (scheduler: team decision) and an on-device benchmark of the two exports (not measured yet:
   YOLOv8s has ~3.5x the compute of v8n, so expect roughly 2-3x E3's 8 ms; LR-ASPP 512 unknown).

## 4. Review of Windows Phase 6C.1 for the live app (2026-11-30)

Source: `7710b4e` on `feat/model3-rgb-baseline` (Windows; not pushed when reviewed), `results/hazards/model3_rgb_v1/`.

1. **Pose rejection is needed live.** ARKit reported 133 position jumps > 6 m/s with tracking `normal` (127 in
   390–420 s, oscillating; 6 near crossings); orientation was unaffected (largest rotation at a jump 3.6°), so gravity,
   horizon and yaw stay valid. `perception/pose_filter.py` (causal; 6 m/s; excess step into an offset; pose degraded
   for 1 s, walking direction then falls back to the camera-yaw rule) reduced heading jitter in the window from 602 to
   63°/s and left legitimate motion untouched (90° turn, running at 4 m/s, stop). **To port into `Model3Live` before
   pose positions reach `WalkingEstimator`**, with Python-generated cases as fixtures. Margin caveat from 6C.1: accepted
   speeds reach 5.9 m/s on the walk, close to the 6 m/s threshold.
   **Done (2026-11-30):** `Perception/PoseFilter.swift`, composed in `Model3Live` as `model3_ios_eval.pose_for` mode
   "degraded"; 8 Python-generated fixtures replay exactly, and the first walk replays identically to the 6C.1
   `reference` and `pose_raw` runs on all 25,460 frames (`results/ios/pose_filter_v1`). Raw ARKit poses stay in the
   recording and diagnostics. **One live-only addition, proposed to the Model 3 owner:** while degraded the walking σ is
   raised to at least 25° (`walkingSigmaFloor`), because 6C.1 found the heading-only σ too small; on the walk it removed
   8 of 12 eligibility events on degraded frames and created none. Still open: the corridor can jump up to ~54° when
   the walking state switches into or out of the heading fallback (12 frames on the walk).
2. **Rates.** In the 6C.1 replay, 3A 15 Hz / 3B 5 Hz (the accepted rates) match 65 % of the every-frame reference's
   eligibility events and delay first eligibility from 0.48 to 1.27 s (median). Accepted trade-off; the demo runbook
   (`deployment/ios/DEMO.md`) says so.
3. **Already consistent with the port:** no eligibility from stale observations in any configuration; pre-merge
   essential on real data (on in Swift); box footprints change decisions little (97 % of events matched).
4. **Stairs:** E7 fired on 1 of 450 frames of the identified descending stairs; not an RGB demonstration capability.
