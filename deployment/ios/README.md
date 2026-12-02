# iPhone deployment (Core ML + native Swift app)

**Owner:** Daniel. **Status (2026-11-30): foundation.** One ARKit camera stream with synchronised metadata, a session
recorder, Core ML conversion and verification tooling, single-model inference adapters and a developer diagnostics
screen. Not built yet (later milestones, after team agreement): the scheduler, shared observation contracts, Model 1 / 2
temporal logic, the Model 3 spatial port, alert arbitration and speech. The app gives a pedestrian no guidance; its
screen says so.

What has been verified, and what has not:

| | status |
|---|---|
| Conversion + parity tooling | works on two **fixtures** (`results/ios/coreml_fixture_check_v1/`); no project checkpoint was on this Mac |
| App build | simulator (iOS 26.2) and device (iOS SDK 27, arm64, unsigned) build without warnings |
| Unit tests | 51 Swift tests pass on the simulator (2026-12-01, data tests included), plus `tests/deployment/` (pytest) |
| App pipeline vs PyTorch | matches on the fixtures (simulator, CPU): see the results README |
| Recorder | a synthetic 60-frame session written by `SessionRecorder` passes `recording.py`: every frame written, video frame *k* ↔ row `video_index` *k* checked by content, presentation times within 1 µs |
| On a real iPhone | **not run**: the paired iPhone 16 Pro has Developer Mode off. Camera, ARKit, depth, real recording, sync check and on-device latency are untested |

## Layout

```text
deployment/ios/
  export_coreml.py      catalog model -> .mlpackage + compiled .mlmodelc (artifacts/exports/coreml/, git-ignored)
  verify_coreml.py      Core ML vs PyTorch on images (detection and segmentation metrics)
  parity.py             letterbox geometry and detection-set comparison used by verify_coreml.py
  input_shape_eval.py   labelled accuracy of square vs camera-shaped inputs (AP50, P / R at conf 0.25, bootstrap)
  parity_nms.py         splits Core ML vs PyTorch differences into network conversion and NMS implementation
  benchmark_report.py   summarises an on-device benchmark (Documents/Benchmarks/<time>/ copied from the phone)
  recording.py          read a recorded session; integrity, sync and drift checks
  recording_report.py   all sessions: depth / confidence scan, 30 s profile, SHA-256 manifest, inventory; --verify
  recording_clip.py     cut a time range into a new session folder (original untouched)
  replay.py             per-frame replay in canonical conventions (image, K, gravity, pose, depth)
  make_pose_fixtures.py Python -> Swift fixtures for PoseFilter (from the 6C.1 pose_filter.py)
  make_walk_replay.py   recorded walk + 6C.1 detection cache -> input for PedAssistTests/WalkReplayTests
  make_lidar_replay.py  Python LiDAR reference (450bf90) on a recorded walk -> PedAssistTests/LidarWalkReplayTests
  lidar_rate_bench.sh   on-device demo with the LiDAR geometry at 0 / 5 / 10 / 15 / 30 Hz (demo_status.json snapshots)
  m12_replay_dump.py    Lola's replay_m12.py (unchanged) on a walk, recording every interpretation input and output
                        -> PedAssistTests/InterpretationReplayTests (matched-observation replay)
  make_hazard_fixture.py  Python -> Swift: phrase whitelist and hazard_announcements.json (shared alert evidence)
  Config/               PedAssist.xcconfig, Info.plist; Signing.local.xcconfig (yours, git-ignored)
  PedAssist.xcodeproj   synchronised folders: files added under PedAssist/ or PedAssistTests/ join the build
  PedAssist/
    App/                app entry, AppModel (wires camera -> preview, recorder, inference)
    Acquisition/        ARCameraSource, CameraFrame, MotionSource, FrameGeometry (coordinate conventions)
    Recording/          SessionRecorder, RecordingFormat (CSV / session.json), DepthPNG, RecordingLibrary
    Inference/          ModelCatalog.json + .swift, Letterbox, YOLODetector, CrosswalkSegmenter, InferenceRunner
    Diagnostics/        thermal state, memory, on-device benchmark
    Perception/         Model 3 spatial / temporal component (Swift port, fixture-validated) and its live bridge
    Interpretation/     Models 1 / 2 interpretation (port of feat/interpretation-m12 at 5376743): CrossingObserver,
                        ContextState, SignalHeads, SignalInterpreter
    Alerts/             phrase whitelist (phrases.py), alert manager, speaker queue, Model 1 / 2 crossing scheduler
    Views/              preview, overlay, diagnostics panel, recordings list
  PedAssistTests/       geometry, letterbox / decoding, recording format, recorder end to end, Core ML parity
```

## Setup (macOS)

Tested with macOS 27.0 on an M3 Max, Xcode 27.0 (iOS SDK 27.0), simulators iOS 18.0 / 26.2.

```bash
~/.pyenv/versions/3.12.11/bin/python -m venv .venv-coreml
.venv-coreml/bin/python -m pip install "torch==2.11.0" torchvision "ultralytics==8.4.220" "coremltools>=9.0" "numpy<=2.3.5" pandas pytest
```

Signing: create `deployment/ios/Config/Signing.local.xcconfig` (git-ignored) with your team, for example
`DEVELOPMENT_TEAM = ABCDE12345`, and with a free personal team also a unique `PRODUCT_BUNDLE_IDENTIFIER`.
On the iPhone, enable Settings > Privacy & Security > Developer Mode (restart), then run the `PedAssist` scheme
from Xcode. The app needs ARKit world tracking (any recent iPhone); LiDAR only adds depth.

## Model artifacts

`PedAssist/Inference/ModelCatalog.json` is the single list of models for the scripts and the app: weights path,
SHA-256, input size, class order and thresholds. Weights and exports never go in git. Files to copy from the Windows
workstations into the same paths under the repository root on the Mac (none of them was present on 2026-11-30):

| catalog id | file | sha256 | from |
|---|---|---|---|
| `model3a_e7_960` (3A, selected) | `artifacts/weights/model3/model3a_e7_960.pt` | `6c5b4431…` | Daniel |
| `model3a_e1_640` (3A, alternative) | `artifacts/weights/model3/model3a_e1_640.pt` | `7086d41d…` | Daniel |
| `model3b_e3_epoch70` (3B, selected) | `artifacts/weights/model3/model3b_e3_epoch70.pt` | `f30719b5…` | Daniel |
| `model3b_e4_epoch30` (3B, alternative) | `artifacts/weights/model3/model3b_e4_epoch30.pt` | `eda4f16f…` | Daniel |
| `model2_yolov8s_640` (proposed) | `artifacts/weights/signals/yolov8s_640_masked_v2/best.pt` | `76159fc4…` | Lola |
| `model1_lraspp_512` (proposed) | `artifacts/weights/context/lraspp_mbv3_all_512_v2/best.pt` | `d6bf7675…` | Lola |

Full checksums: the catalog, `results/hazards/phase4_final/frozen_manifest.yaml`, `results/sweeps/2026-11-30_size_capacity/weights.yaml`.
Also wanted from Lola: her preliminary Core ML exports and conversion scripts for Models 1 and 2 (to reconcile with
these, not to duplicate them), and her final checkpoint choice, conf and NMS IoU for Model 2. For parity on real data:
the 200 Model 3 latency frames (`results/hazards/phase4_campaign/latency/frames.txt`, GuideCaneOD val) and a few
hundred Model 1 / 2 validation images.

```bash
.venv-coreml/bin/python deployment/ios/export_coreml.py --list                     # inventory with checksums
.venv-coreml/bin/python deployment/ios/export_coreml.py model3a_e7_960 model3b_e3_epoch70
.venv-coreml/bin/python deployment/ios/verify_coreml.py model3a_e7_960 --images <folder or list> --out results/ios/<run>/
```

A wrong checksum or class order stops the export. Each model carries its catalog entry, source checksum and tool
versions in its metadata (`ped_assist`); the app refuses a model whose metadata disagrees with the catalog. The Xcode
build copies every `artifacts/exports/coreml/compiled/*.mlmodelc` into the app; a model that is absent shows as
"not bundled", never as an empty result.

## Conversion contract per model

| | Model 3A / 3B, Model 2 (YOLOv8) | Model 1 (LR-ASPP MobileNetV3) |
|---|---|---|
| Input | `image`, RGB, $S \times S$, values $/255$ (Core ML image input; BGRA buffers are converted by Core ML) | `image`, RGB, $S \times S$, $/255$; ImageNet mean / std applied inside the model |
| Letterbox | gain $g = \min(S/W, S/H)$, size $(\mathrm{round}(gW), \mathrm{round}(gH))$, bilinear, centred, grey 114 | same geometry, antialiased resize (training: INTER_AREA), black padding (ignored in training) |
| Output | `confidence` $N \times 80$ (class scores zero-padded to 80: use the first $C$), `coordinates` $N \times 4$ = $(c_x, c_y, w, h)/S$ | `logits` $1 \times 2 \times S \times S$ |
| Post-processing | Apple NMS inside the model, per class; `confidenceThreshold`, `iouThreshold` passed from the catalog; class = arg max | crosswalk where $\ell_1 > \ell_0$, probability $p = 1/(1 + e^{\ell_0 - \ell_1})$, padding excluded |
| Thresholds | 3A conf 0.25, IoU 0.7; 3B conf 0.25, IoU 0.5 (frozen); Model 2 0.25 / 0.7 **provisional** | presence threshold: Lola's decision (the app reports the fraction only) |
| Precision | float16 compute (ML program default), no quantization; compute units: all (CPU, GPU, Neural Engine) | same |

Mapping back to the frame, with $W, H$ the canonical frame size, $g_x = \mathrm{round}(gW)/W$, $g_y = \mathrm{round}(gH)/H$
and left / top padding $p_x = \lfloor (S - \mathrm{round}(gW))/2 \rfloor$, $p_y$ likewise (the same as Ultralytics'
$\mathrm{round}(d/2 - 0.1)$ for integer $d$): $x = (x' - p_x)/g_x$, $y = (y' - p_y)/g_y$, clipped to the frame.

Differences from the evaluated Ultralytics pipeline, to settle with the real checkpoints:
1. **Square vs camera-shaped input:** evaluated on labelled validation data and the iPhone walk with the frozen E7 / E3
   (`results/ios/input_shape_v1/`): equal accuracy within noise, but only the camera-shaped exports (`model3a_e7_736x960`,
   `model3b_e3_480x640`) reproduce the evaluated preprocessing box for box. Provisional recommendation: camera-shaped,
   pending the on-device latency benchmark and a team decision. `input_shape_eval.py` reruns the labelled part.
2. Apple's NMS has no `max_det` (300 in Ultralytics); at conf 0.25 that limit is not reached in practice.
3. Resampling: Core Image bilinear / Lanczos instead of OpenCV; measured effect on the fixture is small (above).

## Coordinates

- **Sensor image:** `ARFrame.capturedImage`, landscape (1920 × 1440), origin top-left, $x$ right, $y$ down.
- **Canonical image:** the sensor image rotated 90° clockwise, upright when the phone is held in portrait (the UI is
  locked to portrait). Every detector input, box, mask and overlay uses canonical pixels.
  Sensor point $(x_s, y_s)$ → canonical $(H_s - y_s,\ x_s)$, with $H_s$ the sensor height.
- **Intrinsics:** $f_x' = f_y$, $f_y' = f_x$, $c_x' = H_s - c_y$, $c_y' = c_x$ (from `ARCamera.intrinsics`, per frame).
- **Camera axes:** OpenCV ($x$ right, $y$ down, $z$ forward). Sensor → canonical: $(X, Y, Z) \mapsto (-Y, X, Z)$.
  ARKit's camera axes are $x$ right, $y$ up, $z$ backwards (flip $y$ and $z$ to get OpenCV).
- **Gravity** (unit vector, canonical camera axes), two independent sources:
  ARKit: $\mathbf g = R^\top (0, -1, 0)^\top$ in ARKit camera axes, with $R$ the rotation of `ARCamera.transform`
  (camera to world, world $y$ up), then the axis changes above. CoreMotion (device axes $x$ right, $y$ to the top,
  $z$ out of the screen): $(g_x, g_y, g_z) \mapsto (g_x, -g_y, -g_z)$. Upright portrait gives $(0, 1, 0)$; pitching the
  camera down by $\theta$ gives $(0, \cos\theta, \sin\theta)$. Unit-tested both ways; `recording.py` compares them per frame.
- Device orientation is not the walking direction: the app records the pose; the walking direction is derived later
  from the displacement of the camera position (ADR 0008, Revision 2).

## Threads and frame ownership

ARKit delivers frames on the camera queue. `AppModel.handle` gives each frame to three consumers and returns:
the preview slot (newest buffer only), the recorder (appends to the encoder; files are written on its own queue)
and the inference mailbox (one waiting frame; a newer frame replaces it and counts as *skipped*). One inference worker
runs the enabled models one after another on the newest frame. The camera loop never waits for inference, storage or
the UI. Buffers held from ARKit's pool: one for the preview, at most two for inference (waiting and running), plus
the encoder's frames in flight. Every result carries its frame id and capture time, so its
age is shown and stale boxes are drawn grey with their age.

## Recording

Record button → `Documents/Recordings/<yyyyMMdd-HHmmss>/`:

| file | content |
|---|---|
| `video.mov` | HEVC, sensor frames (landscape, not rotated), presentation time = ARKit timestamp; 2 s fragments survive a crash |
| `frames.csv` | one row per ARKit frame: `frame_id`, `timestamp` (s, uptime), `video_index` (−1 = not written), `status` (written / dropped reason), sensor size, `fx fy cx cy`, `T00..T33` (ARKit camera-to-world, row-major), `tracking`, `gravity_x/y/z` (canonical), `exposure_s`, `depth` |
| `motion.csv` | CoreMotion at 100 Hz, same clock: gravity, attitude quaternion, rotation rate, user acceleration (device axes) |
| `depth/<frame_id>.png`, `confidence/<frame_id>.png` | LiDAR only: uint16 mm (0 = invalid), confidence 0 / 1 / 2, sensor orientation |
| `session.json` | device, OS, resolution, fps, conventions, mount, camera height, notes, counts, final status |

Export: Finder (Mac: iPhone > Files > PedAssist), the Apple Devices app (Windows), the in-app Share button (zip, e.g. AirDrop),
or `xcrun devicectl device copy from --device <id> --domain-type appDataContainer --domain-identifier <bundle id>
--source Documents/Recordings --destination <folder>`. Copy sessions to `$PED_ASSIST_DATA_ROOT/datasets/iphone_spatial/`;
blur faces and plates before they leave the team (`docs/datasets/IPHONE_SPATIAL_CAPTURE.md` §6). Nothing is uploaded.

```bash
.venv-coreml/bin/python deployment/ios/recording.py <session> --sync          # integrity, clock offset and drift
.venv-coreml/bin/python deployment/ios/recording_report.py artifacts/recordings/iphone --out artifacts/recordings/inventory \
    --inventory results/ios/recordings_v1/inventory.json                     # every session: depth scan, profile, manifest
.venv-coreml/bin/python deployment/ios/recording_clip.py <session> --start 120 --end 150 --out artifacts/recordings/clips/<name>
```

Reading sessions from Python (the replay interface for the runtime and the spatial step), the file format, the
transfer checks and the clip tool: [`docs/datasets/IPHONE_RECORDING_FORMAT.md`](../../docs/datasets/IPHONE_RECORDING_FORMAT.md).
Raw sessions on the Mac are in `artifacts/recordings/iphone/` (read-only after transfer).

Start each session with three sharp left-right turns (the sync check needs them). Before the recorder is used for
evaluation: record on the device, run both checks, and confirm the sync offset is within one frame (33 ms).

## Model 3 spatial / temporal component

`Perception/` is the Swift port of `models/hazards/perception/model3.py` (reference `eb61ee0`); all 11 portable
fixtures replay within tolerance (`TEST_RUNNER_PEDASSIST_MODEL3_FIXTURES=<fixture folder> xcodebuild test ...`).
`Model3Live` feeds it the live detectors, gravity, pose and camera rotation; the pose position first passes `PoseFilter` (port of Phase 6C.1 `pose_filter.py`, `7710b4e`; fixtures in `PedAssistTests/Fixtures/pose_filter`, real-walk check in `results/ios/pose_filter_v1`). Details and the proposed LiDAR / Models
1-2 interfaces: `docs/decisions/2026-11-30-ios-runtime-integration.md`.

**LiDAR source `lidar`.** `DepthHazards` / `DepthLevelChanges` / `LidarSource` port the frozen Windows baseline
`lidar_levelchange_dev_v1` (`450bf90`, `models/hazards/spatial/DEPTH_HAZARDS_SPEC.md`): level changes ahead (kerbs,
steps, stair tops) from ARKit scene depth, as flat detections of `elevation_drop` / `elevation_rise` (class group
`level_change` with 3A's `stairs`). Thresholds frozen; validation and on-device cost in `results/ios/lidar_v1/`. Tests:
`TEST_RUNNER_PEDASSIST_DEPTH_FIXTURES=<tests/fixtures/model3_depth>` (24 geometry cases),
`TEST_RUNNER_PEDASSIST_MODEL3_FIXTURES=<tests/fixtures/model3 at 450bf90>` (adds `lidar_level_change`), and
`TEST_RUNNER_PEDASSIST_LIDAR_REPLAY=<make_lidar_replay.py outputs> TEST_RUNNER_PEDASSIST_RECORDINGS=<sessions>`.
Until the Windows branch is merged, the fixtures are a git-ignored extract (`git archive db411a6 tests/fixtures`; the metadata fixtures need `db411a6` or later).

## Models 1 and 2

Lola's handoff of 2026-11-30: Model 1 `model1_lraspp_512` (LR-ASPP MobileNetV3, `d6bf7675…`) and Model 2
`model2_yolov8s_480x640` (YOLOv8s, `76159fc4…`, **provisional**), exported here (the handoff had no Core ML files).
Model 2 runs camera-shaped (480 × 640), the shape of Ultralytics' rectangular letterbox used in her evaluation; the
square 640 export differs from it on 62 of 200 walk frames. Verification: `results/ios/models12_parity_v1/`. Strict
parity (`verify_coreml.py` tolerances) **fails** for both models (float16 at small boxes and mask edges); they are
integrated on a separate application-level acceptance (decisions equal on 198 / 200 and 199 / 200 frames, limits
chosen after measurement), not on strict parity. Rates: Model 1 every 10th / 6th frame, Model 2 every 30th / 4th (normal /
crossing), from `CrossingScheduler`. The overlay colours signal classes (WALK green, DON'T WALK red, countdown
orange, button cyan, vehicle lights dashed as context only) and shows Model 1's mask with its valid-pixel fraction.
Their interpretation is the Swift port of Lola's reference (`Interpretation/`, `feat/interpretation-m12` at `5376743`;
`results/ios/interpretation_port_v1/`): equal to Python on all committed fixtures and on every frame of both
30 November walks with matched observations. **Signal alerts are logged but never spoken**
(`Speaker.signalSpeech = false`, hard-disabled), whatever the speech switch and the speech gates say.

**Speech gates** (`Alerts/SpeechGates.swift`, `docs/decisions/2026-12-01-ios-speech-gates.md`): every spoken
capability has its own runtime gate, all off at launch: Model 1 crosswalk, Model 2 crossing, Model 2 pushbutton, 3A
people and vehicles, 3A common obstacles, 3B surface damage, LiDAR level changes. Speech says nothing until both the
speech switch and the capability's gate are on (panel, "Speech gates"; or `-speech-gates name,name` for measurements).
The last three have no agreed phrase and stay silent even when on.

**Replacing Model 2** (e.g. the masked-loss retrain) changes data, not code:
1. Put the new `best.pt` at a new path, e.g. `artifacts/weights/signals/<run>/best.pt`.
2. In `ModelCatalog.json`, set `weights` and `sha256` of both `model2_yolov8s_480x640` and `model2_yolov8s_640`
   (same classes in the same order; the export stops on a checksum or class-order mismatch).
3. `.venv-coreml/bin/python deployment/ios/export_coreml.py model2_yolov8s_480x640 model2_yolov8s_640`
4. `verify_coreml.py model2_yolov8s_480x640 --images results/ios/models12_parity_v1/images_model2.txt --out results/ios/<run>/`
5. Rebuild: the build phase bundles the new compiled model; the app checks its embedded checksum against the catalog.

## Builds for another iPhone (e.g. Lola's)

A free Personal Team profile lists the devices it allows and lasts 7 days, so a build for a new phone is rebuilt with
that phone connected and registered (no password: Xcode uses its signed-in account). Bundle only the demo models:

```bash
mkdir -p artifacts/exports/coreml/demo_models && cp -Rc artifacts/exports/coreml/compiled/{model1_lraspp_512,model2_yolov8s_480x640,model3a_e7_736x960,model3b_e3_480x640}.mlmodelc artifacts/exports/coreml/demo_models/
xcodebuild build -project deployment/ios/PedAssist.xcodeproj -scheme PedAssist -configuration Release \
    -destination 'id=<UDID>' -allowProvisioningUpdates -allowProvisioningDeviceRegistration \
    PEDASSIST_MODELS_DIR=$PWD/artifacts/exports/coreml/demo_models
```

Save the app under its own name in `artifacts/builds/`, install with `install_build.sh <build> <UDID>` (name the
UDID: two phones may be connected), and on the new phone trust the developer once (Settings > General > VPN & Device
Management). An IPA is `Payload/PedAssist.app` zipped outside the iCloud-synced folder; it is development-signed,
installs only on the profile's devices and stops working when the profile expires (`security cms -D -i
PedAssist.app/embedded.mobileprovision` shows the devices and `ExpirationDate`).

## Demonstration and on-device benchmark

- **Demo:** the diagnostics panel's "Demo: Models 1, 2, 3A, 3B + LiDAR" button (or launch argument `-demo`) runs the
  current models (`AppModel.demo`): `model3a_e7_736x960` every 2nd frame, `model3b_e3_480x640` every 6th, Model 1
  `model1_lraspp_512` and Model 2 `model2_yolov8s_480x640` at the crossing scheduler's rates, on the Neural Engine,
  with boxes over the preview, and the LiDAR geometry on every frame (30 Hz, CPU; the panel's selector or
  `-lidar-every 2` gives the 15 Hz fallback, 0 = off). The demo keeps the screen awake. Models load when switched on
  and unload when switched off; nothing is remembered across launches; a model switched on by hand uses its role's
  demo rate. The panel groups the models: **Current** (the demo preset), **Legacy and alternative** (earlier or
  square-input variants, collapsed) and **Test fixtures** (tooling, collapsed); catalog models left out of a build are
  counted in one line.
- **Benchmark:** the "Benchmark" button or `xcrun devicectl device process launch --device <id> <bundle id> -benchmark 1`
  (`-benchmark 0.1` = 10 % length) runs `BenchmarkPlan.standard` (~17 min) on the live camera; copy
  `Documents/Benchmarks/<time>` off the phone and run `benchmark_report.py`. Results: `results/ios/device_benchmark_v1/`.
  Keep the phone still and preferably unplugged (charging heats it).
- **Pipeline measurement:** `-demo -pipeline-log` logs the real demonstration pipeline (every model and LiDAR run
  with its outcome, every processed frame, thermal state, memory and camera twice a second) to
  `Documents/Benchmarks/pipeline-<time>/`; `-force-crossing` holds the crossing-mode rates, `-demo-only id,id` runs a
  subset (with `-lidar-every 0` for no LiDAR), `-pipeline-seconds n` stops after n seconds. Summarise with
  `python deployment/ios/pipeline_report.py <folder>`. Measurement only, never in a demonstration.
  `sh deployment/ios/pipeline_bench.sh <device id> <out>` runs the agreed set (~26 min): each network alone at its
  crossing rate, LiDAR alone, all at the normal rates, all in crossing mode, and 10 min sustained in crossing mode.

## Tests

```bash
cd deployment/ios
xcodebuild test -project PedAssist.xcodeproj -scheme PedAssist -destination 'platform=iOS Simulator,name=iPhone 17 Pro'
# with Core ML parity and the recorder's session copied out for recording.py:
TEST_RUNNER_PEDASSIST_EXPORTS=$PWD/../../artifacts/exports/coreml TEST_RUNNER_PEDASSIST_RECORDING_OUT=/tmp/rec xcodebuild test ...
```

The parity tests skip unless the exports and `verify_*.json` exist. Simulator and Mac timings say nothing about the
iPhone; latency, throughput and thermal behaviour must be measured on the device (`ACCEPTANCE.md` for the
interpretation build). Known Python failure on macOS, pre-existing and not caused by the iOS work:
`tests/runtime/test_pipeline.py::test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]` uses a
Windows path (a backslash is a filename character on macOS); it fails identically on `2c0b34b`.

Repository-wide changes for this folder: `.gitignore` ignores `Config/Signing.local.xcconfig` and `.venv-coreml/`;
`tests/deployment/` tests the recording reader's conventions.
