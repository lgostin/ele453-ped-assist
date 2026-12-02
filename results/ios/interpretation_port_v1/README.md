# Models 1 / 2 interpretation on the iPhone: Swift port of PR #7 and its parity (2026-12-01)

**What.** `deployment/ios/PedAssist/Interpretation/` ports Lola's frozen Python reference (`feat/interpretation-m12`
at `5376743`):

| Swift file | Python module |
|---|---|
| `CrossingObserver` | `models/context/crossing.py` |
| `ContextState` | `context_state.py` |
| `SignalHeads` | `models/signals/heads.py` |
| `SignalInterpreter` | `signal_state.py` |

The schedule rule follows `ped_assist/scheduler.py` (`InferenceRunner.isDue`; crossing mode read at each frame's
capture time). Branch `feat/ios-interpretation-port`. No model, threshold, rate or LiDAR code changed, and PR #8's
verification checks are not included. Pedestrian signal speech stays hard-disabled.

Two errors of the earlier draft were corrected before the port:
- a `(Bool, Double)` tuple comparison, which does not compile in Swift;
- 1/32-pixel sample positions. OpenCV 5.1 samples float maps exactly: within 8 × 10⁻⁸ of `cv2.remap`.

## 1. Committed fixtures (`PedAssistTests/InterpretationFixtureTests`)

The 36 reference fixtures are copied unchanged into the test bundle as `m12_*.json`. Times are used exactly as stored;
Swift's JSON parser reads all 593 of them bit for bit.

| set | result |
|---|---|
| 26 signal scenarios: 557 runs, 8 `state_at` queries | 0 mismatches (state, flashing, countdown, head id, bearing ≤ 0.1°, reason) |
| 6 crossing cases | 0 mismatches (numbers ≤ 10⁻³, angles ≤ 0.1° axial) |
| 3 context cases, 9 queries | 0 mismatches |
| 300-frame schedule | 0 mismatches (the app's own intervals) |

## 2. Matched-observation replay of both 30 November walks (`PedAssistTests/InterpretationReplayTests`)

**Method.**
- **Python run:** `deployment/ios/m12_replay_dump.py` runs `replay_m12.py` at `5376743` unchanged on each development
  walk, wrapping its functions to record every input and output:
  - per frame: crossing mode and the subsystems due;
  - per Model 1 run: the 512 × 512 probability map, horizon, focal ratio and walking estimate;
  - per Model 2 run: the detections at full precision, inputs and expected output.
- **Swift run:** it gets exactly those inputs, so Core ML plays no part. It keeps its own `ContextState` and scheduler
  and compares every frame.
- **Conditions:**
  - Mac (M3 Max), PyTorch 2.11 CPU, OpenCV 5.1.0, Ultralytics 8.4.220;
  - Model 1 `d6bf7675`, Model 2 `76159fc4`;
  - Model 3's PoseFilter (`7710b4e`, identical at `450bf90`).
- **Reproducibility:** Python wall time was 683 s by day and 527 s at night. The model outputs are those of this Mac,
  so the run counts differ slightly from Lola's CUDA run (day 2,862 / 1,882 runs there).
- **Data privacy:** the dumps stay outside git, with the recordings. This folder holds counts and timings only
  (`interpretation_replay.json`).

| | day `20261130-151440` | night `20261130-185958` |
|---|---|---|
| frames | 25,460 | 17,615 |
| crossing-mode decisions different from Python | **0** | **0** |
| frames with a different set of subsystems due | **0** | **0** |
| Model 1 runs, fields different (13 fields each) | 2,846, **0** | 2,102, **0** |
| Model 2 runs, fields different (7 fields each) | 1,829, **0** | 1,700, **0** |
| smoothed crossing direction given to the signal interpreter, different | 0 | 0 |
| crossing-mode refreshes by the alert loop's stale reads (expected 0) | **0** | **0** |
| signal states (Swift = Python) | DON'T WALK 34, unknown 258, none 1,537, WALK 0 | DON'T WALK 136, unknown 441, none 1,105, WALK 18 |

The 18 night WALK runs are the Model 2 false positives of Lola's visual review (`bcb9f3e`). The port reproduces them
exactly, as it must. That is why signal speech stays hard-disabled until a validated Model 2.

## 3. Cost

**Mac (simulator, optimized build).** Not phone timings; the phone measurement needs a build installed, which waits
for approval.

| part | per | mean | p95 | max |
|---|---|---|---|---|
| `CrossingObserver.observe` (14,036-point ground grid, components, PCA) | Model 1 run | 0.34–0.35 ms | 0.39–0.43 ms | 0.76 ms |
| logits → probability map (512 × 512) | Model 1 run | 0.74 ms | 0.74 ms | 1.0 ms |
| `SignalInterpreter.update` | Model 2 run | 0.005–0.008 ms | 0.010–0.018 ms | 0.12 ms |
| `ContextState.at` | frame | 0.0002 ms | 0.0014 ms | 0.06 ms |

**On the phone,** `-pipeline-log` now also writes `interpretation.csv` for every processed frame:
- the interpretation time;
- whether Model 1 and Model 2 ran;
- the signal state;
- the crossing mode.

`pipeline_report.py` summarises it. The probability map is decoded in Model 1's `post_ms`. Memory: one 1 MB float
map per Model 1 result.

## 4. Runtime behaviour covered by tests

`RuntimeInterpretationTests`, `AlertTests`, `HazardAnnouncementTests` and `SpeechGateTests` cover:
- A skipped or failed run is absent from a frame's outputs and adds nothing.
- A signal state older than 1.5 s reads as unknown ("stale: no recent Model 2 run") and never refreshes crossing mode.
  Crossing mode ends 3 s after the last fresh evidence.
- A present crosswalk enters crossing mode through the scheduler on the next frame.
- A fresh, decided signal is crossing evidence, and it is the "Model 2 crossing" gate's trigger.
- Signal alerts are produced for the log and never spoken, even with speech and every gate on.
- The hazard phrases "Drop ahead", "Raised surface ahead" (LiDAR v1, priority 1, 4 s) and "Pole ahead" (3A, priority
  3, 8 s):
  - announced once per track, on first eligibility;
  - only behind their gates (off by default) and class lists;
  - checked against the shared fixture generated from `ped_assist/alerts/hazard_announcements.py`.

## Not done here

- The on-device check: interpretation cost, memory and thermal state with `-pipeline-log`, and a demo run. It needs
  approval to install.
- The held-out 1 December walks stay untouched.
- A new Model 2 checkpoint changes only the catalog. The interpretation reads class names (`ped_go`, `ped_stop`,
  `ped_countdown`, `aps_button`), not a checkpoint.

## Reproduce

From the repository root on the Mac. The dumps derive from private recordings: keep them outside git and off
cloud-synced folders. Python takes about 11 + 9 minutes on CPU. Create the reference tree once:

```bash
git worktree add --detach artifacts/reference/m12_5376743_worktree 5376743
```

Then, for each walk `<session>` (`20261130-151440`, `20261130-185958`):

```bash
.venv-coreml/bin/python deployment/ios/m12_replay_dump.py artifacts/reference/m12_5376743_worktree artifacts/recordings/iphone/<session> --out <dump folder>/<session> -- --loaders deployment/ios --pose-filter artifacts/reference/lidar_450bf90/models/hazards/perception/pose_filter.py --m1 artifacts/weights/context/lraspp_mbv3_all_512_v2/best.pt --m2 artifacts/weights/signals/yolov8s_640_masked_v2/best.pt
```

Then the Swift replay:

```bash
cd deployment/ios && TEST_RUNNER_PEDASSIST_M12_REPLAY=<dump folder> TEST_RUNNER_PEDASSIST_M12_REPLAY_OUT=<out> xcodebuild test -project PedAssist.xcodeproj -scheme PedAssist -configuration Release ENABLE_TESTABILITY=YES -destination 'platform=iOS Simulator,name=iPhone 17 Pro' -only-testing:PedAssistTests/InterpretationReplayTests
```

Use the Release configuration for timings; Debug is about 90× slower for `CrossingObserver`.
