# PR #7 (Models 1 / 2 interpretation): Swift integration plan (2026-12-01)

**Status:** ported on `feat/ios-interpretation-port` (2026-12-01, authorized by Daniel) from the corrected reference
`5376743`; results in `results/ios/interpretation_port_v1/`. The text below is the original plan and review.
Originally: plan only. Reviewed `feat/interpretation-m12` at `137b3ba` (Lola) without merging or porting it. The
architecture is accepted in principle; the corrections listed below are Lola's to make in her reference. The iPhone
keeps its scaffold (`UnifiedRuntime`, the IoU confirmation and 15-run vote in `AlertManager`), marked provisional,
and pedestrian signal speech stays off (`Speaker.signalSpeech = false`) until the port is validated.

## What PR #7 provides

| Python (PR #7) | role | Swift target |
|---|---|---|
| `models/context/crossing.py` | per Model 1 run: presence, ground footprint, near / far, side, on path, crossing angle, truncation | new `Interpretation/CrossingObserver.swift` |
| `models/context/context_state.py` | crossing mode (enter on one present run, a decided signal or a button ≥ 0.40; leave 3 s later) and geometry smoothed over 1.5 s | replaces the mode logic in `Alerts/CrossingScheduler.swift` (its rates stay) |
| `models/signals/heads.py` | signal heads followed independently of state (centre distance in head sizes), countdown attached to its head | new `Interpretation/SignalHeads.swift` |
| `models/signals/signal_state.py` | per head: walk / dont_walk / unknown in a 1.2 s time window, flashing hand; relevant head by bearing | new `Interpretation/SignalInterpreter.swift`; replaces `AlertManager.signal()` and the IoU confirmation of `ped_*` |
| `ped_assist/scheduler.py` | subsystem intervals counted from each one's last run | already how `InferenceRunner` counts (`lastRunFrame`); test only |
| `tests/fixtures/interpretation/` | 12 signal scenarios, 4 crossing cases, 300 scheduled frames | `PedAssistTests/InterpretationFixtureTests.swift` (same pattern as `Model3FixtureTests`) |

## Reusable Swift infrastructure (already validated against Python fixtures)

- Ground-plane geometry, `Perception/SpatialGeometry.swift`: `groundToImage`, `imageToHorizon`, `pitch`, `focalPx`,
  `priorHorizon`, `horizonFromGravity`, `SpatialConfig` (the same `models/hazards/spatial/geometry.py` PR #7 imports).
- Per-frame horizon from ARKit gravity, and the **ARKit walking-direction estimator** with pose rejection
  (`Perception/SpatialTemporal.swift` walking, `Perception/PoseFilter.swift`, run by `Model3Live`): this is the
  estimator review item 3 asks to share.
- Model outputs: `SegmentationMask` (letterbox-resolution mask, valid-pixel fraction) and `Detection` (canonical
  frame pixels), both checked against PyTorch on 200 walk frames each (`results/ios/models12_parity_v1`).
- Rates, crossing-mode switching and the alert path: `InferenceRunner.setRate`, `CrossingScheduler` intervals,
  `UnifiedRuntime.step`, `AlertManager` priorities, cooldowns and APS preference, `Speaker`, `Phrases` (unchanged).
- Measurement: `Diagnostics/PipelineLog.swift` (`-pipeline-log`) records every run and frame, for checking the port's
  cost on the phone.

## Interface requirements for the updated reference

1. **Probability map.** Our Core ML export outputs `logits` (1 × 2 × 512 × 512); PR #7 expects `crosswalk_prob`.
   The port computes p = 1 / (1 + exp(l₀ − l₁)) (the 2-class softmax), so no re-export is needed. `crossing.py`
   up-samples the map to the full W × H image (bilinear) before the presence fraction and the ground-grid
   sampling; the phone keeps the 384 × 512 letterbox region. Ask Lola to define the fraction on the letterbox
   region's valid pixels (what her evaluation measured) and to sample the ground grid with a bilinear lookup in that
   map, so the port does not allocate a 1440 × 1920 float map 5 times a second.
2. **Walking direction input.** `SignalInterpreter.update` and `observe_crossing` take a horizon but no walking
   direction; without a crossing angle the target bearing is 0 (the camera axis). Add an explicit
   `walking_deg` (or a horizon whose heading is the walking direction, as Model 3 uses `headingFor`), supplied by the
   shared ARKit estimator, with its sigma and state (walking / stationary / unknown).
3. **Time base and missing runs.** Inputs carry capture timestamps (camera clock). Only executed Model 2 runs call
   `update`; a skipped or delayed run adds nothing, never a `none` observation. A failed run is also absent. Please
   confirm the window rules assume this (a `none` today means "ran and did not see the head").
4. **Detection input.** Boxes in canonical frame pixels at the detector floor (conf ≥ 0.25, NMS IoU 0.45) from the
   camera-shaped 480 × 640 input, which reproduces Ultralytics' rectangular letterbox (the shape `replay_m12.py`
   and her evaluation use). The 0.40 decision threshold stays inside the interpreter.
5. **Outputs to the alert manager.** Announce on `SignalObservation.state` changes with the existing phrases
   (WALK, DON'T WALK, the uncertainty phrase); flashing counts as DON'T WALK; countdown adds no phrase. The APS
   preference and all priorities and cooldowns stay as agreed.
6. **Fixtures.** Regenerate `tests/fixtures/interpretation/` after the corrections, including scenarios for each
   correction below, and record the reference commit.

## Corrections pending in the reference (not made here)

| item | where in `137b3ba` | what the port waits for |
|---|---|---|
| Fresh evidence for WALK | `head_state`: WALK holds for the whole 1.2 s window even when the latest run did not see go | WALK only when the newest observation of the head is go (or within a stated maximum age) |
| DON'T WALK precedence | `head_state` tests WALK before DON'T WALK, so 2 stops 0.6–1.2 s back plus later go runs give WALK | test DON'T WALK first when both predicates hold |
| Shared walking direction | `SignalInterpreter.update` target 0 without a crossing angle | requirement 2 above |
| Relevant head ambiguity | rivals only among heads within 35°, `unknown` rivals ignored, ties by history length | rule for two heads with similar bearing (e.g. both directions visible), including unknown and countdown-only heads |
| Axial angle smoothing | `ContextState.at` takes the median of angles in −90…90°, so 89° and −89° average to about 0° | axial mean (double-angle: mean of cos 2θ, sin 2θ, then half the angle) |

## Port order (after the updated reference arrives)

1. Fixture tests first (signals, crossing, schedule), failing.
2. `SignalHeads` + `SignalInterpreter` (pure Swift, no ML), until the 12 signal scenarios match exactly.
3. `CrossingObserver` (probability map, ground grid, connected components, PCA axis) until the 4 cases match within
   1e-3 (angles 0.1°); `ContextState` with the axial smoothing.
4. Wire into `UnifiedRuntime.step`: the horizon and walking direction from `Model3Live`'s latest output (also on
   frames where 3A / 3B did not run); `AlertManager` announces from `SignalObservation`; the scheduler takes its mode
   from `ContextState`. Remove the scaffold's IoU confirmation and 15-run vote for `ped_*` in the same change.
5. Replay both 30 November walks on the Mac (`replay_m12.py` vs the Swift port on the same detections), then a
   device run with `-pipeline-log` to confirm the cost. Signal speech is enabled only after the team reviews these.

The 2026-12-01 morning walks are held out for LiDAR (`2026-12-01-heldout-morning-walks.md`) and are not used here.

## Not changed by this plan

Phrases, priorities, cooldowns and the banned-word rules; Model 3, LiDAR v1 and their rates; the Model 1 / 2 rates
(3 / 5 Hz, 1 / 7.5 Hz). Model 2 stays provisional (masked-loss retrain pending): a new checkpoint changes the
catalog's weights and SHA-256 only (`deployment/ios/README.md`, "Models 1 and 2").

## Compatibility review of the corrected reference (`5376743`, 2026-12-01 evening)

Checked in an isolated worktree of `feat/interpretation-m12` at `5376743` (Lola's timestamp fixture correction).
Nothing is ported.

- **Changed since `44d34ab`:** fixtures, `make_interpretation_fixtures.py`, a fixture test and the decision document.
  No interpretation module changed (`crossing.py`, `context_state.py`, `heads.py`, `signal_state.py`,
  `scheduler.py`). `bcb9f3e` records Lola's visual review: all 11 remaining night WALK episodes were Model 2 false
  positives (lit windows, large dark regions), so WALK from the current checkpoint is not trustworthy. Signal speech
  stays hard-disabled.
- **The timestamp discrepancy is resolved.** Times are stored at full precision.
  - The committed JSON, read back and replayed through the reference, gives **0 mismatches**: 26 signal scenarios
    with their `state_at` queries, and 6 crossing cases.
  - The same check on the old `44d34ab` fixtures still gives the 1 flip (`dont_walk_to_walk`, 2.933333 s).
- **The fixtures reproduce.**
  - The reference tests pass on the Mac (107 / 107).
  - A regeneration on the Mac equals the committed files in every expected output. Only input box coordinates differ,
    by at most 2.3 × 10⁻¹³ px, in 5 scenarios: the last bit of `tan()` differs between macOS and Windows. This is
    within the reference's 10⁻⁶ regeneration tolerance, and irrelevant to the port, which reads the committed files.
- **The fixtures suit exact Swift parity.** Swift's `JSONSerialization` reads all 593 fixture times bit for bit as a
  correctly rounded parse does. Use them unchanged as `Double`; do not round.
- **The saved draft port** (`artifacts/handoffs/pr7_port_wip_20261201/`, git-ignored) applies cleanly on
  `feat/ios-speech-gates` (`762f1e5`) and touches none of the files the gates changed. Its logic follows `44d34ab`,
  which the correction does not change. It was never compiled or tested. Still missing:
  - the fixture tests;
  - `AlertManager` announcing from `SignalObservation` instead of the scaffold vote. With the gates, the
    "Model 2 crossing" trigger becomes a fresh decided signal; signal alerts keep capability `.signal`, so they are
    never spoken;
  - the schedule fixture test;
  - the replay comparison;
  - the device cost measurement.
- **PR #8 (`exp/m2-verification` at `b84ddb1`).** It is based on `bcb9f3e` and merges with `5376743` without
  conflicts. It changes no interpretation module. It adds `models/signals/verify.py` between the detector and
  `SignalInterpreter`, with three checks:

  | check | what it needs from the app |
  |---|---|
  | geometry | the box only |
  | colour | the frame's pixels inside each `ped_go` box, as OpenCV HSV (H 0–179). The port must reproduce `cv2.cvtColor` on a crop of the canonical frame at the Model 2 run |
  | crosswalk context | WALK only with a present Model 1 observation within 3 s, applied to each run **and** to every read between runs. With it on, signals no longer enter crossing mode; only pushbuttons and the crosswalk do |

  If the team adopts PR #8 (configuration E4), these become part of the port and of its fixtures. They should be
  frozen in the reference first.
- **Decision after the Windows spatial audit (2026-12-01): geometric verification is rejected and is not ported.**
  The colour check and the crosswalk-context gate are not decided. Only an adopted, frozen version is ported.
- **The draft's interpretation types against the corrected fixtures** (throwaway worktree, simulator; nothing ported
  to a branch). Two errors had to be corrected first:
  - **Compile error:** a `(Bool, Double)` tuple comparison in `CrossingObserver`. Swift's `Bool` is not ordered; the
    fix is to compare `on_path` as 0 / 1.
  - **Bilinear sampling:** the draft rounded sample positions to 1/32 pixel, assuming OpenCV's fixed-point remap.
    OpenCV 5.1, which the Mac reference runs, samples float maps exactly: within 8 × 10⁻⁸ of `cv2.remap`, against
    0.024 for the 1/32 rule. With the 1/32 rule, `elongation` was off by up to 0.13 % and `confidence` by up to
    0.0018 in 5 of the 6 crossing cases.

  **Result after the two corrections: 0 mismatches** in:
  - all 26 signal scenarios (557 runs, 8 `state_at` queries);
  - the 6 crossing cases;
  - the 3 context cases (9 queries);
  - the 300-frame schedule (`InferenceRunner.isDue`).

  The corrected interpretation files and the check are saved beside the original draft
  (`pr7_port_interpretation_fixturecheck_5376743.patch`, git-ignored). The port can start from them once approved.
  Still open: the runtime and alert-manager wiring, the replay of both walks with matched observations, and the
  on-device cost measurement.
