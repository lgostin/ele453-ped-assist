# Models 1 / 2 interpretation: Python reference for the iPhone port (2026-11-30)

**Status:** Accepted with corrections (Daniel, 2026-12-01; revision below). Originally proposed by Lola. Reference implementation for the parts the iPhone scaffold marks as Lola's
(`2026-11-30-ios-alerts-and-scheduler.md`): Model 1 crossing geometry, Model 2 signal state over time, crossing-mode
hysteresis, and a deterministic schedule for replay. Tested on synthetic inputs only; **not yet run on iPhone
recordings**. Shared code (`ped_assist/scheduler.py`) and the output types below need team agreement.

## Selected models and thresholds

LR-ASPP 512 (`d6bf7675…`) and YOLOv8s 640 (`76159fc4…`), as Daniel proposed from the sweep
(`results/sweeps/2026-11-30_size_capacity/`). Model 2: detector floor 0.25, NMS IoU 0.45, decision confidence 0.40.
Model 1: pixel P(crosswalk) ≥ 0.5, presence fraction ≥ 0.005 of the valid (non-letterbox) pixels.

## Outputs (proposed contract)

`CrossingObservation` (`models/context/crossing.py`), per Model 1 run: `present`, `fraction`, and the geometry of the
chosen crosswalk footprint measured on the ground plane (Model 3's `models/hazards/spatial/geometry.py`, horizon
from gravity): `near` / `far` (camera heights), `lateral`, `side` (left / ahead / right of the walking corridor),
`on_path`, `angle_deg` (crossing direction relative to the walking direction, PCA long axis, unknown below
elongation 1.4), `aligned` (within 20°), `truncated` (the footprint reaches the image bottom).

`CrossingContext` (`models/context/context_state.py`): crossing mode with hysteresis — enter on one Model 1 run with
the crosswalk present, a signal head in a decided state, or a pushbutton ≥ 0.40; leave 3 s after the last evidence —
and the geometry smoothed by the median over the last 1.5 s.

`SignalObservation` (`models/signals/signal_state.py`), per Model 2 run: `state` (walk / dont_walk / unknown / none),
`flashing`, `countdown`, `head_id`, `bearing_deg`, `reason`.

## Signal rules (answers the latency item of the iPhone note)

Heads are followed independently of their state (`models/signals/heads.py`): the shared IoU tracker is per class, so
a head that changes from go to stop would restart its 3-hit confirmation exactly at the change. The state uses a
**time window** (1.2 s), not 15 runs, so the delay no longer depends on the run rate:

| rule | evidence | delay at 7.5 Hz | at 1 Hz |
|---|---|---|---|
| DON'T WALK | 2 stop observations in the window, or a flashing hand (stop / none alternating) | 2 runs, ≈ 0.13 s | ≈ 1 s |
| WALK | go over ≥ 0.3 s, ≥ 2 runs, ≥ 70 % of sightings, none of stop / conflict / countdown-only in the last 0.6 s | ≈ 0.4 s (0.5 s after DON'T WALK ends) | ≈ 1 s |
| unknown | seen, but neither rule holds; go and stop in one head is a conflict | | |

DON'T WALK needs little evidence and wins disagreements; WALK is never inferred from a countdown alone or from a
single run. The relevant head is the one whose bearing is closest to Model 1's crossing direction (or the walking
direction), within 35°; another differently-stated head within 10° of it makes the result unknown.

## Integration proposal

- The alert manager's step 3 (`ped_assist/alerts/manager.py`) would announce on `SignalObservation.state` changes
  (WALK / DON'T WALK / the uncertainty phrase), replacing its 15-run vote and the IoU confirmation for `ped_*`
  classes. Phrases, priorities and the APS preference stay as they are.
- `ped_assist/scheduler.py` mirrors the iPhone's provisional intervals (Model 1 every 10 / 6 frames, Model 2 every
  30 / 4, Model 3 unchanged), counting from each subsystem's last run so entering crossing mode takes effect at once.
- Swift port fixtures: `tests/fixtures/interpretation/` (`models/signals/make_interpretation_fixtures.py`): 12 signal
  scenarios, 4 crossing cases, 300 scheduled frames.

## Not done / open

- No real footage yet: `models/signals/replay_m12.py` replays both models and the interpretation over a PedAssist
  session (`deployment/ios/replay.py`, gravity horizon) or a video and writes a timeline and the state changes.
  Thresholds and windows must be checked on the recorded walks before the port is frozen.
- Model 2's training used the source-level class-loss mask with mosaic, which the 2026-11-29 note shows is wrong for
  mixed-source mosaics; the selected YOLOv8s 640 is affected like the earlier runs. A retrain with the corrected
  loss (`models/hazards/masked_loss.py`, mosaic off) is Lola's decision.

## Revision 2026-12-01 (review: `2026-12-01-pr7-swift-integration-plan.md` and the team's interface decisions)

| item | change in the reference |
|---|---|
| Fresh evidence for WALK | WALK needs the head's newest observation to be go; one completed run without go ends it (`stale_walk_misses`). `SignalInterpreter.state_at(t)` downgrades the last state to unknown once no Model 2 run has completed for 1.5 s (`stale_walk_no_runs`). |
| DON'T WALK precedence | `head_state` tests DON'T WALK first: 2 stops in the 1.2 s window win over fresh go (`stop_precedence`; the stop-to-go change now announces WALK ≈ 1.2 s after the last stop instead of 0.6 s). |
| Walking direction | `Walking(psi, sd, state, tracking)` from Model 3's estimator (`models/hazards/spatial/walking.py`) is an explicit input of `observe_crossing` and `SignalInterpreter.update`. Crossing angles and head bearings are measured from the walking direction (`with_walking` horizon); `aligned` is unknown unless the walking direction is known to better than 20°. |
| Competing heads | The closest head to the target wins (ties: lower id); any other head within 10° of it (or within the walking direction's 1-sigma when no crossing direction is known) whose state differs, including unknown and countdown-only heads, makes the result unknown (`competing_countdown`, `walking_offset_unknown`, `both_directions_*`). |
| Axial angle smoothing | `CrossingContext.angle_deg` is the double-angle mean over 1.5 s, unknown when the mean resultant length R < 0.5 (`axial_wrap_at_90`, `axial_disagreement`). |
| Presence and grid sampling | Presence is the fraction of the letterbox's valid pixels; the ground grid samples the letterbox map bilinearly (`cv2.remap`), no full-resolution map. `prob_from_logits` accepts the Core ML `logits`. |
| Detections, intrinsics, time | Canonical frame pixels at the 0.25 floor / NMS 0.45; 0.40 applied in the interpreter. `cfg.focal_ratio` = fx / max(W, H) per frame. Times are capture timestamps. |
| Absent vs empty runs | Only completed runs call `update`; skipped, failed or delayed runs add nothing (`irregular_runs`). A completed run without a known head adds `none` to that head. |

Fixtures: `tests/fixtures/interpretation/` now holds 21 signal scenarios (with `state_at` queries and walking input),
6 crossing cases (including a camera turned 15° from the walking direction and an unknown walking direction),
3 context cases and the 300-frame schedule. Signal speech stays off until integrated validation.

Interface decisions (Daniel, review of 31cfb2a): WALK ends at the first completed run without go, no grace period;
only ARKit tracking `normal` supplies new pose measurements, through Model 3's pose rejection and fallback
(PoseFilter, "degraded" composition); `state_at()` never refreshes crossing-mode evidence, only fresh completed
observations do (`ContextState.add_model2` ignores an observation older than the run time).

Camera pans between runs: crossing angles and head bearings are measured from the walking direction, so a pan
between a Model 1 and a Model 2 run does not move the target. Head association is by image distance, and a far head
(about 40 px) moves more than its own size when the phone turns about 2 degrees between runs, so
`SignalInterpreter.update` takes the frame's ARKit `camera_yaw` (optional) and moves the tracked heads by the yaw
change before matching. Without a yaw the heads restart in a fast pan and WALK is not reached (safe, but late).
Fixtures: `pan_swing_with_yaw` (+-20 degrees, up to 63 degrees/s), `pan_swing_without_yaw`, `pan_after_crossing_seen`;
the pan scenarios carry walking and camera yaw per run.
