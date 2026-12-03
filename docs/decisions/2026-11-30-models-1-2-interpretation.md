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

## Validation 2026-12-01: real-recording replay (review of 262a44c)

**What this is and is not.** The two recordings are not annotated. Every number below describes what the pipeline
did (how often it said WALK, for how long, under which conditions); none of it is an accuracy, precision or recall
figure. WALK and DON'T WALK episodes are listed for manual review against the frames, which only the team does on its
own machines (the recordings and frames are private and were not copied anywhere else).

### Conditions

| item | value |
|---|---|
| reference code | `feat/interpretation-m12` at 5b62fce (interpretation), replay tooling d576812 |
| sessions | 20261130-151440 (day, 848.4 s, 25,460 frames), 20261130-185958 (night, 588.6 s, 17,615 frames); Daniel's no-depth package, tar and manifest SHA-256 verified (`46e17383…`, `1202cc44…`), loaders `feat/ios-deployment` 3cd1759 |
| per-frame inputs | capture timestamps, canonical 1440 × 1920 frames, intrinsics (focal ratio fx / 1920 per frame), gravity horizon, ARKit pose through Model 3's PoseFilter (`pose_filter.py` from `feat/model3-rgb-baseline`, "degraded" composition, tracking `normal` only), camera yaw to the signal interpreter |
| models | Model 1 `lraspp_mbv3_all_512_v2` (d6bf7675), Model 2 `yolov8s_640_masked_v2` (76159fc4, Ultralytics 8.4.220, imgsz 640, conf 0.25, NMS 0.45); decision threshold 0.40 |
| schedule | shared scheduler: Model 1 every 10 / 6 frames, Model 2 every 30 / 4 frames (normal / crossing mode), counted from each model's last run |
| machine | Windows desktop, RTX 5060 Ti, torch 2.11 + CUDA 12.8; timings are not phone timings |
| command | `replay_m12.py <session> --loaders <package>/tools --pose-filter <pose_filter.py> --snapshots`, then `summarize_replay.py`; full table in `results/interpretation/replay_20261130/summary.md` |

Two full runs of the same code gave identical model outputs (all 5,594 / 4,463 timeline lines), so the replay is
deterministic on this machine.

### Results

| | day | night |
|---|---|---|
| Model 1 / Model 2 completed runs (errors) | 2,862 / 1,882 (0) | 2,118 / 1,756 (0) |
| ARKit tracking normal; walking state at Model 2 runs | 100 %; walking 88 %, stationary 4 %, assumed 3 %, unknown 5 % | 100 %; walking 91 %, stationary 7 %, unknown 1 % |
| Model 2 runs with ped_go ≥ 0.40 / ped_stop ≥ 0.40 | 1 / 57 | 125 / 179 |
| runs with state WALK / DON'T WALK / unknown / none | 0 / 46 / 286 / 1,550 | 18 / 125 / 496 / 1,117 |
| WALK episodes (longest) | 0 | 11 (4 runs, 0.4 s) |
| crossing mode: share of time, episodes, median length | 19 %, 16, 4.5 s | 31 %, 22, 3.0 s |
| state_at() refreshes of crossing-mode evidence (polled every frame) | 0 | 0 |
| crossing mode at a run without a fresh observation within 3 s | 0 | 0 |
| fast pans (≥ 30°/s between Model 2 runs) with a tracked head; head kept | 7; 7 | 42; 42 |

**False WALK.** One WALK was wrong by the rules' own intent and is fixed (7ddf096, 5b62fce). Night, 105.2 s: a go
head 14° from the crossing direction was announced while a head at 4° had been DON'T WALK 0.27 s earlier; that head
was not detected for one decision window (a flashing or missed stop at night), its state became `none`, and it left
the rival check. A head that was DON'T WALK within WINDOW_S and is not seen now is now "held": it is never followed,
but it stays in the rival check as DON'T WALK. In the replays this removes that WALK and changes nothing else except
`none` → `unknown` runs (24 day, 25 night) while a held head is in view; DON'T WALK counts are unchanged. Regression
scenarios `stop_head_unseen_rival_go` (WALK at 2.27 s before the fix, never after) and `stop_head_unseen_rival_stop`.
After the fix, no WALK run has a DON'T WALK head within 1.5 s before it. The remaining 11 night WALK episodes
(46.3, 50.3, 50.8, 65.4, 67.3–67.4, 68.0, 69.3–69.5, 326.7–327.1, 349.0–349.2, 349.4–349.6, 350.1 s) have go
confidences 0.4–0.8, bearings −8° to +16° and no rival head; they were reviewed visually afterwards (next section):
all eleven are false.

**Signal-head association and temporal confirmation.** WALK never lasts: every night episode ends at the next run with
an `unknown` state. Two causes, both upstream of the decision rules (which behave as specified: WALK needs fresh go,
and one completed run without go ends it):
1. Detector confidence. At night the go confidence on the same head moves across 0.40 from run to run (e.g. 0.71,
   0.65, 0.59, 0.36, 0.25, 0.62 at 46–48 s), and the runs below 0.40 count as misses. By day ped_go reaches 0.40 in 1 of
   1,882 runs (5 more between 0.25 and 0.40); the day recording never yields WALK. Whether WALK phases were in view by
   day is not known without annotation.
2. Association breaks from camera pitch. Between consecutive 7.5 Hz runs with one signal detection each (107 pairs at
   night), the box centre moves more than one head size in 29 % of pairs, mostly vertically (20 %; median vertical
   shift 0.42 head sizes): the phone pitches with each step, about 1,440 px per radian. The yaw compensation covers
   pans (every fast pan kept its head) but not pitch, so a head often restarts (77 head ids at night, 41 by day) and
   has to collect two go runs over 0.3 s again. Outside crossing mode (1 Hz) heads restart almost every run, so DON'T
   WALK, which needs two stops on one head, mostly appears only in crossing mode.
Both fail towards unknown, not towards WALK. Possible follow-ups, not done here (they change interfaces or need
training): compensate the full camera rotation between runs (the pose's R_wc instead of the yaw alone), and a
detector refresh for lit WALK signals by day.

**Flashing.** At night intermittent detection of a steady hand produces the stop / none alternation that the flashing
rule looks for, so "flashing" is not reliable at night; it does not change the DON'T WALK state.

**Crossing mode.** Entered 38 times, by the crosswalk (Model 1 present in 11 % / 18 % of runs), by pushbuttons
(aps_button ≥ 0.40 in 100 / 54 runs, some likely on poles away from a crossing) or by a decided signal; it leaves 3 s
after the last fresh evidence. Stale observations never refreshed it: the replay feeds `state_at()` back into
`ContextState` on every frame (43,075 polls) and the evidence time never moved.

**Crosswalk orientation under pans.** The crossing direction is relative to the walking direction; the synthetic pan
tests hold it within 5° while the camera turns 20°. In the recordings the crossing direction is known in 83 % of present
Model 1 runs; agreement with the true crossing direction cannot be measured without annotation.

**Tests and fixtures.** Full suite on the desktop (Windows, Python venv): 184 passed. 26 signal scenarios, 6 crossing
cases, 3 context cases and the 300-frame schedule; `tests/models/test_interpretation_fixtures.py` checks that the set is
complete and that every fixture regenerates to the committed values (1e-6), on Linux and on Windows. The fixtures'
README names the commit they were generated on, the only line that changes between regenerations.

**Remaining limitations.** No annotation (no accuracy figures); two development walks only (held-out morning walks
untouched); desktop GPU timings; WALK continuity limited by detector confidence and pitch-induced association breaks;
flashing unreliable at night; pushbutton detections can enter crossing mode away from crossings. Pedestrian signal
speech stays disabled.

## Visual review 2026-12-01: night WALK episodes

Reviewed on the team's desktop from the 5b62fce replay of 20261130-185958 (the code under review; 44d34ab and later
only add documentation). For each episode, the frames from 2 s before to 2 s after (about 4 per second, 14–15 frames)
were drawn with the Model 2 boxes of the latest completed run, the followed head and the walking direction, plus crops
around the followed head. No frame, crop or screenshot is in the repository; the review sheets stay with the
recordings. Classes: **correct** (the followed box is the pedestrian signal for the crossing ahead and it shows WALK),
**incorrect**, **indeterminate** (cannot be told from the frames). Meeting the interpretation rules was not taken as
evidence of correctness.

| episode (s) | runs | scene | followed "ped_go" box | class |
|---|---|---|---|---|
| 46.3 | 1 | footpath across a lawn, no road or crosswalk in view | lit green window of a residence hall | incorrect |
| 50.3 | 1 | same footpath | same building, green window | incorrect |
| 50.8 | 1 | same footpath | same building, green window | incorrect |
| 65.4 | 1 | footpath towards an intersection; a real pedestrian signal is detected as stop (0.85) at 65.2 s to the left | green window high on the building | incorrect |
| 67.3–67.4 | 2 | same approach; real signal detected as stop (0.3–0.4, below the threshold) | green window | incorrect |
| 68.0 | 1 | same approach | green window | incorrect |
| 69.3–69.5 | 2 | same approach, fast pan | green window | incorrect |
| 326.7–327.1 | 4 | unlit road beside construction barriers, no signal in view | a box spanning the dark lower third of the frame (pavement in shadow) | incorrect |
| 349.0–349.2 | 2 | road beside barriers, parking garage ahead, no signal in view | a frame-wide box over the sky and the garage's top deck | incorrect |
| 349.4–349.6 | 2 | same | same | incorrect |
| 350.1 | 1 | same | same | incorrect |
| 105.2 (corrected) | — | at the kerb of a marked crosswalk; the crossing's pedestrian signal across the street shows the hand (detected stop 0.79–0.84 before and 0.57–0.82 after) | before the fix: a small blue light at the left edge (go 0.70–0.77); after the fix: no WALK (unknown, "competing heads disagree") | before: incorrect; after: correct |

Result: 0 of 11 remaining WALK episodes is correct; all 11 (18 WALK runs) are false WALKs from Model 2 false
positives that the interpretation rules accept: lit windows of one building (7 episodes), and implausibly large boxes on
dark pavement or sky (4 episodes, boxes a third of the frame or wider). The 105.2 s correction is confirmed: the
followed head was a blue light, not a pedestrian signal, and the crossing's real signal showed DON'T WALK. In the
65–69 s episodes the user was approaching an intersection whose pedestrian signal was detected as stop, so these are
the unsafe kind. Crossing mode itself was entered by these detections in three places (46.3, 50.3 and 349.0 s: reason
"signal"), on a footpath and a road with no crossing.

The selected heads do not correspond to any crossing direction: none of the followed boxes is a pedestrian signal.
The day recording produced no WALK, so no WALK at all in the two development walks is correct.

**Blocker.** The Python interpretation behaves as specified, but end-to-end WALK from the current Model 2 checkpoint is
not trustworthy at night: every WALK it produced on the development recordings was false. Signal speech must stay
disabled, and WALK should not be shown or announced from this checkpoint. Options for the team to decide (none done
here, as instructed: no threshold changes, retraining or scope changes): a plausibility gate on signal boxes (size,
aspect ratio, position) in the interpretation, requiring crosswalk or pushbutton evidence before a signal can enter
crossing mode or authorise WALK, and hard-negative training for lit windows and large dark regions.

## Fixture correction 2026-12-01: timestamps at full precision

Found by the Swift parity check on the Mac: reading `signals/dont_walk_to_walk.json` back from disk gave WALK at
2.933333 s where the file expects DON'T WALK. The generator rounded run times to 6 decimals; that run is exactly
WINDOW_S (1.2 s) after the last stop, and the rounded difference 2.933333 − 1.733333 = 1.2000000000000002 falls just
outside the window, while the exact difference (22/7.5 − 13/7.5 = 1.1999999999999997) falls inside. The regeneration
test compared regenerated and committed files with a 1e-6 tolerance, which hid the difference. Fix: every stored time
(`t` of runs, queries and context observations) keeps full float precision (JSON stores the shortest exact form);
other floats keep 4 decimals. The 1.2 s threshold is unchanged. Regression tests now replay every committed signal
and context fixture from disk (as a port reads them) and require stored times to match the generator exactly. All
fixtures were regenerated: only times and the per-run heading / yaw derived from them changed, no expected result.
