# Models 1 / 2 interpretation: Python reference for the iPhone port (2026-11-30)

**Status:** Proposed (Lola). Reference implementation for the parts the iPhone scaffold marks as Lola's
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
