# iPhone: unified alert manager and Model 1 / 2 scheduling (2026-11-30)

**Status:** implemented in `deployment/ios` against the agreed architecture; **speech off by default**. The centralised
alert infrastructure and the provisional adaptive scheduling were accepted by the team (2026-11-30). The items under
*For team review* need agreement. Nothing in `ped_assist/`, the phrases or the priorities changed.

**Ownership.** Lola owns the spatial and temporal interpretation of Models 1 and 2. The Model 2 IoU confirmation, the
signal vote over Model 2 runs and the crosswalk-presence test below are an **integration scaffold**: they make the
pipeline run end to end and are replaced by a port of her reference implementation (with its fixtures, as for
Model 3) when it arrives. They are not extended on the iPhone side.

## What is implemented

- **Phrases** (`Alerts/Phrases.swift`): an exact port of `ped_assist/alerts/phrases.py`. A test compares the Swift
  whitelist with Python's `ALLOWED_MESSAGES` (14 messages, `PedAssistTests/Fixtures/alerts_allowed_messages.json`,
  regenerated from Python when the phrases change) and checks the banned words. The speaker refuses (drops and counts)
  anything else. No phrase says or implies "clear", "safe" or "no cars"; an absence is never spoken.
- **Alert manager** (`Alerts/AlertManager.swift`): `manager.py`'s priorities, cooldowns, APS preference (2 s grace),
  signal vote (15 runs, 70 %, full window before committing, uncertainty phrase otherwise) and crowd rule, with
  Model 3's hazards gated as ADR 0008 §7 agreed: a person is announced once per track when announcement-eligible
  (observed now, 3 hits, path `in`, confidence ≥ 0.35, not a duplicate); never from persisted, predicted,
  uncertain, duplicate or expired hazards; "person moved" only from an observed position out of the path. Vehicles
  keep the direction rule (once per track and direction, fresh observations, box height ≥ 6 % of the image).
- **Model 2 confirmation:** its detections pass the shared IoU tracker (3 hits) before they can alert; the vote counts
  Model 2 runs, not camera frames (a skipped run is no evidence). `ped_go` / `ped_stop` (Model 2 v1, ADR 0007) map to
  WALK / DON'T WALK, as do the baseline names.
- **Speaker** (`Alerts/Speaker.swift`): `feedback/speech.py`'s queue (priority first, alerts older than 1.5 s dropped,
  duplicates of the spoken key dropped, one message at a time), `AVSpeechSynthesizer` only when the panel's speech
  switch is on. The panel and `demo_status.json` show what was (or would have been) said.
- **Scheduler** (`Alerts/CrossingScheduler.swift`): the provisional rates (Model 1 3 Hz / 5 Hz in a crossing,
  Model 2 1 Hz / 8 Hz in a crossing) as camera-frame intervals 10 / 6 and 30 / 4 (8 Hz is not a whole number of
  30 fps frames: every 4th frame = 7.5 Hz). Model 3 (3A 15 Hz, 3B 5 Hz) and LiDAR (30 Hz) are unchanged. Models 1 / 2
  are in the demo preset at their normal rates and are skipped until bundled.

## For team review

1. **Crossing mode hysteresis** (ARCHITECTURE §5, open): enter on Model 1 crosswalk fraction ≥ 0.005 (the presence
   threshold of Lola's evaluation) or a confirmed Model 2 signal, pushbutton or crosswalk; leave 3 s after the last
   such evidence.
2. **Candidate hazard phrases** (Model 3 hazards have none today, so eligible obstacles, stairs, level changes and
   surface damage are not spoken; the panel counts them). Prepared for review, **not** added to the whitelist. Each
   passes `phrases.py`'s banned-word check (checked against `BANNED_WORDS`), states a positive observation, and uses
   "Possible" where the evidence is a development model or geometry:

   | candidate phrase | would cover | gate (as for "Person ahead") | proposed status |
   |---|---|---|---|
   | "Obstacle ahead" | 3A pole, bollard, cone_barrel, barrier, trash_bin, fire_hydrant, tree | eligible, once per track | enable on agreement |
   | "Possible uneven pavement ahead" | 3B surface_damage | eligible, once per track | enable on agreement |
   | "Possible stairs ahead" | 3A stairs | eligible, once per track | enable on agreement |
   | "Possible raised surface ahead" | LiDAR elevation_rise | eligible, once per track | enable on agreement |
   | "Possible drop ahead" | LiDAR elevation_drop | eligible, once per track | **speech disabled** (steep-downhill false drops, night walk, Windows `a72a79c`) until the geometry's v2 is evaluated |

   A 3A `stairs` and a LiDAR edge over the same step share the class group `level_change`, so only one of the two
   tracks is eligible (the other is a duplicate) and one phrase is said. Priorities and cooldowns are to be agreed with
   the phrases (a suggestion: level changes and stairs at priority 2 with crossing context, obstacles at 3 with
   people, 4 s cooldown per class group and side as ADR 0008 §7).
3. **Signal confirmation latency (for joint review with Lola, unchanged).** `manager.py` commits WALK / DON'T WALK
   only after a full window of 15 observations with ≥ 70 % agreement (≥ 11 agreeing). On the phone an observation is
   a Model 2 run, so the delay depends on the rate:
   - Model 1 already put the scheduler in crossing mode (7.5 Hz): about 11 agreeing runs, **≈ 1.5 s**.
   - Model 1 missed the crossing (1 Hz fallback): the signal must first be confirmed by the IoU tracker (3 runs,
     ≈ 3 s, and only if its box overlaps from one run to the next 1 s apart) to enter crossing mode, then ≈ 1.5 s:
     **≈ 4.5 s or more**, with the earlier `none` votes still in the window.
   - Without crossing mode (if confirmation fails at 1 Hz): 15 runs ≈ **15 s**, spanning scene changes.
   A signal that changes during these delays is announced late. Options for the review (not implemented): a
   time-based window, a window per rate, or a lighter confirmation at 1 Hz to enter crossing mode. Unchanged until
   reviewed with Lola, whose reference implementation decides it.

## LiDAR geometry

The Windows agent is investigating a targeted v2 correction for the downhill false drops. The phone keeps the frozen
`lidar_levelchange_dev_v1`; v2 is ported only after it has been independently evaluated.

## Not done

Models 1 / 2 are not bundled (Lola's checkpoints `76159fc4…`, `d6bf7675…` are on neither the Mac nor the
workstation), so the Model 1 / 2 paths are tested only with synthetic inputs (`PedAssistTests/AlertTests`); their
on-device cost and the Model 2 thresholds are not measured.
