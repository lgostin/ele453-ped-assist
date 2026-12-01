# iPhone: unified alert manager and Model 1 / 2 scheduling (2026-11-30)

**Status:** implemented in `deployment/ios` against the agreed architecture; **speech off by default**. The items marked
*proposal* need team agreement. Nothing in `ped_assist/`, the phrases or the priorities changed.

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

## Proposals for the team

1. **Crossing mode hysteresis** (ARCHITECTURE §5, open): enter on Model 1 crosswalk fraction ≥ 0.005 (the presence
   threshold of Lola's evaluation) or a confirmed Model 2 signal, pushbutton or crosswalk; leave 3 s after the last
   such evidence.
2. **No phrase yet for Model 3's other hazards.** Eligible obstacles (pole, bollard, barrier, bin, hydrant, tree,
   cone), `stairs`, LiDAR `elevation_drop` / `elevation_rise` and surface damage are not spoken; the panel counts them.
   Candidate phrases to add to `phrases.py` if agreed (all positive observations): "Obstacle ahead", "Stairs ahead",
   "Step down ahead", "Step up ahead", "Uneven surface ahead". Known false drops on steep downhill sidewalks (night
   walk) argue for keeping LiDAR drops unspoken until that is addressed.
3. **Model 2 vote unit:** runs rather than frames. At 7.5 Hz in a crossing a 15-run window is 2 s, close to the
   baseline's 15 frames at 7–10 fps; at 1 Hz outside a crossing it would be 15 s, so WALK is effectively only
   committed in crossing mode.

## Not done

Models 1 / 2 are not bundled (Lola's checkpoints `76159fc4…`, `d6bf7675…` are on neither the Mac nor the
workstation), so the Model 1 / 2 paths are tested only with synthetic inputs (`PedAssistTests/AlertTests`); their
on-device cost and the Model 2 thresholds are not measured.
