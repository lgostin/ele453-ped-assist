# Proposed announcements for Model 3A common obstacles and LiDAR v1 level changes (2026-12-01)

**Status:** proposal for the team. **Not implemented.** The permitted announcements are chosen after the Windows
spatial audit. Adopting any of them means:
1. adding the phrases to `ped_assist/alerts/phrases.py` first;
2. then porting the phrases and the rule to `Phrases.swift` and `AlertManager.swift`;
3. regenerating the whitelist fixture.

Each phrase is then spoken only behind its own speech gate (`2026-12-01-ios-speech-gates.md`), which stays off until
its controlled demonstration configuration is approved.

## Proposed phrases

Short, descriptive, non-directive. They state what was observed and never what to do. They never say or imply
"clear", "safe" or "no cars", and they contain none of the banned words.

| capability (gate) | hazard | phrase |
|---|---|---|
| LiDAR v1 level changes | `elevation_drop` | **"Step down ahead"** |
| LiDAR v1 level changes | `elevation_rise` | **"Step up ahead"** |
| Model 3A common obstacles | pole, bollard, cone / barrel, barrier, trash bin, fire hydrant, tree | **"Obstacle ahead"** (one phrase for all; no class name) |

**Not proposed for speech:**
- **3A `stairs`:** RGB-only stairs were reported on 1 of 450 frames of the day staircase, and LiDAR covers level
  changes. It stays in the developer view and remains a duplicate of a LiDAR track when both see the edge.
- **3A `dog`:** a mobile class, with no evidence on the walks.
- **3B surface damage:** outside this proposal.

## Required eligibility

The existing rule, unchanged (ADR 0008 Revision 3, computed by the Model 3 component):
- observed on this frame;
- confirmed by 3 matches;
- path `in` (inside the walking corridor);
- matched detection ≥ 0.35;
- not a duplicate.

Announce on `newly_eligible`, as "Person ahead" already does. The following never announce, as today:
- a persisted, predicted, stale or expired hazard;
- an `uncertain` path state;
- an `above_horizon`, `off_ground` or `elevated` contact.

A LiDAR observation exists only when the frame has depth and a ground reference. A frame without one is skipped, and
nothing is ever said about an absence.

## Priority

Lower number is spoken first. Existing values: vehicle 0; signals and pushbutton 1; crossing ahead and crowd 2;
person 3; person moved 4.

| phrase | proposed priority | reason |
|---|---|---|
| "Step down ahead" / "Step up ahead" | **1** | A fall risk, and the warning comes late: the stair top is eligible about 1.7–1.8 s and 0.9 m ahead, so a step change must not wait behind a person or an obstacle. Vehicles stay first. |
| "Obstacle ahead" | **3** | The same tier as "Person ahead". |

## Repeat and cooldown

- **Once per track.** The same edge or obstacle is never repeated while its track lives. A new track of the same
  object, for example after it was out of view for more than 1 s, may announce again, subject to the cooldown.
- **Cooldowns, by phrase:**
  - "Step down ahead": 4 s;
  - "Step up ahead": 4 s;
  - "Obstacle ahead": 8 s.

  The obstacle cooldown is longer because RGB eligibility events are frequent: 24.8–34.6 per minute outdoors on
  the 30 November walks, all classes together. Without it, the phrase would be near-continuous. The audit should
  measure the per-class rate before any value is fixed.
- **Nothing on disappearance:** no "obstacle cleared" or similar.
- **Unchanged:** the speaker's existing rules still apply. It drops alerts older than 1.5 s, and says one message at
  a time.

## Direction and distance: not announced (not reliable enough yet)

- **Side.** Eligibility already requires the path to be `in`, so every announced hazard is "ahead" by construction.
  Left / right are not proposed. The walking direction is consistent (1.6–1.9° median, 6–7° p95, VIO against
  ARKit), but that is consistency, not accuracy. An RGB obstacle's lateral position comes from its box footprint, in
  camera heights, and has no ground truth. Within the corridor, a side word also reads as an instruction to move.
- **Distance from RGB.** Not announced. Distances are in camera heights, unmeasured. ADR 0008 §7 forbids metres from
  RGB alone; bands (near / mid / far) would need the measured recordings first.
- **Distance and height from LiDAR.** They are metric, but not yet checked against tape-measured references (the
  "Not claimed" list in `MODEL3_DAY_NIGHT_COMPARISON.md`). Not announced until controlled, measured recordings
  validate them.
- **Drop versus rise, from LiDAR.** Proposed, because the sign was right on every judged stair event: the descending
  stairs by day and night, and all three ascending flights at night. Known limitation: v1 reports false drops on
  continuous downhills of about 20 % and steeper (10 on a 17–21 % night sidewalk). A demonstration route should avoid
  steep downhills, or the limitation should be stated.

## What the audit should confirm before approval

1. How often each 3A obstacle class becomes newly eligible per minute, on the development sessions only.
2. How many of those are real obstacles in the corridor, judged by eye.
3. The LiDAR drop and rise events per minute on ordinary pavement.
4. Whether a 4 s / 8 s cooldown keeps speech intelligible.

A controlled demonstration configuration would then be:
- speech on;
- one gate on;
- a staged scene with a known obstacle or step;
- checked on the phone with the panel's alert log.
