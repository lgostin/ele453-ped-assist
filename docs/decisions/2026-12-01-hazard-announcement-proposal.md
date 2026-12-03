# Proposed hazard announcements for the demonstration: Model 3A and LiDAR v1 (2026-12-01)

**Status (2026-12-01, later):** approved by Daniel with these phrases and implemented on
`feat/ios-interpretation-port`: "Drop ahead" (`elevation_drop`), "Raised surface ahead" (`elevation_rise`), "Pole ahead"
(`pole`). Priorities 1 / 1 / 3, cooldowns 4 / 4 / 8 s, once per track, eligibility unchanged, gates off by default.
Python: `ped_assist/alerts/hazard_announcements.py`; shared fixture
`deployment/ios/PedAssistTests/Fixtures/hazard_announcements.json`. The text below is the proposal as written.

**Original status:** proposal for the team. **Not implemented**, and no new announcement is enabled. It is revised after the
Windows spatial audit: the detector checkpoints, thresholds and rates are unchanged. Adopting a phrase means:
1. adding it to `ped_assist/alerts/phrases.py` first;
2. then porting the phrase and its rule to `Phrases.swift` and `AlertManager.swift`;
3. regenerating the whitelist fixture.

Each phrase is spoken only behind its own speech gate (`2026-12-01-ios-speech-gates.md`), which stays off until its
controlled demonstration configuration is approved.

## Class selection (Windows spatial audit, 2026-12-01)

| source | may be spoken | visual only |
|---|---|---|
| Model 3A E7 | **person**, **vehicle** (existing phrases); **pole** (candidate, phrase below) | two_wheeler, dog, bollard, cone_barrel, barrier, stairs, trash_bin, fire_hydrant, tree |
| Model 3B E3 | none | surface_damage (diagnostic view only) |
| LiDAR v1 | **elevation_drop**, **elevation_rise** (candidates, phrases below) | — |

The app enforces this selection independently of any phrase (`SpeechGates.spokenClasses`):
- A gate speaks only its selected classes. Switching on the 3A common-obstacle gate can at most ever speak pole; any
  other obstacle class stays visual.
- The 3B gate speaks nothing.
- The 3A people-and-vehicles gate no longer speaks a two-wheeler. Before this selection, "Vehicle detected" also
  covered two-wheelers.

The developer panel lists a hazard that is not spoken with its reason: "gate off", "class not selected for speech"
or "no agreed phrase".

## Proposed phrases

Short, descriptive, non-directive. They say what was observed and never what to do. They never say or imply
"clear", "safe" or "no cars", and they contain none of the banned words.

| capability (gate) | class | phrase |
|---|---|---|
| LiDAR v1 level changes | `elevation_drop` | **"Step down ahead"** |
| LiDAR v1 level changes | `elevation_rise` | **"Step up ahead"** |
| Model 3A common obstacles | `pole` | **"Pole ahead"** (alternative: "Obstacle ahead", if the team prefers not to name the class) |

Person and vehicle keep their existing phrases ("Person ahead", "Crowded area ahead", "Previously detected person
moved …", "Vehicle detected …"), behind the people-and-vehicles gate.

## Required eligibility and freshness (unchanged)

The existing rule, computed by the Model 3 component (ADR 0008 Revision 3):
- observed on this frame;
- confirmed by 3 matches;
- path `in`, inside the walking corridor;
- matched detection ≥ 0.35;
- not a duplicate.

Announce on `newly_eligible`, as "Person ahead" already does. The following never announce:
- a persisted, predicted, stale or expired hazard;
- an `uncertain` path;
- an `above_horizon`, `off_ground` or `elevated` contact.

A LiDAR observation exists only with depth and a ground reference; a frame without them is skipped. Nothing is ever
said about an absence.

## Priority

Lower number is spoken first. Existing values: vehicle 0; signals and pushbutton 1; crossing ahead and crowd 2;
person 3; person moved 4.

| phrase | proposed priority | reason |
|---|---|---|
| "Step down ahead" / "Step up ahead" | **1** | A fall risk, and the warning comes late: the stair top is eligible about 1.7–1.8 s and 0.9 m ahead. Vehicles stay first. |
| "Pole ahead" | **3** | The same tier as "Person ahead". |

## Repeat and cooldown

- **Once per track.** A new track of the same object, for example after more than 1 s out of view, may announce
  again, subject to the cooldown.
- **Cooldowns, by phrase:**
  - "Step down ahead": 4 s;
  - "Step up ahead": 4 s;
  - "Pole ahead": 8 s.

  Outdoors, 3A eligibility events of all classes were 25–35 per minute on the 30 November walks. The audit's
  per-class rate for pole should confirm the 8 s value.
- **Nothing on disappearance:** no "cleared" or similar.
- **Unchanged:** the speaker's existing rules (alerts older than 1.5 s are dropped, one message at a time).

## Direction and distance: not announced

- **Side.** Every announced hazard is in the path, hence "ahead". Left and right are not proposed: an RGB obstacle's
  lateral position comes from its box footprint in camera heights and has no ground truth, and a side word reads as
  an instruction.
- **Distance.**
  - RGB: in camera heights, unmeasured. ADR 0008 §7 forbids metres from RGB.
  - LiDAR: metric, but not yet checked against tape-measured references.

  Neither is announced.
- **Drop versus rise (LiDAR).** Proposed: the sign was right on every judged stair event (the descending stairs by day
  and night, all three ascending flights at night). Known limitations of v1:
  - false drops on continuous downhills of about 20 % and steeper;
  - a short warning distance at stair tops (0.6–1 m);
  - weak kerb confirmation at low rates.

  A demonstration route should avoid steep downhills, or say so.

## What the demonstration must not imply

The audit confirms that close-range RGB detection can miss pedestrians, vehicles and stairs. So:
- The app does not avoid collisions and does not make navigation safe. No phrase, caption or presentation statement
  may suggest that it does.
- Silence means only that nothing selected was announced. It does not mean the path is free: absence is never spoken,
  and a missed detection is silent.
- Speech is a developer alert stream for a supervised demonstration. It is not guidance.
- Pedestrian WALK / DON'T WALK speech and any actionable crossing guidance stay hard-disabled.

## Before approval

The audit (development sessions only) should give:
1. pole eligibility events per minute;
2. how many of those are real poles in the corridor, judged by eye;
3. LiDAR drop and rise events per minute on ordinary pavement;
4. whether the 4 s / 8 s cooldowns keep speech intelligible.

A controlled demonstration configuration would then be:
- speech on;
- one gate on;
- a staged scene with a known pole or step;
- checked on the phone with the panel's alert log.
