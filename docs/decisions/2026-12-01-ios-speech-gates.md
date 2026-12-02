# iPhone app: runtime speech gates (2026-12-01)

**Status:** implemented on `feat/ios-speech-gates` (from `feat/ios-deployment` at `2c0b34b`), authorized by Daniel on
2026-12-01. Not installed on any phone. No phrase, priority, cooldown, eligibility rule, model, threshold or rate
was changed.

## Gates

Seven independent gates (`deployment/ios/PedAssist/Alerts/SpeechGates.swift`). **All are off at every launch.**
Nothing persists between launches. A gate is switched on from the developer panel ("Speech gates"), or for
measurements with the launch argument `-speech-gates model1-crosswalk,model3a-people-vehicles`.

| gate (launch name) | what it lets the app say, when speech is on | phrase today |
|---|---|---|
| Model 1 crosswalk (`model1-crosswalk`) | "Crossing ahead" from Model 1's crosswalk presence | yes |
| Model 2 crossing (`model2-crossing`) | "Crossing ahead" from confirmed Model 2 signal or button tracks | yes |
| Model 2 pushbutton (`model2-pushbutton`) | "Pedestrian button detected …" | yes |
| Model 3A people and vehicles (`model3a-people-vehicles`) | "Person ahead", "Crowded area ahead", "Previously detected person moved …", "Vehicle detected …" | yes |
| Model 3A common obstacles (`model3a-obstacles`) | 3A's other classes: pole, bollard, cone / barrel, barrier, stairs, trash bin, fire hydrant, tree, dog | **none: silent** |
| Model 3B surface damage (`model3b-surface-damage`) | `surface_damage` | **none: silent** |
| LiDAR v1 level changes (`lidar-level-change`) | `elevation_drop`, `elevation_rise` | **none: silent** |

**Pedestrian signals are hard-disabled.** WALK, DON'T WALK and "signal uncertain" have no gate that can be switched
on, by the panel or by a launch argument. They are logged for the developer view and never spoken. This holds whatever
the speech switch and the other gates say. The app has no actionable crossing guidance at all: no phrase says to
cross, and none says or implies "clear", "safe" or "no cars".

**Spoken classes** (added after the Windows spatial audit, 2026-12-01). Each hazard capability may speak only its
selected classes (`SpeechGates.spokenClasses`), whatever its gate says:
- 3A people and vehicles: person and vehicle. A two-wheeler is no longer spoken.
- 3A common obstacles: pole only, still silent for lack of a phrase.
- 3B: none (diagnostic view only).
- LiDAR v1: `elevation_drop` and `elevation_rise`, still silent for lack of a phrase.

Every other class stays visual only. The developer view gives the reason a hazard is not spoken: "gate off",
"class not selected for speech" or "no agreed phrase".

**Independence.** A trigger of a disabled capability is ignored before it changes any announcement state or cooldown.
For example, a Model 2 crossing seen while its gate is off does not start the 20 s "Crossing ahead" cooldown that a
Model 1 crosswalk would then hit. The speaker checks the gate again before speaking. Tests:
`PedAssistTests/SpeechGateTests.swift` covers:
- everything is off by default;
- each gate enables only itself;
- a disabled gate never takes another gate's cooldown;
- signal speech is hard-disabled;
- the speaker honours the gates;
- launch-argument parsing and the hazard-to-gate mapping.

The existing alert tests run with every gate on, so they still check the unchanged rules.

**Panel.** Under the speech switch, "Speech gates (n of 7 on)" lists each gate with its toggle and its effective state:
- off;
- ON (spoken when speech is on);
- on, but no agreed phrase: silent;
- HARD-DISABLED.

`Diagnostics/demo_status.json` adds `speech_gates` (the gates that are on) and `speech_gated` (alerts withheld by a gate).

**Behaviour change.** Before this branch, switching speech on spoke "Crossing ahead", the pushbutton phrase, and the
3A person, crowd and vehicle phrases. Now nothing is spoken until the matching gate is also on.

## Hazard speech: what exists and what blocks it

- **The pathway is implemented.** `Model3Live` feeds 3A, 3B and LiDAR v1 into the Swift Model 3 component
  (`Model3Perception`). That component computes announcement eligibility as ADR 0008 Revision 3 defines it:
  - observed on this frame;
  - confirmed by 3 matches;
  - path `in`;
  - matched detection ≥ 0.35;
  - not a duplicate.

  `UnifiedRuntime.step` passes the hazards to `AlertManager`, which passes alerts to `Speaker`.
- **What stops obstacle, stairs, surface-damage and level-change speech is the missing phrase.** It is neither
  eligibility nor a speech restriction.
  - These hazards do become eligible. `AlertManager` lists each newly eligible one once, in `unspoken`, shown as
    "hazards without an agreed phrase" in the panel. It now also records the reason: "gate off" or "no agreed phrase".
  - The phrase whitelist (`Phrases.swift`, equal to `ped_assist/alerts/phrases.py` and checked by a test) has no
    sentence for them.
  - Since this branch, the gates (default off) are a second, explicit restriction.
- **What an audible obstacle or level-change alert in a controlled environment still needs.** These are team
  decisions, none made here:
  1. A phrase for each capability, agreed and added to `ped_assist/alerts/phrases.py` first. That covers its wording,
     whether it names a side or a distance band (distances only as bands from RGB; metres only with depth, ADR 0008
     §8), and the banned-word rules.
  2. The announcement rule in the alert manager:
     - which classes;
     - once per track, as for people, or by class and side;
     - priority and cooldown.

     Then the Swift port of the phrase and the rule, and the regenerated whitelist fixture.
  3. Approval of the controlled demonstration configuration, after the spatial audit: which gate, which setting and
     which test scene. Then switch on that gate and speech, and check on the phone with a staged obstacle or step.

## Integration path to the final configuration

What can change, and the shortest validated route for each. The interpretation port stays on hold.

| change | what to do | time |
|---|---|---|
| **New Model 2 checkpoint** (F1 fine-tune, none selected yet) | new weights path and SHA-256 in `ModelCatalog.json` (both Model 2 entries); `export_coreml.py`; strict `verify_coreml.py` and the application-level acceptance on the same 200 frames as `results/ios/models12_parity_v1`; a class-list change also needs the catalog's `classes` | 30–45 min |
| **PR #6 merged** (`6b17ac9`, Model 3 and LiDAR v1-v4 frozen; v1 deployed) | no Swift change: the app already passes PR #6's frozen fixtures and the real-walk LiDAR replay; rerun the data tests against `main`'s fixtures | 10 min |
| **Model 3 final evaluation** (Windows) | none unless it changes a frozen detector, threshold or rate; any such change goes through the catalog and `results/ios/input_shape_v1`-style checks | — |
| **PR #7 / PR #8 interpretation** (after approval of the port) | the plan in `2026-12-01-pr7-swift-integration-plan.md`. A draft (uncompiled) is kept outside git. Signal speech stays hard-disabled after the port | about 1 day |
| **Approved speech configuration** | gates on through `-speech-gates …` for a measured run, or the panel; a fixed demo default would be a code change and a new build | minutes |

Build and install, after any of these:
1. Run the full simulator suite with the data folders (`deployment/ios/README.md`, "Tests").
2. Make a Release build into a **new** `artifacts/builds/<name>/`; never overwrite a signed build.
3. Run `install_build.sh`: it does a strict signature check on a copy without iCloud attributes, then installs.
   Installing needs approval for each phone.
4. On the phone: the 60 s demo check plus the crossing phase of `pipeline_bench.sh`.

The free Personal Team profile on both phones expires 8 December 2026 at 16:43 UTC. A new build renews it for 7 days.
