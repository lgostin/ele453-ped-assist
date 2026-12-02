# Outdoor walking demonstration (runbook)

**What it shows:** the frozen Model 3 detectors running on the iPhone (3A E7 736 × 960 at 15 Hz, 3B E3 480 × 640 at
5 Hz, Neural Engine + CPU), Models 1 and 2 (crosswalk segmentation at 3 / 5 Hz, signals at 1 / 7.5 Hz in normal /
crossing mode; Model 2 provisional, its interpretation a scaffold, signal alerts never spoken), the LiDAR level-change geometry (frozen development baseline, 30 Hz on the CPU; 15 Hz is
the fallback in the panel's LiDAR selector) and the Swift
Model 3 component: tracking, walking direction, the walking corridor and announcement eligibility. **It is a developer demonstration, not guidance.** Nothing is spoken, a missing box is never
evidence of a free path, and a WALK signal or an empty corridor is never a reason to cross. A second person watches
traffic; cross only as you normally would.

**Rollback build, and the build on Lola's phone: `artifacts/builds/ios-2026-12-01-panel/`** (`ea8c291`; git-ignored). It was the demonstration build until the presentation candidate below.
Release, all 13 compiled models, signed for Daniel's iPhone 16 Pro (UDID ending `FA801C`) and Lola's iPhone 14 Pro
(`68201E`); the Personal Team profile **expires 8 December 2026, 16:43 UTC**, after which it must be rebuilt
(`deployment/ios/README.md`, Builds for another iPhone). Installed on both phones on 1 December; Daniel's iPhone has run the candidate since the evening of 1 December. Install or reinstall
with `sh deployment/ios/install_build.sh artifacts/builds/ios-2026-12-01-panel <device id>` (without the device id
it only verifies). The script checks the signature strictly on a clean copy: the builds folder is synced by iCloud
Drive, whose File Provider adds Finder metadata that a strict `codesign` check rejects in place (the signatures are
intact; every build passes on a clean copy). Installing keeps the app's recordings; copy any new recordings off the
phone first (`deployment/ios/README.md`, Recording). Lola's IPAs: `artifacts/handoffs/app_for_lola_20261201/`.

**Build identities (1 December 2026, end of day). Both pass the strict signature check (`install_build.sh`, verify only).**

| role | build folder | commit | IPA SHA-256 | on |
|---|---|---|---|---|
| presentation candidate | `artifacts/builds/ios-2026-12-01-interp/` | `c261866` | `140160732c3a6f65e5ac20530cc62eb4f9202405e6f7d9753e1ce0c993998791` (`PedAssist-ios-2026-12-01-interp.ipa`, beside the app) | Daniel's iPhone 16 Pro |
| rollback | `artifacts/builds/ios-2026-12-01-panel/` | `ea8c291` | `400e7bbb151b904fca09c63f3cef24cb0421c0158768d550599c80ce7cf3a109` (`artifacts/handoffs/app_for_lola_20261201/PedAssist-ios-2026-12-01-panel.ipa`) | Lola's iPhone 14 Pro |

**Current presentation candidate: `artifacts/builds/ios-2026-12-01-interp/`** (`c261866`). It adds the PR #7
interpretation, the seven speech gates with class restrictions, and the pole and LiDAR phrases; its models and catalog
are byte-identical to `ios-2026-12-01-panel`. It also has an IPA (`PedAssist-ios-2026-12-01-interp.ipa` with its SHA-256)
and the same profile and expiry. Installed on Daniel's iPhone 16 Pro on 1 December (evening). Initial acceptance
passed (`results/ios/device_acceptance_interp_v1/`). That run was an empty-scene benchmark, so it does not show the
build to be faster or lighter than the panel build. The real-scene run and the staged speech-gate tests are still to
do (`ACCEPTANCE.md` §5).
**Rollback build: `ios-2026-12-01-panel`** (still on Lola's iPhone 14 Pro, which is not to be changed yet):
`sh deployment/ios/install_build.sh artifacts/builds/ios-2026-12-01-panel <device id>`.

Earlier builds, kept unchanged (all in `artifacts/builds/`): `ios-demo-2026-11-30` (tag `ios-demo-2026-11-30`, the
stable Model 3 demo; profile until 7 December 2026), `-alerts`, `-lidar`, `-lidar30`, `-posefilter`, `-uifix`,
`ios-demo-2026-12-01-models12` (`8cce2ce`, first integrated build, Daniel's phone only), `ios-lola-2026-12-01-models12`
(`75f123d`, 4 models, both phones) and `ios-lola-2026-12-01-full` (`a3d7fa6`, 13 models, both phones, old panel).

**The panel (from `ea8c291`).** Models start **off** after every launch; nothing is remembered between launches.
**Demo: Models 1, 2, 3A, 3B + LiDAR** switches on the four **Current models** at the agreed rates and LiDAR at 30 Hz
(the same as launching with `-demo`). The model list shows only models in the build, in three groups: **Current
models** (the demo preset, `AppModel.demo`), **Legacy and alternative models** (7 earlier or square-input variants,
collapsed; switch one on by hand only for comparisons, it runs at its role's demo rate) and **Test fixtures** (2
tooling models, collapsed, not project models); catalog models left out of a build are counted in one line.
**Benchmark** is at the bottom: it switches every model off and runs a ~17 min measurement.

**Screen awake.** The app disables Auto-Lock only during an active demo (from the Demo press or `-demo` until the app
is closed or Benchmark is started), a recording (until Stop, unless a demo is still running) and the benchmark. iOS
ignores it when the app is closed or in the background. Switching the models off by hand does not end the demo, so
close the app (swipe it away) when finished, to save battery.

## Before

- Phone charged, unplugged (charging heats it). Close other apps. Settings > Display: brightness high for outdoors.
- Start the demo: open PedAssist and tap **Demo: Models 1, 2, 3A, 3B + LiDAR** in the panel (or launch with `-demo`
  from the Mac). Models are off after every launch until then. Wait until the four "Current models" rows show timings
  and a rate (about 2 s to load). The demo keeps the screen awake. Do not tap **Benchmark** (bottom of the panel): it
  stops the demo for a ~17 min measurement.
- To keep evidence, also press **Record** (sessions export as in `docs/datasets/IPHONE_RECORDING_FORMAT.md`); start
  with three sharp left-right turns for the clock check. Recording and the demo run together (benchmark: 15 / 5 Hz
  held, nothing dropped). While recording, a red `REC m:ss` stays at the top; Record / Stop and the
  diagnostics toggle stay at the bottom (the panel scrolls, and the chevron hides it). Builds before the fix of
  30 November evening could push Stop off screen with both models on: there, sending the app to the background
  (swipe home) also ends the recording cleanly.

## During

Hold the phone upright in portrait at chest height, camera forward, screen towards you.

| on screen | meaning |
|---|---|
| light band from the bottom | walking corridor (0.45 camera heights each side, 10 ahead) |
| red / orange / grey box | hazard in / uncertain / out of the corridor |
| dashed box with `persisted` / `predicted` and an age | not seen on the latest frame; kept at most 1 s, never announced |
| `!` and a thick border | announcement-eligible: observed now, confirmed, in path, conf ≥ 0.35, not a duplicate |
| `3.1h` | distance in camera heights (about 4 m at chest height); not metres |
| panel: `Walking walking · psi −5° ± 2°` | walking direction relative to the camera (negative = left) and its uncertainty |
| panel: `Pose ok · 0 jumps rejected · correction 0.00 m` | ARKit position jumps rejected so far; orange `DEGRADED (position not used)` for 1 s after one |

What to expect, and what to say:
1. **Standing still:** walking state `unknown` (σ 45°); the corridor points along the camera and most hazards are
   `uncertain`. Walk at a normal pace for about a second: state `walking`, σ a few degrees, the corridor follows the
   direction of travel, not the phone.
2. **Scanning the phone left and right while walking straight:** the corridor stays on the walking direction (the
   Phase 6B design point): psi changes while the corridor keeps pointing down the path.
3. **Turning a corner:** psi follows within about a second.
4. **Obstacles ahead** (poles, bins, people, parked cars): tracks keep their identity through brief misses
   (`persisted`); eligibility appears about 1 s after an object first shows (15 / 5 Hz rates, Phase 6C.1 replay:
   median first eligibility 1.27 s).
5. **Stopping:** state `stationary`, the last direction held, σ growing slowly.
6. **Kerbs and steps** (LiDAR, panel line `LiDAR level changes`): approaching a kerb or a step down / up within about
   1–2 m, a flat box `elevation_drop -0.12m` / `elevation_rise +0.12m` (measured height change) appears on the ground
   at the edge, and the panel lists it as `drop 1.4 m -0.12 m`. `ground ref` is the share of runs that found the ground just ahead; without it the LiDAR
   source is skipped (no evidence), never "nothing there". A 3A `stairs` box over the same edge is one hazard: the
   other track is listed as a duplicate.

**Alerts.** The panel's *Speech* switch is off by default; the panel lists what would be said (the last four
alerts). Only the agreed phrases of `ped_assist/alerts/phrases.py` exist: "Person ahead" (once per track, only when
eligible), "Vehicle detected to your left / ahead / to your right", "Crowded area ahead", and, once Models 1 / 2 are
bundled, crossing, signal and pushbutton phrases. Obstacles, stairs and LiDAR level changes have no agreed phrase and
are never spoken (the panel counts them). Nothing is ever said about an absence. If speech is switched on for the
demonstration, keep the volume moderate and explain that it is a developer alert stream, not guidance.
Builds from `feat/ios-speech-gates` on (none installed yet) also need each capability's own speech gate, all off at
launch: with speech on and no gate on, nothing is spoken (`docs/decisions/2026-12-01-ios-speech-gates.md`).
Builds from `feat/ios-interpretation-port` (none installed yet) interpret Models 1 / 2 with the port of Lola's
reference (the panel shows "Signal (never spoken)" and what holds crossing mode) and add "Drop ahead", "Raised surface
ahead" and "Pole ahead" behind their gates. The demonstration implies no collision avoidance or navigation safety:
close-range detection can miss pedestrians, vehicles and stairs, and silence never means a free path.

## Known limits (say them if asked)

- **ARKit position jumps:** on the first walk, 133 single-frame jumps (127 within 30 s; 6 near crossings) with tracking
  `normal`. The app rejects them (Swift port of Phase 6C.1 `pose_filter.py`): the panel's `Pose` line turns orange
  (`DEGRADED`, jumps rejected, accumulated correction) and for 1 s the walking direction comes from the phone's heading
  with σ at least 25° (`heading only (pose degraded)`), so most hazards become `uncertain` rather than `in`. At the
  switch into or out of that fallback the corridor can still move by up to ~54° (12 times on the first walk). Recorded
  poses are the raw ARKit values. Hazards and boxes are not affected.
- **Level changes (LiDAR):** a development baseline, every threshold set on one walk, no ground truth. On that walk
  (Windows replay) it made the stair top eligible about 1.8 s / 1 m before the edge, so warning distance is short;
  at 15 Hz one kerb rise was missed; oblique or noisy kerbs can split into two boxes; nothing is claimed below
  about 6 cm. **Steep downhill sidewalks give false drops:** on the held-out night walk (Windows `a72a79c`) 10 of 15
  outdoor LiDAR events were `elevation_drop` on a continuous 17–21 % downhill, the limitation the synthetic
  `slope_down_20pct` case predicted. The frozen geometry is kept as it is; avoid steep downhill sidewalks in the
  demonstration, or say what the box is if one appears. On the same walk it made the descending stair eligible
  1.70 s before the descent, found all three ascending flights and had a ground reference on 99 % of outdoor frames. Demonstrate it on a kerb at walking pace, never
  as stair safety. RGB alone found the stairs on 1 of 450 frames.
- **Distances** are in camera heights; metres need the camera height (LiDAR or a measured value).
- **Surface damage** (3B) is rare on ordinary sidewalks (6 % of outdoor frames had any 3B detection).
- Detector and conversion limits: `results/ios/` (input shape, parity, device benchmark).

## After

- Stop recording; export the session. `Documents/Diagnostics/demo_status.json` holds the last status (rates, hazards,
  thermal state), readable from the Mac with `xcrun devicectl device copy from ...`.
- A recorded demo walk can be replayed through the Python reference (`deployment/ios/replay.py`, Phase 6C tooling) for
  comparison with what the phone showed.
