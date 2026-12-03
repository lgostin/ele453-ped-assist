# Model 3 on the night walk: frozen evaluation of a held-out session (Phase 6C)

**Data:** session `20261130-185958`, a walk after dark: 589.1 s, 17,615 frames, hand-held at chest height, LiDAR depth on every frame (Mac agent's handoff).
- **Held out:** no parameter was set on this session. If anything is tuned on it later, it is no longer held-out data.
- **Separate:** it is reported apart from the first (day, development) walk in `model3_rgb_v1` and `model3_depth_v1`.

**Frozen:**
- the 3A E7 and 3B E3 detectors;
- the Model 3 component defaults (three matches to confirm);
- the LiDAR baseline `lidar_levelchange_dev_v1` (`DEPTH` unchanged).

The tools ran unchanged, apart from the session's own segment table (`segments_20261130-185958.json`).

**No ground truth.** There are no labels and no physical measurements. Event judgements below are my own inspection of event frames, the same method as on the day walk; none of the figures is an accuracy or recall figure.

**Privacy:** the recording and all imagery stay private and read-only, outside git.

## 1. Integrity and sensors

| | |
|---|---|
| manifest, verified independently (`recording_check.json`) | 35,234 / 35,234 files match, 0 missing, 0 unlisted, 2,162,710,870 bytes (the Mac agent's check agrees) |
| conventions vs my own ARKit conversion | identical intrinsics, yaw and position; gravity within 0.06° |
| ARKit position discontinuities | none (day walk: 133) |
| tracking | `normal` on every frame |
| scene segments | identified by hand from brightened contact sheets (one thumbnail every 5 s, every 1 s at transitions), before any detector output of this session was looked at. The direction of each staircase was checked against the ARKit camera height |

| segment | minutes |
|---|---|
| outdoor sidewalk and path | 6.1 |
| crossings (5) | 1.1 |
| stairs: 3 ascending flights (143–157 s, 238–248 s, 487–495 s) and 1 descending exterior stair (557–566 s) | 0.68 |
| asphalt roadway or driveway | 0.88 |
| parking lot | 0.35 |
| indoor | 0.67 |

## 2. LiDAR at night (`evaluation.json` → `depth`)

| segment | ground reference | high / medium / low confidence (lower half of the map) | ground noise median / p90 |
|---|---|---|---|
| outdoor | 99.1 % (day 97.5 %) | 0.78 / 0.16 / 0.06 | 1.6 / 3.2 mm (day 1.6 / 5.3) |
| crossings | 98.0 % | 0.77 / 0.16 / 0.06 | 1.9 / 3.9 mm |
| stairs | 80.8 % | 0.71 / 0.20 / 0.10 | 3.6 / 42 mm |
| roadway, parking lot | 100 % | 0.91 / 0.07 / 0.01 | 2.0 / 3.2 mm |
| indoor | 65.4 % (day 72.1 %) | 0.73 / 0.16 / 0.11 | 3.2 / 28 mm |

The darkness does not degrade the depth on the ground ahead: the LiDAR is an active sensor.
- **Lower whole-map confidence in the handoff:** the handoff reports less high-confidence depth over the whole map than on the day walk (45.8 % vs 51 %). That loss is mostly in the sky and at range; in the lower half of the map, high confidence is at least as common as by day (outdoor 0.78 vs 0.66).
- **Detector time:** 12.2 ms mean, 18.4 ms p95 per frame (Python, desktop CPU).

## 3. Level-change events (`evaluation.json` → `events`)

Counts are eligibility events of `elevation_drop` and `elevation_rise`; the detector is unchanged and only the rate varies.

| segment | 30 Hz (every frame) | 15 Hz | 10 Hz | 5 Hz |
|---|---|---|---|---|
| outdoor sidewalk (6.1 min) | 15 | 13 | 8 | 3 |
| crossings | 7 | 5 | 5 | 0 |
| stairs | 14 | 8 | 6 | 4 |
| roadway | 3 | 2 | 1 | 0 |
| parking lot, indoor | 0 | 0 | 0 | 0 |

**Mobile configurations** (3A 15 Hz, 3B 5 Hz):
- With LiDAR at 15 Hz (`fused_15_5_lidar15`) or 30 Hz (`fused_15_5_lidar30`), the LiDAR events are those of LiDAR alone at that rate.
- All three configurations keep **182 / 182** of the RGB-only events at the same rates; at every frame, 264 / 264 are kept.
- No event came from a stale observation in any run.

**My inspection of the events:**
- **Ascending stairs.** All three ascending flights give `elevation_rise` events in the path at 30 Hz: 146–152 s, 238–244 s, 490 s, plus 142 s just before the first one. This is the first real-data check of rises on stairs; the day walk had only descending stairs.
- **The descending stair:** see the next section.
- **Kerbs at crossings:** drops and rises at the kerb ramps and kerbs of crossings (89 s, 98 s, 252–253 s, 365 s), and at the kerb onto the roadway (322.8 s). They are plausible but not measured.
- **False events on a steep downhill sidewalk.** 10 of the 15 outdoor events (384–395 s) are `elevation_drop` on a continuous sidewalk that descends at 17–21 % (ARKit height against distance travelled), with no step in the frames. This is the limitation the synthetic fixture `slope_down_20pct` had already shown: there the hidden-gap grade (0.2) equals the slope. It is now confirmed on independent data. It is not fixed: that would be tuning.
- **Unverified:** the other outdoor events (158 s, 369 s near a kerb, 514 s on an 11–13 % descent).

## 4. The descending stair (case `stairs_descent_night_01`; descent starts at 562.67 s)

| configuration | first eligible level change | before the descent | LiDAR edge distance |
|---|---|---|---|
| LiDAR only, 30 Hz | `elevation_drop` at 560.97 s | 1.70 s | 0.9 m |
| LiDAR only, 15 Hz | 561.07 s | 1.60 s | 0.8 m |
| LiDAR only, 10 Hz | 561.07 s | 1.60 s | 0.8 m |
| LiDAR only, 5 Hz | 561.93 s | 0.73 s | 0.5 m |
| RGB only (every frame / 15–5 Hz) | 3A `stairs` at 557.50 / 557.53 s | 5.17 / 5.13 s | — |
| fused (every frame; 15–5 Hz with LiDAR 5, 15 or 30 Hz) | the RGB `stairs` event first | 5.1–5.2 s | — |

- **The RGB `stairs` event may be a different staircase.** At 557–561 s the frames also show the building's ascending exterior flight, so the RGB event may refer to that one rather than the descent. That cannot be decided without labels.
- **The LiDAR drop is the descent:** −1.1 m, 0.9 m ahead in the path.
- **Day walk, for comparison:** 1.83 s / 0.9 m at 30 Hz, 1.77 s at 15 Hz.

## 5. RGB detectors and walking direction at night (`baseline.json`, `walking.json`)

**Detections per frame, outdoor, 3A at confidence ≥ 0.25:**

| class | night | day |
|---|---|---|
| person | 0.67 | 1.57 |
| vehicle | 0.83 | 1.97 |
| pole | 0.70 | 2.01 |
| tree | 0.24 | 1.31 |
| stairs | 0.023 | 0.003 |

The route and scenes differ from the day walk, so these counts are not a recall comparison. The effect of darkness cannot be separated from that of the scenes without labels.

**Eligibility events (reference configuration):** 24.8 per min outdoor, 18.3 after the cooldown (day: 34.6 and 20.4). At 15 / 5 Hz: 17.9 and 13.4.

**Walking direction:** this is consistency with ARKit's own trajectory, not verified accuracy.

| straight walking | median | p95 | within 2σ |
|---|---|---|---|
| visual-inertial (VIO) | 1.9° (day 1.6°) | 6.9° (day 6.2°) | 97.6 % |
| gyroscope only | 4.3° | 19° | 73 % |

## 6. Limitations

- **One night session:** route, lighting and scenes differ from the day walk at once.
- **No ground truth.** Events were judged by inspection, and no heights or distances were measured.
- **No accuracy claims:** detection counts are not recall, and LiDAR events are not precision.
- **The steep-downhill false drop** is confirmed and remains in the frozen baseline. So do the earlier limitations: short warning distance, fragmentation, and nothing claimed below about 6 cm.
- **Indoor:** 0.67 min only, entering a private home; indoor figures carry little weight.

Files: `recording_check.json`, `segments_20261130-185958.json`, `baseline.json` (RGB-only replays), `walking.json`, `evaluation.json` (LiDAR and fused), `detect_resources.peaks.json`, `run_info.json`.
