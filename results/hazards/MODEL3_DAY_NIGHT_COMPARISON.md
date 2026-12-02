# Model 3 on real iPhone walks: day (development) vs night (held out)

The frozen detectors and the frozen LiDAR baseline `lidar_levelchange_dev_v1` were used throughout, with no training and no tuning on the night walk.
- **No ground truth:** there are no labels or physical measurements yet. Event judgements come from inspecting the event frames, and no figure here is an accuracy or recall figure.
- **Details:** `model3_rgb_v1/`, `model3_depth_v1/` (day) and `model3_night_v1/` (night).

## Key messages

1. **LiDAR finds the descending stairs.** Before the first step down, a descending level change is eligible for announcement in the path: 1.8 s ahead by day and 1.7 s at night, with the edge about 0.9 m ahead. By day, RGB alone reported nothing at that staircase.
2. **It held up on an independent session.** On the night walk, which played no part in setting any threshold, the LiDAR baseline:
   - found the descending stair;
   - gave step-up events on all three ascending flights;
   - kept its ground reference on 99 % of outdoor frames: darkness does not affect it.
3. **One failure was predicted and then observed.** A synthetic test (20 % downhill) predicted a false "drop" on steep continuous slopes, and the night walk showed it: 10 false drops on a 17–21 % sidewalk. A targeted v2 correction is proposed, not implemented (`docs/decisions/2026-11-30-lidar-v2-slope-proposal.md`).
4. **Fusion never removed an RGB observation.** Fused runs kept 100 % of the RGB-only events in every configuration, day and night.
5. **The processing rate matters.** At 5 Hz the short-lived kerbs are not confirmed; at 15–30 Hz they are. 30 Hz is provisionally adopted (on-device benchmark; the Swift port matches Python on 8,577 real depth maps and all fixtures).

## Comparison

| | day walk (development) | night walk (held out) |
|---|---|---|
| duration, frames | 14.1 min, 25,460 | 9.8 min, 17,615 |
| integrity (independent SHA-256) | 50,544 / 50,544 files | 35,234 / 35,234 files |
| ARKit position jumps | 133 (127 in one 30 s window, removed causally) | 0 |
| walking direction, straight, VIO vs ARKit trajectory (consistency, not accuracy) | 1.6° median, 6.2° p95 | 1.9° median, 6.9° p95 |
| LiDAR ground reference, outdoor | 97.5 % of frames | 99.1 % of frames |
| LiDAR ground noise, outdoor (median) | 1.6 mm | 1.6 mm |
| **descending stairs, RGB only** | not reported (E7 `stairs` on 1 of 450 frames) | 3A `stairs` eligible 5.2 s before, possibly for a nearby ascending flight (not decidable without labels) |
| **descending stairs, LiDAR, 30 Hz** | **1.83 s before, edge 0.9 m** | **1.70 s before, edge 0.9 m** |
| same at 15 Hz / 5 Hz | 1.77 s / 1.43 s | 1.60 s / 0.73 s |
| ascending stairs (LiDAR rises) | none on the walk | all 3 flights |
| kerbs at crossings (LiDAR, 30 Hz) | 3 events at 2 crossings (real by inspection) | 7 events at 4 crossings (plausible, unmeasured) |
| LiDAR events on ordinary sidewalk, 30 Hz | 0 in 9.2 min | 15 in 6.1 min: **10 false** on a 17–21 % downhill, 5 unverified |
| LiDAR events indoors / parking lot | 0 / 1 (likely false, at a car) | 0 / 0 |
| RGB events kept in fused (every frame; 3A 15 / 3B 5 Hz) | 454 / 454; 339 / 339 | 264 / 264; 182 / 182 |
| eligibility from stale observations | 0 in every configuration | 0 in every configuration |
| RGB eligibility events, outdoor (every frame) | 34.6 / min | 24.8 / min (other route and scenes: not a recall comparison) |

**Cost:**
- Python, desktop CPU, one thread: 9.6 ms per depth frame (day, sampled at 5 Hz) and 12.2 ms (night, every frame).
- iPhone: 30 Hz is feasible per the Mac agent's on-device benchmark.

## Not claimed

- **Detection accuracy, recall or precision:** no labels yet.
- **Measured heights or distances:** no tape-measured references yet. Edge distances are the LiDAR's own estimate.
- **Hazards below about 6 cm.**
- **Anything about night versus day RGB performance:** the two walks differ in route, scenes and lighting at once.

**Next:** controlled, measured recordings (steep slopes, ramps, kerbs, stairs), assigned to development or held-out sets before evaluation. Then v2 against acceptance criteria fixed in advance.
