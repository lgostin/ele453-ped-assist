# LiDAR v2 (experimental): steep-slope correction on synthetic data and both walks

**Detector:** `depth_hazards_v2.py`, iteration 2. It is v1 except in the hidden-gap branch, where the relaxed 0.2 grade now needs either:
- an occlusion gap of at least 0.2 m whose fall is steep (≥ 0.35), or
- a 0.3 m window falling at ≥ 0.35.

**Rules:**
- **Registered first:** the parameters and criteria were registered before any run (`docs/decisions/2026-11-30-lidar-v2-slope-proposal.md`, §6–7).
- **Both walks are development data** for v2.
- **v1 untouched:** it stays frozen, and its results and tags are unchanged.
- **Not deployed;** no Swift port requested.

**Outcome: it fails 2 of 13 criteria (S1 at 30 %, D2), so it is not a candidate as is.** The full record is in `acceptance.json`.

## What it fixes

| | v1 | v2 |
|---|---|---|
| night false drops on the 17–21 % downhill (384–395 s, every frame) | 10 | **0** |
| night LiDAR events on sidewalk, every frame / 15 Hz | 15 / 13 | 4 / 2 |
| synthetic downhill slopes giving a drop (clean and noisy) | 20, 25, 30 % | 30 % only |

## What it keeps

| | v1 | v2 |
|---|---|---|
| day staircase: eligible before the descent (every frame / 15 Hz / fused at 30 Hz) | 1.83 / 1.77 / 1.83 s | same |
| night descending stair (every frame / 15 Hz) | 1.70 / 1.60 s | same |
| day second flight; night events in stairs segments (rises on all three ascending flights) | yes; 14 | yes; 14 |
| night crossing events | 7 | 7 (2 shifted by 1–4 frames) |
| RGB events kept in fused runs; eligibility from stale observations | 100 %; 0 | 100 %; 0 |
| detector time, interleaved on the same frames, 5 Hz sampling (`cost.json`) | 9.4 / 10.4 ms | −0.3 % / +0.2 % |

## What it breaks

1. **Day kerb drop at 713 s: lost.** At every frame, 2 of the 3 crossing events are lost, both of them this kerb; the kerb rise at 721 s stays.
   - **Cause:** the kerb's occlusion gap (0.4–0.6 m behind a flat approach) falls at grade 0.26–0.33, just under the registered 0.35.
   - **Seen in advance:** this was the risk recorded when iteration 2 was registered.
2. **Synthetic 30 % downhill: still a drop.** Cell-height quantisation lets a 0.3 m window of a uniform 30 % slope reach 0.35. The margin to the threshold is too thin.

Iteration 1 (registered first) failed S1 on 20–30 %, because sparse far cells look like occlusion gaps. It is kept reproducible as `DEPTH_V2_ITER1`.

## Proposed next iteration (not run; for a decision after tomorrow's recordings)

Measure the fall across an occlusion gap **relative to the slope of the surface before it** (a line fitted to the observed cells before the gap), instead of against a fixed grade.
- A kerb behind a flat approach keeps its full 0.15–0.17 m.
- A sparsely sampled slope of any grade leaves about 0.

This stays inside the same branch. The controlled recordings (kerbs at measured distances, slopes of 10–25 %) are the right data to set and check it, so it is not tuned on the two walks now.
