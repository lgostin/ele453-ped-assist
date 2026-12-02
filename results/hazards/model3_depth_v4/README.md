# LiDAR v4 (experimental, iteration 4): diagnosis of iteration 3 and two targeted corrections

**Detector:** `models/hazards/spatial/depth_hazards_v4.py` (`lidar_levelchange_dev_v4`). It is iteration 3 plus two
corrections:
- **A. Reference-anchored gradient.** Where iteration 3 has no local gradient (fewer than 3 rows observed), the
  gradient comes from a line through the frame's ground reference and the observed rows. This applies only 0.2–1.5 m
  beyond the reference.
- **B. Shadow-only gaps.** An occlusion gap needs at least 2 consecutive rows with **no** confident point.

**Registered first:** `docs/decisions/2026-12-01-lidar-v4-registration.md`, commit `0078990`. The 15 criteria are
those of iteration 3, unchanged.

**Data:** synthetic data and the two 30 November walks (development data). The morning walks were not run or looked
at.

**Outcome: 13 of 15 pass; it fails D1 and N2 (stair timing).** It is not a candidate. This was the last development
iteration before Thursday. Details are in `acceptance.json`.

## 1. Why iteration 3 confirmed stair tops late (`diagnosis.json`)

| stage | finding |
|---|---|
| initial detection | not the cause: same first frame as v1 (day 325.20 s, night 560.87 s) |
| per-frame geometry | fewer columns qualify, so components are narrower. Day: the edge is placed at 1.3 m instead of 0.9–1.0 m on 2 frames |
| association | box IoU with the previous frame falls below the tracker's 0.3 (night: 0.27 and 0.22 against v1's 0.40 and 0.37) |
| confirmation | unchanged rule (3 matches), reached 0.27–0.30 s later |

**Cause in the columns.** The stair-top cell lies 0.7–0.9 m ahead. The 0.6 m before it is barely observed, so there
is no local gradient, and iteration 3 reads that as "no evidence".

## 2. What the corrections did

| | iteration 3 | v4 |
|---|---|---|
| S2, outermost stair columns | lost (one landing cell, no gradient) | **fixed** by A |
| S4, noisy 30 % crest at 2.5 m (grazing gap, 1–2 points per cell) | false drop | **fixed** by B |
| stair tops (D1, N2) | 1.57 s / 1.40 s against v1's 1.83 s / 1.70 s | **unchanged** (1.57 s / 1.40 s) |
| kerb drop 713 s, downhill false drops, RGB, stale | kept, 0, 100 %, 0 | same |

**Why A did not reach the stair tops.** The frame's ground reference is the nearest visible corridor ground, and at a
stair top that is the landing's last strip, 0.56–1.02 m ahead. The edge cell therefore lies −0.10 to +0.05 m from the
reference, inside the registered 0.2 m minimum baseline, so A never applies there. The user's surface nearer than
about 0.6 m is outside the depth map's view. At a stair top, no geometry in the frame shows how the landing slopes.

## 3. The hybrid H (iteration 3's gap test plus v2's absolute steep window), investigated, not a candidate

| | v1 | H | v4 |
|---|---|---|---|
| synthetic 30 % downhill, clean / noisy | drop / drop | **drop / drop** | none / none |
| synthetic 30 % crest at 1.8 m, clean / noisy | drop / drop | **drop / drop** | none / none |
| day staircase, every frame | 1.83 s | 1.83 s | 1.57 s |
| night descending stair, every frame / 15 Hz | 1.70 / 1.60 s | **1.43 / 1.53 s** | 1.40 / 1.53 s |
| day kerb 713 s; night downhill false drops | kept; 10 | kept; 0 | kept; 0 |

H brings back the 30 % slope and crest failures, which v2 also has. It still delays the night stair: that evidence
comes through gaps, and H's gap test has no gradient there either.

## 4. Cost (`cost.json`, interleaved, every 6th frame, desktop, one thread)

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| mean ms, day / night | 9.13 / 10.02 | +0.0 / +0.2 % | +0.3 / +1.0 % | +1.1 / +1.8 % |

## Files

| file | content |
|---|---|
| `acceptance.json` | every criterion, and the hybrid's result |
| `diagnosis.json` | stair trace (components, IoU, tracks), column gate, points per gap cell |
| `synthetic.json`, `hybrid_synthetic.json` | v1–v4 and H on every synthetic case |
| `{day,night}_evaluation.json`, `compare_{day,night}.json` | v4 on the walks; events of v1–v4 side by side |
| `hybrid_*` | the same for H |
| `cost.json`, `run_info.json` | cost; commands and inputs |
