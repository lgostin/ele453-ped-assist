# Proposal: LiDAR level-change detector v2, steep continuous slopes vs abrupt drops (2026-11-30)

**Status:** accepted for experimental implementation (2026-11-30). §6 was recorded **before any v2 code was written**. `lidar_levelchange_dev_v1` stays frozen and unchanged (`depth_hazards.py`, `DEPTH`), and so do the v1 tags and day / night results. v2 is not deployed and no Swift port is requested until the independent controlled evaluation. No network training.

## 1. The failure

The frozen v1 reports an `elevation_drop` on a continuous downhill of about 20 %.
- **Predicted synthetically:** fixture `slope_down_20pct`, a false drop at 1 m.
- **Observed on independent data:** the night walk, 10 of 15 outdoor events, on a sidewalk descending at 17–21 % (ARKit height against distance) with no step (`results/hazards/model3_night_v1/`).

**Mechanism** (`model3_depth_diagnose.py`, which re-traces v1's per-column decision and is asserted to reproduce v1's edges). Every corridor column of the false events fires through the **hidden-gap rule**:
- The lowest cell `lo` lies 0.7–1.5 m beyond the edge cell `a`.
- The rule then accepts a grade of only 0.2, because a real drop hides the ground behind it.
- On a 20 % slope the fall from `a` to `lo` reaches 0.10 m, and its grade equals 0.2.

The rule assumes a hidden gap but never checks that one exists.

| events (corridor columns, medians) | grade a→lo | ground between a and lo observed | largest fall between consecutive observed cells |
|---|---|---|---|
| night downhill false drops, 384–395 s (5 frames) | 0.20–0.21 | 60–100 % | 0.03–0.07 m |
| real kerbs via the same rule (day 713 s; night 323 s) | 0.21 | 43–55 % | 0.15–0.24 m |
| day stair top, 325.3 s (real) | 0.35 (steepest column 0.40) | **100 %** | 0.045 m |
| night descending stair, kerbs at crossings (real) | 0.37–0.73 | 0–93 % | 0.11–1.0 m |

**Two constraints follow:**
1. Real kerbs also pass through the relaxed rule, so the rule cannot simply be removed.
2. A staircase seen from its top is fully observed with small per-cell falls: a flight looks like a steep surface on a 0.1 m grid. So abruptness alone would remove a real staircase.

The discriminating property is **local steepness or an occlusion gap**:
- a slope is uniformly gentle and fully observed;
- a kerb has an abrupt fall or an unobserved gap;
- a flight has a locally steep section (riser over tread, about 0.17 / 0.30 ≈ 0.57).

## 2. Recommended correction (targeted: one branch of `edges`)

Keep the hidden-gap branch, but accept its relaxed grade only when the profile from `a` to `lo` shows evidence of a discontinuity. At least one of these must hold:
1. **Occlusion gap:** a run of at least $n_g$ consecutive empty cells between `a` and `lo`. Proposed $n_g = 2$, that is ≥ 0.2 m unobserved. That is the ground a drop hides: at distance $D$ from a camera at height $H_c$, a drop of depth $h$ hides about $D\,h/(H_c - h)$, which is ≥ 0.2 m for a 0.10 m drop at ≥ 1.9 m with the camera 1.05 m high (closer, the riser itself is visible and condition 2 applies).
2. **Locally steep section:** some window of $w$ observed cells between `a` and `lo` falls at a grade ≥ `min_grade` (0.35, the threshold v1 already uses for near edges). Proposed $w = 3$, 0.3 m, one stair tread. Over $w$ cells, a 20 % slope falls 0.06 m; the 0.35 grade needs 0.105 m.

Otherwise the column is a **continuous slope**: no edge, and it stays connected to the user's surface, as v1 already treats slopes under 19°.

**Unchanged:** the near rule, rises, the plateau test, connectivity, components, all thresholds and the observation interface. The change adds two parameters ($n_g$, $w$). Their values are set from geometry here, not fitted to any recording.

**Expected effect:**
- slopes up to just under 35 % no longer give drops;
- kerbs keep their abrupt fall or their occlusion gap;
- a staircase seen from its top keeps a locally steep 0.3 m window.

**Cost:** one pass over at most 15 cells per column, negligible next to v1.

## 3. Alternatives considered

| option | what | why not first |
|---|---|---|
| B. Piecewise ground plane | measure drops as residuals below the user's own surface extrapolated forward (slope fitted to the nearest cells, or the ARKit vertical trajectory of the last metres walked) | larger change: the reference, connectivity and rise test all move. The fitted approach slope was not measurable on 1 of the 5 false frames and on the stair top (fewer than 3 near cells), so it needs the ARKit fallback. Next step if a kerb at the foot or crest of a steep slope fails A |
| C. Surface-normal change | normals per patch; edges where the normal turns by more than θ | most general, but noisy at 0.1 m cells beyond about 2 m (point density falls tenfold from 1–2 m to 4–5 m). Largest port and fixture change |

## 4. How v2 would be developed and judged (fixed now, before any v2 code)

**Separate module.** `depth_hazards_v2.py` with its own `DEPTH_V2` and version string `lidar_levelchange_dev_v2`. v1 stays importable and frozen, and both run side by side in the evaluation tools.

**Synthetic acceptance**, extending the fixtures:
- downhill slopes of 15, 20, 25 and 30 %, clean and noisy: no drop;
- every v1 level-change fixture unchanged, apart from `slope_down_20pct`;
- new cases, all found:
  - 0.10 m and 0.15 m steps at the crest of a 10 % and a 20 % downhill;
  - a kerb at the foot of a slope;
  - stairs approached from the top at 1.5, 2 and 3 m.

**Day walk (development):**
- staircase lead time not shorter than v1 (1.83 s at 30 Hz);
- both kerbs kept;
- no new events on sidewalk or indoors.

**Tomorrow's controlled recordings:** assign them to development and held-out sets by session and location **before** looking at results.

**Night walk:** report v2 on it, labelled **seen data**. It motivated the change, so it is no longer held-out for v2.

**Swift:** new v2 fixtures (format v2 plus the two parameters). The v1 fixtures stay as they are.

## 5. Controlled recordings that matter for v2

Each with tape or level-app measurements and the camera height.
1. **Steep continuous slopes:** measured downhill and uphill at about 10, 15, 20 and 25 %, 30 s or more each.
2. **Slope transitions:** a crest (level to downhill) and a sag (downhill to level).
3. **Edges on slopes:** a kerb or step at the crest and at the foot of a slope; a ramp beside a kerb.
4. **Stairs from the top:** descended from straight on and at an angle, with rise and run measured.
5. **Ramps:** a kerb ramp and an accessible ramp, as negatives.

## 6. Pre-registered parameters and acceptance criteria (recorded before implementation)

**Data rule:** both existing walks are **development data** for v2 (the night walk motivated it). Only tomorrow's controlled recordings can give an independent v2 evaluation.

**Parameters.** `DEPTH_V2` is `DEPTH` plus:
- `gap_cells` $n_g = 2$, which is 0.2 m;
- `steep_cells` $w = 3$, which is 0.3 m;
- `steep_grade` 0.35, equal to `min_grade`.

**The new test.** In the hidden-gap branch only (`lo − a > max_gap`), the relaxed grade is accepted when at least one of these holds:
1. some run of at least $n_g$ consecutive rows strictly between `a` and `lo` is empty;
2. for some observed row $i$ with $a \le i$ and $i + w \le lo$, row $i + w$ is also observed and $(h_i - h_{i+w}) / (w\,c) \ge 0.35$.

Everything else is v1. No parameter is changed after this point without being reported as a new iteration.

**S. Synthetic** (camera 1.3 m high, pitched down 35°, as in the fixtures; noisy = the fixtures' degradation):

| | criterion | v1 now |
|---|---|---|
| S1 | no `elevation_drop` on downhill slopes of 15, 20, 25 and 30 %, clean and noisy | drops on all of 20–30 % |
| S2 | on all 23 v1 geometry fixtures, the same components as v1's expected values (kinds, and edges within 1 mm), except `slope_down_20pct`, which must give `[]` | (reference) |
| S3 | an `elevation_drop` within 0.3 m of the true edge wherever v1 finds one. The cases: a 0.10 m step at the crest of a 20 % downhill; a 0.15 m step at the crest of a 10 % and of a 20 % downhill; a 0.12 m kerb 0.6 m below the foot of a 20 % downhill; stairs down from the top at 1.5 m and at 2.0 m | all found. Not found by v1, so not required: a 0.10 m step on a 10 % crest; stairs from 3 m |

**D. Day walk.** Configurations: every frame, plus fused 3A 15 Hz, 3B 5 Hz, LiDAR 15 and 30 Hz.

| | criterion | v1 |
|---|---|---|
| D1 | staircase eligible no later than v1 | 1.83 s before the descent every frame, 1.77 s at 15 Hz |
| D2 | the second flight and both kerb crossings (713 s, 721 s) keep an event wherever v1 has one | |
| D3 | no more LiDAR events than v1 on sidewalk, indoors and in the parking lot | 0, 0, 1 |

**N. Night walk.**

| | criterion | v1 |
|---|---|---|
| N1 | at least 8 of the 10 false drops at 384–395 s removed (every frame) | 10 |
| N2 | descending stair eligible no later than v1 | 1.70 s every frame, 1.60 s at 15 Hz |
| N3 | rises unchanged (the test touches drops only) | |
| N4 | every crossing with a v1 event keeps one | |
| N5 | no new LiDAR events elsewhere | |

**Both walks:** 100 % of RGB events kept in every fused run, and no eligibility from stale observations.

**C. Cost:** v2 mean detector time at most 10 % above v1, interleaved on the same frames (desktop, one thread).

**Outcome:**
- all criteria pass: v2 becomes a candidate for the independent controlled evaluation, still not deployed;
- any criterion fails: report it as is.

## 7. Iteration log

### Iteration 1 (`gap_needs_steep: False`, as registered in §6): fails S1

- **Synthetic result:** drops remain on the clean and noisy 20, 25 and 30 % slopes, now at about 2.7 m. S2 fails on `slope_down_20pct`; S3 passes. Not evaluated on the walks.
- **Cause:** beyond about 2.7 m a receding slope is sampled sparsely. Cells there hold 2–3 points, against `min_points` 3, so they alternate between observed and empty, and condition 1 sees "occlusion gaps" where nothing is hidden.

### Iteration 2, registered before running (`gap_needs_steep: True`)

- **Change:** an occlusion gap counts only if the fall across it is itself steep. With $i$ and $j$ the observed rows on either side of the empty run, it needs $(h_i - h_j)/((j - i)\,c) \ge$ `steep_grade` (0.35).
- **Reason:** behind a real drop of depth $h$, the hidden length is about $D\,h/(H_c - h)$, so the fall across the gap has grade about $(H_c - h)/D$. That is ≥ 0.35 out to about 3 m for a 1.05–1.3 m camera. A sparsely sampled 20 % slope falls at 0.2 across any gap.
- **Unchanged:** condition 2, all parameter values and all criteria.
- **Expected cost:** kerbs seen only from beyond about 3 m behind a long gap may no longer qualify through condition 1. They can still qualify through condition 2, or nearer through the near rule.

**Iteration 2 result** (`results/hazards/model3_depth_v2/`): passes 11 of 13 criteria, so it is **not a candidate as is**.
- **Fixed:** the night downhill false drops are removed (10 of 10).
- **Unchanged:** stairs warnings, rises, crossings at night, RGB retention; cost +0.2 % at most.
- **Fails S1:** a 30 % synthetic slope still gives a drop, because quantisation brings a 0.3 m window to 0.35.
- **Fails D2:** the day kerb drop at 713 s is lost, because its occlusion gap falls at 0.26–0.33 against 0.35.

**Proposed iteration 3 (not run).** Measure the fall across a gap relative to the slope fitted to the observed cells before it, not against a fixed grade. It would be set and checked on the controlled recordings (measured kerbs and slopes), not tuned on the two walks.
