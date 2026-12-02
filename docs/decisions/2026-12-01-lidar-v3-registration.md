# LiDAR level changes v3 (iteration 3 of the slope correction): registration (2026-12-01)

**Status:** registered **before any v3 code was written or run**. Covers the formulation, the parameters, the
development acceptance criteria and the protocol for the held-out morning walks
(`docs/decisions/2026-12-01-heldout-morning-walks.md`, on `feat/ios-deployment`).

**Unchanged:**
- v1 (`depth_hazards.py`, `lidar_levelchange_dev_v1`, frozen) and v2 iteration 2 (`depth_hazards_v2.py`) stay as
  they are, failures included.
- v3 is a separate module, `depth_hazards_v3.py`, with version `lidar_levelchange_dev_v3`.
- Nothing is deployed, ported to Swift or trained.

## 1. Why: the two failures of v2 iteration 2

See `docs/decisions/2026-11-30-lidar-v2-slope-proposal.md` §7 and `results/hazards/model3_depth_v2/`.

v2 accepts v1's relaxed hidden-gap grade (0.2) only when there is evidence of a discontinuity between the edge cell
$a$ and the lowest cell $lo$. Both of its tests compare an **absolute** grade with `steep_grade` = 0.35:

1. **Occlusion gap.** The kerb drop at 713 s on the day walk is lost.
   - Its gap lies behind a flat approach and falls at only 0.26–0.33.
   - The reason is geometric: behind a drop of depth $h$ seen from a camera at height $H_c$ and distance $D$, the
     fall across the gap has grade about $(H_c-h)/D$. That falls below 0.35 beyond about 2.6 m for a 1.05 m camera.
2. **Steep window.** A uniform 30 % synthetic downhill still gives a drop.
   - Cell-height quantisation brings a 0.3 m window of it to 0.35.
   - An absolute grade threshold cannot separate a steep slope from a step whose own grade is close to it.

In both cases the test should ask how far the surface falls **below where its own local gradient predicts**, not how
steep it is.

## 2. Formulation

**Symbols.** One lateral column of the height grid holds rows $k = 0, 1, \dots$ (forward cells of size $c = 0.1$ m).
- $h_k$ is the height of row $k$ (metres, gravity-aligned, the 25th percentile of its points). It is undefined when
  the cell is empty.
- $a$ is the current cell of v1's column walk and $lo$ is the lowest observed row within `max_gap_drop` ahead of it.
- The **hidden-gap branch** is the case $lo - a > $ `max_gap`$/c$. It is the only branch that changes, exactly as in v2.

**Local surface gradient at row $i$.** $s_i$ is the least-squares slope of height against forward distance over the
observed rows $k$ with $i - n_s < k \le i$:

$$s_i = \frac{\sum_k (z_k - \bar z)(h_k - \bar h)}{\sum_k (z_k - \bar z)^2}, \qquad z_k = k\,c$$

- $\bar z$ and $\bar h$ are the means over those rows.
- $n_s$ = `slope_cells` = 6 (0.6 m, the same length as v1's `max_gap`).
- At least $m_s$ = `slope_min_cells` = 3 observed rows are required. With fewer, $s_i$ is undefined and row $i$ gives
  no evidence. Without a local surface there is nothing to measure a discontinuity against, so the test errs
  towards "slope".
- On a downhill, $s_i < 0$.

**Detrended fall from row $i$ to a later row $j$.** This is how far row $j$ lies below the surface at row $i$
extended forward at its own gradient:

$$F_{ij} = \bigl(h_i + s_i\,(j-i)\,c\bigr) - h_j$$

- A uniform slope of any grade gives $F_{ij} \approx 0$, up to cell noise and the error of $s_i$.
- A drop of depth $h$ gives $F_{ij} \approx h$, whatever its distance and whatever the slope before it.

**The v3 test.** In the hidden-gap branch, v1's relaxed grade is accepted only when at least one of these holds.
It replaces v2's two absolute tests.
1. **Occlusion gap:**
   - $i < j$ are consecutive observed rows with $a \le i$ and $j \le lo$;
   - at least $n_g$ = `gap_cells` = 2 rows between them are empty;
   - $s_i$ is defined and $F_{ij} \ge \delta$.
2. **Locally steep section:**
   - rows $i$ and $i + w$ are observed, with $a \le i$ and $i + w \le lo$ ($w$ = `steep_cells` = 3, 0.3 m);
   - $s_i$ is defined and $F_{i,i+w} \ge \delta$.

$\delta$ = `excess_drop` = 0.10 m, the smallest level change v1 reports (`min_drop`). The value comes from geometry:
- a drop's detrended fall is its depth;
- one stair riser over flat ground is 0.15–0.18 m.

Otherwise the column is a continuous surface, exactly as in v2.

**Parameters.** `DEPTH_V3` is `DEPTH` (v1, unchanged) plus `gap_cells` 2, `steep_cells` 3, `slope_cells` 6,
`slope_min_cells` 3 and `excess_drop` 0.10. v2's `steep_grade` and `gap_needs_steep` are not used.

**Unchanged:** everything else in v1 is untouched:
- the points, the reference, the grid, the near rule ($lo - a \le$ `max_gap`), rises, the plateau test,
  connectivity, edge placement and components;
- the observation interface, the image box and the classes.

**Expected cost:** one extra least-squares fit of at most 6 points per candidate row, only in hidden-gap columns.

**Predicted limitations, recorded now:**
- **Slopes of 35 % or steeper** (≥ 19°) fall through the *near* rule, at 0.35 over at most 0.6 m. That rule is not
  touched. Such a slope remains an edge by v1's design.
- **A crest** (level, then a steep downhill) followed at once by a sparsely sampled gap can be under-detrended, because
  $s_i$ still includes level cells. Criterion S4 checks this.
- **Potholes and damaged pavement** are below the decimetre scale v1 was built for. v3 does not change that.

## 3. Development acceptance criteria (synthetic and the two 30 November walks only)

**Data rule.** `20261130-151440` (day) and `20261130-185958` (night) are development data. Synthetic terrains use the
fixtures' camera: 1.3 m high, pitched down 35°. "Noisy" means the fixtures' degradation (1 % noise, 10 % holes,
medium-confidence pixels).

| | criterion | source |
|---|---|---|
| S1 | no `elevation_drop` on downhill slopes of 15, 20, 25 and 30 %, clean and noisy | v2 S1 (failed at 30 %) |
| S2 | on all 23 v1 fixtures, the same components as v1's expected values, except `slope_down_20pct`, which must give `[]` | v2 S2 |
| S3 | a drop within 0.3 m of the true edge on v2's six cases: 0.10 / 0.15 m steps at 10 / 20 % crests, a 0.12 m kerb below a 20 % slope, stairs from the top at 1.5 and 2.0 m | v2 S3 |
| S4 | **new:** no drop at a crest without a step (level, then a 20 % or 30 % downhill from 1.8 m and from 2.5 m) or at a sag (a 20 % or 30 % downhill to 1.5 m, then level), clean and noisy | §2 limitation |
| S5 | **new**, the synthetic counterpart of D2: camera 1.05 m high, a step down of 0.12 or 0.15 m at 2.5, 3.0 and 3.5 m on flat ground (clean). Wherever v1 finds a drop within 0.3 m, v3 finds one too | v2's D2 failure |
| D1 | day staircase eligible no later than v1: 1.83 s every frame, 1.77 s at 15 Hz | v2 D1 |
| D2 | day second flight and both kerb crossings (713 s drop, 721 s rise) keep an event wherever v1 has one | v2 D2 (failed) |
| D3 | day: no more LiDAR events than v1 on sidewalk, indoors and in the parking lot (0, 0, 1) | v2 D3 |
| N1 | night: at least 8 of the 10 false drops at 384–395 s removed (every frame) | v2 N1 |
| N2 | night descending stair eligible no later than v1 (1.70 s every frame, 1.60 s at 15 Hz) | v2 N2 |
| N3 | night rises unchanged | v2 N3 |
| N4 | night: every crossing with a v1 event keeps one | v2 N4 |
| N5 | night: no new LiDAR events elsewhere | v2 N5 |
| R | both walks: 100 % of RGB events kept in every fused run; no eligibility from stale observations | v2 |
| C | v3 mean detector time at most 10 % above v1, interleaved on the same frames (desktop, one thread, every 6th frame) | v2 C |

The walk configurations are the same as v2's: `lidar_only`, `lidar_only_15hz`, `fused`, `fused_15_5_lidar15` and
`fused_15_5_lidar30`, with the RGB caches of the v1 evaluations.

**Outcome rule:**
- All 15 pass: v3 is frozen as the candidate (manifest and commit) and evaluated once on the held-out walks.
- Any fails: v3 is reported as failing and is **not** evaluated on the held-out walks.
- No parameter changes after this commit without a new, separately registered iteration.

## 4. Held-out protocol (morning walks `20261201-074027`, `20261201-075216`)

**Before freezing:** no detector, no frame browsing, no use of their poses for anything but the integrity check.

**After freezing, in this order:**
1. **Verify the manifests** independently: every file's SHA-256 against `<session>.manifest.sha256`. Expect
   0 mismatched, 0 missing and 0 unlisted. Then run the recording check (`model3_recording_check.py`).
2. **Segment tables, built before any detector runs on the sessions**, from two sources:
   - **ARKit grade profile** (a sensor reference, not truth): the camera height change over the horizontal distance
     walked, in 3 m windows while walking at ≥ 0.5 m/s.
   - **Private contact sheets:** one thumbnail every 5 s, every 1 s around transitions and slopes.
   - **Tags:** `outdoor`, `crossing`, `stairs`, `indoor` and `parking_lot` as before, plus `slope_down` / `slope_up`
     (a continuous slope with |grade| ≥ 8 % over ≥ 5 m and no step seen) and `damaged` (potholes or broken
     pavement seen).
   - **Cases:** `stairs_descent` cases where a descending stair is seen; kerb drops seen are listed as cases of kind
     `kerb_drop`.
   - The tables are committed before step 3.
3. **Run each detector once:** v1, v2 iteration 2 and v3, each on every depth frame. The RGB cache uses frozen E7 / E3,
   one GPU job per session under `scripts/resource_monitor.py`. The configurations are those of §3 plus `reference`
   and `rate_15_5`.
4. **Measures** (no accuracy or recall is claimed; there is no ground truth):

| | measure |
|---|---|
| H1 | `elevation_drop` events on `slope_down` / `slope_up` segments per detector (every frame and 15 Hz), with the ARKit grade. Each one is inspected (event frame and column profile) and judged "level change seen", "none seen" or "unclear", as my judgement |
| H2 | stairs and kerb cases: per detector, whether an eligible level-change event occurs; the first eligible time; the lead time before the descent (stairs: `descent_start`, ARKit height −0.10 m) and the LiDAR edge distance at that time |
| H3 | RGB events kept in every fused run (`rgb_kept_*`) |
| H4 | eligibility from stale observations |
| H5 | detector time, v1 / v2 / v3 interleaved on every 6th frame |
| H6 | every other level-change event per segment (per minute), each inspected and judged as in H1. New failure modes are described (e.g. potholes, damaged pavement, the steep hill) |

**Deployment qualification (decided now).** v3 qualifies as a deployment candidate only if every condition holds:
- (a) all development criteria pass;
- (b) on the held-out walks, v3 has no more "none seen" drops on slope segments than v1, and no more than v2;
- (c) every stairs / kerb case where v1 has an eligible event also has one with v3, no more than 0.2 s later;
- (d) 100 % of RGB events are kept, and no eligibility comes from stale observations;
- (e) cost is at most +10 %;
- (f) v3 has no more "none seen" events outside slopes than v1.

Qualifying means "proposed to the team", not deployed. A Swift port needs separate approval. Whatever the outcome, the
held-out results are reported with the frozen commit and v3 is not changed in response. Any further iteration needs
new held-out data.
