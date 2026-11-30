# Spatial perception v2: robustness and iPhone readiness

Model 3 (owner Daniel). **CPU only; the shared runtime, scheduler, alert manager and Models 1 / 2 are unchanged.**
Builds on v1 (`results/hazards/spatial_v1/`, preserved and still reproduced exactly by the same commands). Integration
proposal: ADR 0008, "Revision 2". Capture requirements: `docs/datasets/IPHONE_SPATIAL_CAPTURE.md`.

**Kinds of evidence in this report** (never mixed in one number):

| label | what it is | truth |
|---|---|---|
| **[synthetic]** | rendered 3-D street scenes, simulated detector and phone sensors (`synthetic.py`, `spatial_scenes.py`) | exact |
| **[animated photos]** | 7 WalkScapes val photos animated by a camera rotation, real Model 3A / 3B detections on every frame | frame-0 detections mapped by the exact homography |
| **[real images, static]** | 224 WalkScapes val photos with pixel labels, cached Model 3A detections | labels |
| **[real video]** | none exists yet; specified in the capture document | – |

## 1. What changed

| limitation (v1) | change | file |
|---|---|---|
| walking direction unknown: corridor follows the phone | walking direction from visual-inertial displacement, held while standing, separate from device yaw; explicit uncertainty `Horizon.heading_sd`; relevance ranges over it; path state in / out / uncertain | `walking.py`, `observation.py`, `temporal.py` |
| horizon from images or a noisy "IMU" stand-in | horizon from the gravity vector, $\mathbf l = K^{-\top}\mathbf g$ | `walking.py` |
| long objects counted in the path | ground-contact profile footprint from the ground region, with a consistency fallback to the box | `observation.py` |
| class flips split tracks | association within class groups + confidence-weighted class vote | `classes.py`, `frame.py` |
| one "stale" status | observed / persisted / predicted, and an `expired` list | `frame.py`, `tracking.py` |
| alert rules only described | reference announcement rule evaluated offline | `experiments/spatial_robustness.py` |

## 2. Algorithms

### 2.1 Walking direction versus device orientation (`walking.py`)

Symbols: $\psi_c$ camera yaw, $\psi_w$ walking direction, both in one gravity-aligned world frame (radians, from the
forward axis towards the right); $\psi = \psi_w - \psi_c$ is what the corridor needs (v1 §2.2). $\mathbf p(t)$ is the
camera's horizontal position from visual-inertial odometry (VIO, ARKit world tracking).

- **Walking:** over the last $T = 1$ s, the displacement $\Delta\mathbf p = (\Delta x, \Delta z)$ gives the chord
  direction $\operatorname{atan2}(\Delta x, \Delta z)$, valid while $|\Delta\mathbf p|/T \ge 0.3$ m/s. Position noise
  $\sigma_p$ gives $\sigma_\psi \approx \sqrt2\,\sigma_p / |\Delta\mathbf p|$. In a turn at rate $\omega$ the chord lags
  the current direction by $\omega T/2$; $\omega$ is estimated from chords 0.3 s apart (smoothed), the lag is added
  back, and half of that correction is added to $\sigma_\psi$.
- **Stationary:** below 0.3 m/s the last $\psi_w$ is held **in the world frame** for 10 s, its $\sigma$ growing by
  1°/s, so turning the phone while standing still turns the corridor correctly in the image.
- **Never walked (VIO present):** $\psi_w$ is not observable; $\sigma = 45°$, so nearly every decision becomes uncertain.
- **Gyroscope only:** $\psi_w \approx$ circular mean of $\psi_c$ over 3 s, $\sigma$ = circular spread
  $\sqrt{-2\ln R}$ ($R$: mean resultant length). Assumes the phone points, on average, where the user walks.
- **Nothing:** $\psi = 0$, $\sigma = 25°$. A compass heading is never used as $\psi_w$: it only measures $\psi_c$.

The relevance range over $[\psi - \sigma, \psi + \sigma]$ is lowest at an end and highest where the corridor points
straight at the object (its bearing $\beta = \operatorname{atan2}(X', Z')$ clipped to the interval), so three
placements cover it. The hysteresis decision is reported as **in** only if the low end of the range stays above the
leave threshold (0.3), **out** only if the high end stays below the enter threshold (0.6), otherwise **uncertain**.

### 2.2 Horizon from gravity

The ground is perpendicular to gravity. With $\mathbf g$ the unit gravity vector in camera coordinates (x right,
y down, z forward) and $K$ the intrinsics, the horizon is the vanishing line of planes with normal $\mathbf g$,
$\mathbf l = K^{-\top}\mathbf g$: the same formula as the depth plane (v0 §1.10).

### 2.3 Ground-contact profile (`observation.contact_profile`)

The box footprint uses the box's bottom corners. For a long object seen at an angle, the inner box edge comes from
its far end and the bottom row pulls it inwards. The profile uses the ground region instead (v0 §1.7, 160 px wide).
In each mask column inside the box, the lowest pixel that is not walkable-looking is where the object meets the ground
in that column. Each such point $(x_j, y_j)$ gets its own lateral offset $X_j$; the footprint is
$[\min_j X_j, \max_j X_j]$. Safety rules:
- The profile can only move the footprint outwards (higher rows have larger $|X|$), and the box value stays the
  upper end of the relevance range.
- The box bottom is the object's lowest point, so the profile must reach within 25 % of the box height of it in some
  column, and the box must be at least 6 mask pixels in each direction. Otherwise the mask has not resolved the object
  (small far objects are closed into the ground; ground-coloured objects), and the box is used.
- Only upright objects. These two parameters were chosen on the synthetic long-object scenes, and the real-image check
  (§3.4) was not used to choose them.

### 2.4 Class groups and voting (`classes.py`, `frame.py`)

Detections are associated with tracks by class group: bollard / cone_barrel (3A flips between them on 4.4 % of real
object-frames), and the COCO car / truck / bus, bicycle / motorcycle. A person is never grouped with a vehicle or a
two-wheeler. Each track keeps its last 15 detections' classes; the reported class maximises the summed confidence
$\sum_i c_i [\text{class}_i = k]$, and `class_share` is the winner's share.

### 2.5 Statuses

`observed`: the last run of its model detected it. `persisted`: missed since, a static class; the box moves only with
the camera. `predicted`: missed since, a mobile class; the box also moves with the object's own image velocity.
`expired`: the evidence is older than `max_age_s` (1 s); the track leaves the hazard list and appears once in
`result["expired"]`. Expiry means "too old to use", never "gone".

## 3. Results

### 3.1 Walking direction [synthetic] (`robustness.json` → `walking`; 4 scenes × 3 seeds, simulated detector with 15 % misses)

Horizon from simulated gravity (0.5° noise); VIO position noise 2 cm, gyroscope drift 0.05°/s. "In wrong" = share of
decisions reported **in** whose object is truly outside the margin; "out wrong" = share of **out** decisions whose
object is truly in the corridor; "uncertain" = share of reported object-frames.

| walking-direction source | scene | heading error median / p95 | in wrong | out wrong | uncertain |
|---|---|---|---|---|---|
| truth | all four | 0° | 0 % | 1.0 % | 0.3 % |
| **VIO** | walking straight | 1.4° / 4.1° | 0 % | 0 % | 12.7 % |
| **VIO** | scanning ±20° while walking | 1.5° / 5.2° | 0 % | 0 % | 12.4 % |
| **VIO** | 90° turn | 1.8° / 8.2° | 1.0 % | 0 % | 26.3 % |
| **VIO** | standing, scanning ±35°, then walking | 3.9° / 24.7° | 0.1 % | 2.7 % | 58.9 % |
| gyroscope mean | scanning / turn / standing | 2.6° / 9.9° / 10.2° (median) | 7.0 / 9.1 / 30.1 % | 12.7 / 8.7 / 32.3 % | 67 / 34 / 52 % |
| none (σ = 25°) | all four | – | 0 % | 31.8 % | 87.3 % |
| none, phase-2 assumption (σ = 0) | all four | – | 11.3 % | 22.0 % | 2.3 % |

- With VIO, a decision reported as in or out is almost never wrong while walking straight, scanning or turning
  (≤ 1 % in wrong, 0 % out wrong). Without the turn-lag correction the turn scene had 13 % false in-path decisions
  (1-seed check); with it, 2.8 %.
- Standing still before walking is not observable: most decisions become **uncertain** (59 %) instead of wrong, which
  is the intended graceful degradation. With the phase-2 assumption (heading 0, taken as exact) the same scene gives
  21 % wrong "in" decisions.
- The gyroscope mean (no VIO) lags in turns and is fooled by slow scanning; it is worse than reporting uncertainty.
- Without any orientation information, σ = 25° makes 87 % of decisions uncertain; the remaining "out" decisions are
  wrong 32 % of the time when the true direction is outside the interval (scanning beyond ±25°).

### 3.2 Long objects (`long_objects.json`)

| evaluation | representation | false in-path | missed in-path |
|---|---|---|---|
| [synthetic] static, 290 objects (railing, parked cars, barrier and car across the path) | box | 25.4 % | 0 % |
| | **profile** | **2.9 %** | **0 %** |
| | class width (outer corner + width prior) | 3.5 % | **70.1 %** (96.5 % of vehicles / barriers across the path) |
| [synthetic] temporal, street scene (railing along the kerb, parked cars) | box / profile | 15.7 % / 8.2 % | 0.3 % / 0.3 % |
| [synthetic] temporal, across scene (barrier and car across the path, railing beside) | box / profile | 45.1 % / 5.2 % | 0 % / 0 % |
| [real images, static] WalkScapes val, 784 3A objects, truth from labels | box / profile | 0.44 % / 0.44 % | 0 % / 0 % |

- The profile removes most long-object false in-path decisions without losing objects that truly cross the path.
- On real photos the problem is rare (0.44 %: WalkScapes is shot along walkways), and the profile changes no
  decision; its mean relevance error is slightly higher (0.023 vs 0.021). So the real-image check shows it is safe there,
  not that it helps there.
- A width prior is unsafe: it assumes the object runs along the path, and misses barriers and cars across it.
- Cost: the profile needs the ground region (1.0–1.4 ms on 640 × 360, 3.5 ms on 540 × 960).

### 3.3 Class instability

[synthetic] approach and crossing scenes, bollard ↔ cone_barrel flipped on 30 % of detections, person ↔ two_wheeler
on 10 % (`robustness.json` → `classes`):

| | identity switches | tracks per object | reported class correct | tracks that followed two objects |
|---|---|---|---|---|
| class-gated (v1) | 343 | 1.33 | 95.7 % | 9.6 % |
| **groups and votes** | **23** | **1.19** | **98.1 %** | 10.9 % |

[animated photos] 7 sequences, same metric for both rows (frame-0 truth objects of one class group merged when they
overlap, matching within class groups) (`sequence_metrics.json`):

| | identity switches | duplicates per frame | continuity during misses |
|---|---|---|---|
| class-gated (v1) | 123 | 0.76 | 89.4 % |
| **groups and votes** | **80** | **0.52** | 88.6 % |

The remaining real switches are mostly a track lost and replaced after long misses (38), and neighbouring objects of
the same class competing for one frame-0 truth box (tracks that do not overlap); bollard / cone flips now cause 4.
Grouping adds a little wrong association (9.6 → 10.9 % of tracks follow two objects, synthetic).

### 3.4 Persistence duration [synthetic] (`robustness.json` → `persistence`; 5 scenes × 3 seeds)

| misses | max age | continuity during misses | ID switches | tracks / object | persisted drift | predicted drift | stale wrongly in path | tail after leaving view |
|---|---|---|---|---|---|---|---|---|
| 15 % | 0.25 s | 94.2 % | 49 | 1.45 | 1.6 % | 0.2 % | 9.0 % | 0.22 s |
| 15 % | 0.5 s | 96.8 % | 28 | 1.26 | 1.9 % | 1.0 % | 8.9 % | 0.48 s |
| 15 % | **1 s** | 96.8 % | **20** | 1.19 | 3.2 % | 1.0 % | 9.0 % | 0.90 s |
| 15 % | 2 s | 96.8 % | 27 | 1.18 | 9.0 % | 1.0 % | 13.1 % | 1.64 s |
| 15 % | 3 s | 96.8 % | 25 | 1.18 | 10.6 % | 1.0 % | 17.6 % | 2.29 s |
| 30 % | 0.25 s | 91.3 % | 86 | 1.80 | 0.5 % | 0.1 % | 9.9 % | 0.20 s |
| 30 % | **1 s** | 96.3 % | **19** | 1.18 | 1.6 % | 0 % | 9.5 % | 0.87 s |
| 30 % | 3 s | 96.9 % | 24 | 1.17 | 5.8 % | 0 % | 17.1 % | 2.27 s |

[animated photos]: 0.5 s → continuity 81.6 %, 31.6 % of hazards stale; 1 s → 88.6 %, 42.2 %; 2 s → 88.6 %, 48.8 %
and more identity switches (90 vs 80). **1 s stays the default.** A shorter age loses continuity and fragments tracks;
a longer one keeps more boxes that no longer cover the object and more stale hazards wrongly in the path. Predicted
boxes (mobile classes) drift less than persisted ones.

### 3.5 Announcement gating [synthetic] (`robustness.json` → `alerts`; offline reference rule, the alert manager is unchanged)

Five scenes × 3 seeds (2 minutes), class flips on; 45 objects are truly in the corridor at some time.

| misses | rule | announcements / min | from stale | truly outside the margin | in-path objects never announced | mean delay |
|---|---|---|---|---|---|---|
| 15 % | naive: whenever a track enters the path | 38.0 | 9 | 7 | 0 | 0.04 s |
| 15 % | **gated**: observed, confirmed, path in, once per track, 4 s cooldown per group and side | 36.0 | **0** | **3** | 0 | 0.29 s |
| 30 % | naive | 39.5 | 12 | 8 | 0 | 0.04 s |
| 30 % | **gated** | 37.0 | **0** | **3** | 0 | 0.27 s |

Repeats (7.5–8.5 per minute) are almost all in the look-down scene: objects leave the view for about 3.4 s while the
user walks about 4 m closer, and return as new tracks. A re-identification by image position was tried and gave no
improvement (the boxes have changed too much), so it was removed. Recognising the same object after a long absence needs
world positions (VIO plus depth or the ground plane); this is left for the real recordings.

### 3.6 CPU latency (one core)

[animated photos] 540 × 960, external horizon, ground region and contact profile, class voting: mean 7.0 ms, p95
8.5 ms (v1 without the ground region: 3.1 / 4.1 ms). [synthetic] 640 × 360 with the ground region: 2.5–3.0 ms mean.
The walking-direction estimator and the extra relevance placements cost well under 1 ms.

## 4. Limitations

1. **No real walking video yet.** Every temporal number is synthetic or comes from animated photos; real VIO noise,
   gait sway of the body (not only the phone), real motion blur and rolling shutter are untested.
2. The straight corridor along the current walking direction ignores curvature: in a turn, the future path bends
   away from it (the truth here uses the same straight-line definition).
3. VIO can lose tracking (low texture, fast motion, darkness). Then the estimator falls back to the gyroscope mean
   (worse) or to unknown; ARKit's tracking state must be passed with the pose.
4. The contact profile depends on the appearance-based ground region: shadows, paint and surface changes can move
   contacts, and its two parameters were set on synthetic scenes.
5. Grouped classes may associate two nearby posts with one track; ungrouped confusions (person / two-wheeler) still
   split tracks.
6. Objects that return after more than a second get a new identity (and, under the gated rule, a new announcement).
7. The principal point is assumed at the image centre; iPhone intrinsics give the real one (to be checked).

## 5. Reproduce

`run_info.json` (commands, data, weights checksums). Tests: `python -m pytest -q tests/models` (`test_spatial.py`,
`test_spatial_pipeline.py`, `test_spatial_robustness.py`: 51 tests).
