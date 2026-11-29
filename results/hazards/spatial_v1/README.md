# Spatial perception v1: integration-ready standalone pipeline, temporal behaviour, uncertainty

Model 3 (owner Daniel). **CPU only, no training, no GPU; the shared runtime (`ped_assist/`) is unchanged.**
Builds on v0 (`results/hazards/spatial_v0/`, whose math §1.1–1.10 still applies); this page covers what is new.
Integration proposal: ADR 0008 (revised, still Proposed). Commands, data, checksums: `run_info.json`.

**Safety.** The pipeline outputs *positive* observations (an object, where it touches the ground, how close, whether
it is in the walking path, how certain), marked "observed" or "stale". A missed detection, an expired observation or
an empty list is **never** evidence that the path is free. Every overlay prints this.

## 1. The pipeline (`models/hazards/spatial/`)

```
detections per source ─┐   (3A + 3B, or one unified model; a source may skip frames or arrive late)
frame image ───────────┼─> horizon (VP / IMU / depth / prior) ─> camera motion (phase correlation)
timestamp t ───────────┘   ─> per-source tracking: prediction, IoU match, re-link, time-based expiry
                           ─> per track: contact, distance, footprint, relevance (+ uncertainty ranges)
                           ─> temporal state: smoothed relevance + hysteresis, distance and time to contact
                           ─> duplicate merge ─> ranked hazards (observed / stale) + diagnostics
```

| file | role |
|---|---|
| `classes.py` | class name → geometric kind (upright / flat / elevated), mobile, priority weight. Covers hazards_3a, hazards_3b, environment_v1 (13) and the COCO names |
| `geometry.py` | horizon coordinates, pitch, **yaw**, ground position ↔ image (exact in the walking frame), corridor polygon |
| `observation.py` | one detection → `SpatialObservation` with contact state, distance, footprint, relevance, **distance and relevance ranges**, far edge of flat objects |
| `tracking.py` | motion compensation, alpha-beta prediction, **re-link**, time-based expiry, motion log and **late-detection alignment** |
| `temporal.py` | relevance hysteresis, **distance prediction**, time to contact (1 s window), certainty with **staleness**, score, ranking |
| `frame.py` | `new_state`, `step(state, image, detections, t)`, `merge_duplicates` |
| `overlay.py` | diagnostic overlay (developer view, separate from any user interface) |
| `synthetic.py` | synthetic 3-D street scenes with exact truth and a detector simulator (tests and evaluation only) |

## 2. New algorithms

### 2.1 Upright and flat objects (`classes.py`, `observation.py`)

An **upright** object (person, pole, bin, vehicle) touches the ground along the bottom edge of its box, row $y_2$.
A **flat** object (surface damage) *is* ground: its whole box lies on the ground plane. Both use the bottom edge for
distance and footprint, because the lateral offset $X/h_c = (u/v)/\cos\theta$ of a box edge only grows towards the
horizon (v0 §1.5). The flat object additionally gets its **far edge** $d_{\text{far}}$ from the box top $y_1$, so its
depth extent is $d_{\text{far}} - d$. A flat box whose top reaches above the horizon ($v(y_1) \le 0$) cannot be a
ground patch under that horizon: it is marked `off_ground` (wrong horizon or a top-down photo, the IndianFootpath
failure of v0 §2.3). **Elevated** classes (signal heads) only have a bearing. Unknown class names are treated as
static upright objects and marked unknown, so a new detector cannot break the pipeline.

### 2.2 Walking direction (yaw), exact (`geometry.py`)

Symbols: $\theta$ pitch, $f$ focal length (px), $(u, v)$ horizon coordinates (v0 §1.1), $h_c$ camera height.
v0 moved the corridor's apex to the walking direction's vanishing point but kept the yaw-free formulas, which is
only approximate (up to 10 % distance error at 15° yaw). Now: a ground direction at angle $\psi$ from the camera's
forward direction has its vanishing point at $u = f\tan\psi / \cos\theta$ along the horizon, so the `heading` offset
$u_h$ gives $\psi = \operatorname{atan}(u_h\cos\theta / f)$. Ground positions are computed in the camera's forward
frame $(X', Z')$ and rotated into the walking frame:
$$X = X'\cos\psi - Z'\sin\psi, \qquad Z = X'\sin\psi + Z'\cos\psi.$$
`ground_to_image` is the exact inverse ($Z_c/h_c = Z'\cos\theta + \sin\theta$, $u = fX'/(Z_c/h_c)$,
$v = f/((Z_c/h_c)\cos\theta)$). The corridor $|X| \le k$, $0 \le Z \le D$ is built in the walking frame, the part
behind the camera is cut off (Sutherland–Hodgman against $Z_c/h_c \ge 0.05$), and the rest is projected.
Unit tests reproduce synthetic projections to $10^{-6}$ px for pitch, roll and yaw.

### 2.3 Horizon uncertainty (`observation.py`)

The horizon row has a 1-σ error from its source, given as a pitch error $\sigma_\theta$: IMU or depth 0.5°,
vanishing point $0.7° + 3°(1 - c)$ with confidence $c$, prior or fixed 5° (from the v0 measurements). Since the
horizon sits $f\tan\theta$ above the image centre, a pitch error moves it by
$$\sigma_y = f\left(\tan(|\theta| + \sigma_\theta) - \tan|\theta|\right) \approx f\,\sigma_\theta / \cos^2\theta .$$
Each box is placed under the horizon moved by $-\sigma_y$, $0$, $+\sigma_y$; the spread gives `distance_range` and
`relevance_range`. Because $d \approx f/(v\cos^2\theta)$, $\;\Delta d / d \approx \sigma_y / v$: near objects (large
$v$) are certain, far ones are not. The overlay marks `r?` when the range spans both the enter (0.6) and leave (0.3)
thresholds. Roll and yaw errors are not in this interval (§4.3 shows how large they are).

### 2.4 Persistence, prediction, re-link, duplicates (`tracking.py`, `frame.py`)

- **Time-based persistence.** A confirmed track that its detector misses stays as a **stale** observation for up to
  `max_age_s` = 1 s (seconds, not frames, because the frame rate varies), with its box moved by the camera motion.
  Certainty decays as $c \leftarrow c \cdot 0.5^{\,\text{age}/0.5\,\text{s}}$; the score keeps at least half
  (v0 §1.9), so a stale hazard near the path stays ranked. Tentative tracks are dropped after one miss.
- **Prediction** (alpha-beta filter with $\alpha = 1$) for mobile classes: before matching the box moves by its
  image velocity, $\hat{\mathbf x} = \mathbf x + \mathbf v\,\Delta t$. After a match at $\mathbf z$:
  $\mathbf v \leftarrow \mathbf v + \beta(\mathbf z - \hat{\mathbf x})/\Delta t$, $\beta = 0.3$, with $\Delta t$ the
  time since the previous match (so a model running every third frame gets the right velocity).
- **Re-link** (second association stage). A track started on this frame continues a missed track of the same class
  when the centres are closer than 0.5 × the larger box diagonal and the size ratio is below 2. IoU ≥ 0.3 alone fails
  for thin objects (a 10–15 px pole with a few px of jitter) and after a few missed frames.
- **Duplicate merge.** Two hazards of the same class with IoU ≥ 0.5, or one ≥ 80 % inside the other, are one object
  (3A often leaves two boxes on a car that survive NMS at 0.7). The observed, older track keeps the identity; the other
  is listed in `duplicates`.

### 2.5 Scheduling and late results (`tracking.py`, `frame.py`)

`step` takes `{source: detections | (detections, t_det) | None}`. Each source has its own tracker, updated only when
that model ran (`None` = not scheduled), so a skipped model is not a miss. Phase correlation gives the camera's image
motion every frame; a log of its running sum $\mathbf s(t)$ moves detections computed on an earlier frame $t_d$ by
$\mathbf s(t) - \mathbf s(t_d)$ before matching. Tracks are stamped with the capture time $t_d$, so every hazard's
`age_s` is the age of its evidence and a late result expires one second after capture. The distance samples of a
late result are taken at arrival, though: phase correlation also follows the ground flow of walking forward, so the
alignment already moves the box partly along the object's approach, and stamping the sample at capture time counted
that twice (synthetic, 100 ms latency: distance error 4.3 % vs 3.2 %). With a gyroscope measuring rotation only,
capture-time samples would be right.

### 2.6 Distance prediction and time to contact (`temporal.py`)

With $q = 1/d$ and a least-squares line through the $(t, q)$ samples of the last second, $q(t) \approx \bar q +
\dot q\,(t - \bar t)$ ($\bar t$: mean time of the window, $\bar q$: fitted value there). At constant speed the
distance is linear in time, so with $\bar d = 1/\bar q$ and $\bar\tau = \bar q/\dot q$:
$$d(t) = \bar d\left(1 - \frac{t - \bar t}{\bar\tau}\right), \qquad \tau(t) = \bar\tau - (t - \bar t).$$
$d(t)$ smooths jitter and **predicts the distance while the object is missed**; $\tau$ is Lee's time to contact,
in seconds although $d$ has no metric scale. The window grew from 10 frames to 1 s after a synthetic ablation
(four scenes without head scanning): time-to-contact error 33 % → 12 %, stale distance error 6 % → 3 %.

## 3. Evaluation design

| set | what it gives | truth |
|---|---|---|
| **Synthetic scenes** (`spatial_scenes.py`, 5 × 3 seeds × 8 s) | walking forward, moving people / bicycle / cars, objects entering and leaving the corridor, head scanning, pitch change; simulated detector: box jitter 3 %, 15 % misses in bursts (mean run 2.5 frames), 0.05 false positives per frame | exact (projection of 3-D boxes) |
| **Real-detector sequences** (`spatial_sequences.py`, 7 WalkScapes **val** photos × 6 s) | real 3A + 3B jitter, misses, class flips and false positives under walking rotation (gait sway, look-down 6°, head turns ±8°) | objects of frame 0 mapped by the exact homography; no forward motion, no moving objects |
| **Sensitivity grid** (`spatial_sensitivity.py`) | 394 poles and damage patches observed with a known horizon error | exact |

An object-frame is one object in one frame. "Continuity during misses" = share of in-corridor object-frames still
reported on frames where the detector missed the object. False / missed in-path compare the decision with the truth:
truly outside the margin vs truly inside the corridor. "Excess flips" = in-path decision changes per reported object
and minute, minus the true changes. No held-out test split was used.

## 4. Results (measured)

### 4.1 Synthetic temporal behaviour (`temporal_metrics.json`; 7,008 in-corridor object-frames per configuration)

| configuration | cont. found % | cont. **missed** % | false in-path % | missed in-path % | excess flips /min | ID switches | tracks / object | stale drift % | first report s | dist. err % obs / stale | band agree % | TTC err % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v0 behaviour | 98 | **0** | 10.2 | 14.6 | 20.9 | 63 | 1.58 | – | 0.09 | 2.5 / – | 96 | 15 |
| **v1** | 98 | **97** | 10.1 | 13.3 | 16.5 | **20** | **1.19** | 3 | 0.10 | 2.4 / 5.7 | 95 | 17 |
| v1, no prediction | 98 | 96 | 9.6 | 13.4 | 15.5 | 22 | 1.20 | 2 | 0.10 | 2.4 / 5.6 | 95 | 17 |
| v1, no motion compensation | 96 | 95 | 11.6 | 12.1 | 13.9 | 191 | 1.90 | 49 | 0.18 | 2.4 / 6.6 | 94 | 17 |
| v1, perfect detector | 98 | – | 10.3 | 13.3 | 16.2 | 18 | 1.17 | – | 0.08 | 2.0 / – | 96 | 13 |
| v0, 30 % misses | 97 | 0 | 10.2 | 14.4 | 25.6 | 91 | 1.84 | – | 0.11 | 2.6 / – | 96 | 15 |
| v1, 30 % misses | 98 | 96 | 10.3 | 13.4 | 16.6 | 19 | 1.18 | 1 | 0.12 | 2.5 / 4.5 | 95 | 18 |
| v1, 6 % box jitter | 98 | 97 | 10.2 | 13.3 | 17.1 | 31 | 1.25 | 4 | 0.10 | 3.0 / 6.8 | 95 | 21 |
| horizon fixed at t = 0 | 98 | 97 | 10.9 | 20.4 | 22.7 | 20 | 1.19 | 3 | 0.10 | 7.0 / 13.2 | 85 | 40 |
| horizon from vanishing point | 98 | 97 | 10.5 | 14.2 | 19.9 | 20 | 1.19 | 3 | 0.10 | 4.3 / 8.4 | 92 | 26 |
| **IMU with walking direction** | 98 | 97 | **3.9** | **0.0** | **0.8** | 20 | 1.19 | 3 | 0.10 | 2.0 / 4.1 | 96 | 13 |
| 3A every frame, 3B every 3rd | 97 | 92 | 10.2 | 13.6 | 16.4 | 19 | 1.18 | 4 | 0.18 | 2.6 / 6.2 | 95 | 18 |
| results 100 ms late, aligned | 98 | 89 | 10.9 | 13.3 | 17.3 | 22 | 1.20 | 7 | 0.20 | 3.2 / 6.9 | 94 | 20 |
| results 100 ms late, not aligned | 98 | 88 | 12.2 | 13.0 | 21.6 | **164** | 1.67 | **51** | 0.23 | 6.6 / 11.5 | 90 | 35 |

Unless named, the horizon is an "IMU" (true pitch and roll + 0.5° noise) that does **not** know the walking direction.

- **Persistence**: during detector misses v0 reports nothing (0 %); v1 keeps 96–97 % of in-corridor objects, as stale
  observations, at 30 % misses too. Ghost hazards from one-frame false positives: 0 (three hits are needed).
- **Tracking consistency**: identity switches 63 → 20 (re-link and persistence), stale boxes drift off the object in
  3 % of stale frames. Motion compensation is essential (191 switches without it), and so is aligning late results
  (22 switches when aligned; 164 switches and 51 % drift when 100 ms results are used as if current).
- **In-path errors come from two known causes**, both visible per scene: the **unknown walking direction** during
  head scanning (scan scene: 28 % false, 52 % missed; 0 % and 0 % when the IMU knows the heading) and **long objects**
  (street scene: railing along the curb and parked cars, 15.7 % false in-path with any horizon). Approach, crossing
  and look-down scenes: ≤ 0.2 % false, 0 % missed.
- A fixed horizon (calibrated once) misses 20 % of in-path frames and doubles the distance error when the user looks
  down; the vanishing point follows the pitch (band agreement 92 %) but is worse than an IMU.
- Time to contact for approaching objects in the corridor: median error 17 % (13 % with heading), from 33 % with the
  10-frame window.

### 4.2 Real detector sequences (`sequence_metrics.json`; 7 sequences, 2,461 in-path object-frames, means over sequences)

| configuration | cont. found % | cont. **missed** % | false in-path % | missed in-path % | excess flips /min | ID switches | tracks / object | stale share % | spatial ms mean / p95 |
|---|---|---|---|---|---|---|---|---|---|
| v0 behaviour | 96.5 | **0** | 0 | 0 | 0 | 84 | 2.68 | 0 | 2.4 / 3.0 |
| **v1** (IMU with walking direction) | 97.3 | **88.7** | 0 | 0 | 0 | **44** | **1.79** | 43.9 | 3.1 / 4.1 |
| v1 without duplicate merge | 98.3 | 88.7 | 0 | 0 | 0 | 48 | 1.79 | 44.9 | 3.1 / 4.1 |
| v1, 3B every third frame | 97.3 | 88.7 | 0 | 0 | 0 | 44 | 1.79 | 43.8 | 3.2 / 4.1 |
| v1, walking direction unknown | 97.3 | 88.7 | **38.6** | 10.8 | 48.1 | 44 | 1.79 | 43.9 | 3.2 / 4.1 |
| v1, vanishing point + ground region (RGB only) | 97.3 | 88.7 | 39.7 | 14.7 | 67.5 | 44 | 1.79 | 43.9 | 13.8 / 16.7 |
| as above, VP every 3rd frame, no ground region | 97.3 | 88.7 | 37.3 | 15.7 | 70.9 | 44 | 1.79 | 43.9 | 5.4 / 11.3 |

- With real 3A detections, persistence keeps 89 % of in-path objects through the detector's misses (v0: 0 %), and
  identity switches halve (84 → 44). Duplicate merging removes 0.41 duplicate hazards per frame.
- **Stale share 44 %:** real 3A flickers on far and low-confidence objects, so many reported hazards are stale; on
  average 1.6 hazards are reported per detection. This is persistence working, but the alert logic must not announce a
  stale observation as new (ADR 0008).
- **Class flips** fragment tracks: 4.4 % of object-frames get a different class from 3A than in frame 0, mostly
  bollard ↔ cone_barrel (173) and vehicle → person (62). The shared tracker matches only within a class.
- The walking direction dominates again: with head turns of ±8°, an unknown heading gives 39 % false in-path decisions;
  the vanishing point adds little on top (40 %). With the true heading: 0 %.
- 3B fired 0–0.1 times per frame on these WalkScapes scenes (no damage labels exist there); only one sequence
  produced confirmed damage hazards (0.18 per frame), so these sequences say little about surface damage.

### 4.3 Sensitivity to orientation and focal errors (`sensitivity.json`; 394 objects within 10 camera heights)

| error | distance error (median) | distance off by > 20 % | false in-path | missed in-path | distance range covers the truth |
|---|---|---|---|---|---|
| pitch 0.25° / 0.5° | 2.3 % / 4.6 % | 0 % | 0 | 0 | 100 % / 100 % |
| pitch 1° / 2° / 4° / 8° | 9.7 % / 18 % / 41 % / 101 % | 3 % / 48 % / 93 % / 100 % | 0 / 0 / 3.7 % / 16 % | 0 / 0 / 6.4 % / 21 % | 0 % |
| roll 1° / 2° / 4° / 8° | 1.8 % / 3.5 % / 6.7 % / 14 % | 0 / 0 / 0 / 30 % | 0 | 0 | 94 / 67 / 35 / 17 % |
| unknown yaw 2° / 5° / 10° / 20° | 0.7 % / 1.7 % / 3.6 % / 7.7 % | 0 / 0 / 0 / 4 % | 1.9 / 16 / 41 / 44 % | 3.6 / 20 / 52 / 83 % | 97 / 81 / 62 / 37 % |
| focal × 0.8 / 0.9 / 1.1 / 1.2 | 24 % / 11 % / 10 % / 19 % | 100 / 0 / 3 / 36 % | 0 | 0 | 0–5 % |

- **Distance depends on pitch and focal length; path relevance does not** (up to 2° pitch, 8° roll, ±20 % focal:
  no wrong in-path decision). The corridor's slope $k\cos\theta$ does not contain $f$, and both the corridor and the
  footprint move together with the horizon.
- **Path relevance depends on the walking direction**: 5° of unknown yaw already gives 16 % false and 20 % missed
  in-path decisions. This is the single most important input to add (IMU heading or a walking-direction filter).
- The reported ranges cover the truth for horizon errors up to their 1-σ (0.5° for an IMU) and not beyond: they are a
  one-sigma interval, not a bound. Roll and yaw are not part of them.

### 4.4 CPU latency (one core, AMD Ryzen 9 9950X3D)

| configuration | frame | mean | p95 |
|---|---|---|---|
| full RGB pipeline: VP horizon every frame, tracking, geometry with ranges, ground region | 540 × 960 | 13.8 ms (horizon 6.9, tracking 1.5, geometry 1.8, ground 3.5) | 16.7 ms |
| VP every 3rd frame, no ground region | 540 × 960 | 5.4 ms | 11.3 ms (frames with the VP) |
| external (IMU) horizon, no ground region | 540 × 960 | 3.1 ms | 4.1 ms |
| external horizon, synthetic scenes | 640 × 360 | 1.4 ms | 2.2 ms |

Geometry costs 1.8 ms for 5–16 hazards because each box is placed three times (uncertainty ranges). The detectors
take about 11 ms per frame each on 4 threads of this CPU; an edge CPU is several times slower.

### 4.5 Qualitative observations (from the videos and stills; not measured)

- Stale boxes (dashed) follow the scene during head turns and disappear about a second after an object leaves the view.
- With the vanishing-point horizon, the corridor swings with every head turn; the true horizon (green) and the
  estimate (magenta) stay close, so the swing is yaw, not horizon error.
- A bollard flickering between bollard and cone_barrel shows as two labels on one object (one of them stale).
- The non-ground blobs often outline people's legs and car bodies, and also paint (as in v0).

## 5. Figures (`figures/`) and videos

`real_walk_045.jpg`, `real_walk_090.jpg`: real 3A + 3B on `poland_3_000143` (vanishing-point horizon magenta, truth
green, ground region tinted, priority panel and latency at the top). `synthetic_crossing_*.jpg`: people, a bicycle and
a dog crossing, with stale observations during simulated misses; white lines are the true footprints.
`synthetic_street_120.jpg`: the railing and parked cars (long-object limitation). `synthetic_scan_120.jpg`: head
scanning with a known walking direction. Box colours: red in path, orange in the margin, grey outside; dashed = stale;
filled contact point = visible. The MP4 videos are in `artifacts/hazards/spatial_v1/` (not committed, `run_info.json`).

## 6. Limitations

1. All v0 limitations hold (flat ground, assumed focal length, horizon from lines, box footprint, ground region).
2. **Walking direction**: without an IMU heading the corridor follows the camera; this is the largest error source
   measured (§4.1–4.3).
3. **Long objects** (railings along the path, parked cars, walls) get a box whose bottom spans the corridor: 15.7 %
   false in-path decisions in the street scene, with a perfect detector and the true horizon.
4. **Class-gated tracking** fragments tracks when the detector alternates between similar classes (4.4 % of real
   object-frames). Persistence then shows the object twice (old class stale, new class observed).
5. Re-entry: an object that leaves the view for more than a second gets a new identity (look-down scene: 1.5 tracks
   per object).
6. The synthetic detector has no occlusion between objects and no class confusion; the real sequences have no
   forward motion and no moving objects. No real walking video with an IMU log exists yet.
7. Stale observations are positions predicted from the past; their distance error is about twice the observed one.
8. Thresholds (1 s expiry, 0.5 s half-life, re-link 0.5 diagonal, merge IoU 0.5) were set once and checked on these
   evaluations, not tuned.

## 7. Integration

See ADR 0008 (revised): inputs and outputs, what is reused, the minimal shared changes (a `t` per detection batch, an
optional heading and IMU pitch / roll, the tracker extensions), stale handling and the alert-manager rules.
Nothing is integrated before team agreement.
