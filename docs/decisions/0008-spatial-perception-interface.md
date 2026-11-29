# 0008: Spatial perception interface with the shared runtime

**Status:** Proposed (2026-11-29, Daniel; revised after the v1 prototype, and again after the phase 3 robustness work,
see "Revision 2" at the end). Needs team agreement. Nothing in `ped_assist/` has been changed.

## Context

The runtime's spatial step is `ped_assist/geometry/image_zones.py`: left / ahead / right by image thirds,
proximity $h/H$, and "in corridor" when the box centre is in the middle third and its bottom in the lower half.
It ignores perspective, camera pitch, roll and yaw, the contact point's visibility, time and missed detections.

The Model 3 prototype (`models/hazards/spatial/`) is a standalone pipeline: detections in, ranked spatial hazard
observations out. Evidence: `results/hazards/spatial_v0/` and `results/hazards/spatial_v1/`. In short:
- persistence keeps 97 % (synthetic) / 89 % (real 3A) of in-path objects reported while the detector misses them
  (current runtime behaviour: 0 %); identity switches fall 63 → 20 (synthetic) and 84 → 44 (real);
- path relevance is insensitive to pitch (≤ 2°), roll (≤ 8°) and focal errors (±20 %), but 5° of **unknown walking
  direction** gives 16–20 % wrong in-path decisions; with the walking direction known, false in-path decisions fall
  to 0 % except for long objects (railings, parked cars);
- 1.5–3 ms per frame on one desktop core with an external (IMU) horizon, 14 ms with the RGB-only horizon and the
  ground region.

## Proposal

### 1. Inputs

| input | type | source | required |
|---|---|---|---|
| frame image | BGR `ndarray` | `Frame.image` | yes (camera motion; RGB horizon) |
| frame time `t` | float, s | `Frame.t` | yes |
| detections per environmental source | `{source: list[Detection] \| (list[Detection], t_det) \| None}` | Model 3A and 3B, or the unified model; `None` = not scheduled on this frame; `t_det` = capture time of a late result | yes |
| horizon | `Horizon(y, roll, conf, source, heading)` | IMU gravity and heading (preferred), depth plane, or the image (vanishing point) | optional: falls back to the image |
| intrinsics | `focal_ratio` per device | config | yes (default 0.75) |

Only class names are used (`classes.py` maps each to upright / flat / elevated, mobile, weight), so 3A + 3B, the
unified 13-class detector and the COCO baseline all work without code changes; unknown names are handled as static
upright objects and marked unknown.

### 2. Outputs

`spatial.step(state, image, detections, t)` returns, per frame:

| field | meaning |
|---|---|
| `horizon` | `Horizon` used, with its source and confidence |
| `corridor` | corridor polygon (debug overlay) |
| `hazards` | ranked list; per item: `source`, `track` (shared `Track`), `box`, `status` observed / stale, `age_s` (time since the evidence was captured), `obs` (`SpatialObservation`: class, kind, contact, distance and its range, far edge for flat objects, footprint, relevance and its range, side, band), `state` (smoothed relevance, `in_path` with hysteresis, predicted distance, time to contact), `certainty`, `score` |
| `duplicates` | hazards merged into another one (never announced) |
| `tracks`, `shift` | diagnostics |

Per track, the same state is kept in `Track.meta["spatial"]` (no contract change, option A). Option B, later:
`SpatialObservation` and `Horizon` move to `ped_assist/contracts/` once stable.

### 3. Reused without change

`Detection`, `Track` (with `meta`), `Frame`, `IoUTracker` (constructed with its existing parameters),
`perception/detectors.py`, `alerts/phrases.py` and the banned-word test. The spatial module owns one `IoUTracker`
per environmental source; Models 1 and 2 keep the runtime's tracker untouched.

### 4. Minimal shared changes (each needs agreement)

1. **Call site** (`pipeline.py`): after the environmental detectors, `result, ms = spatial.step(state, fr.image,
   {"3a": dets_a, "3b": dets_b_or_None}, fr.t)`; Model 3 owns `spatial`. Alerts read `result["hazards"]`.
2. **Timestamps** (ADR 0004 / 0006 open item): the scheduler passes `(detections, t_det)` when a result belongs to an
   earlier frame. No contract change is needed for this; a `t` field on a detection batch would make it explicit.
3. **Walking direction and IMU** (the largest measured gain): an optional `Frame.imu = (pitch, roll, heading)` or a
   side channel, turned into `Horizon(source="imu")`. This is a `Frame` contract change.
4. **Config** `configs/runtime/*.yaml`, section `spatial:` (`enabled`, `focal_ratio`, corridor half-width and margin
   in camera heights, bands, horizon source and period, `max_age_s`).
5. **Alert rules** behind `spatial.enabled` (§7), keeping the image-zone baseline as the reference.
6. **Phrases** (separate agreement): candidates "Obstacle ahead", "Obstacle close ahead", "Obstacle to your left" /
   "right", "Surface damage ahead". None implies a free path; all pass the banned-word check.

The tracker additions (time-based expiry, prediction, re-link, motion shift) stay inside the spatial module. They can
move into `IoUTracker` later if Models 1 and 2 want them.

### 5. Timestamps and frame synchronisation

- Each source has its own tracker, updated only on frames where that model ran: a model skipped by the scheduler is
  not a miss. Ages are in seconds (`age_s`), never frames, because the frame rate and schedule vary.
- Tracks are stamped with the capture time `t_det` of their evidence, so a 100 ms-late result is 0.1 s old and
  expires one second after capture.
- Late boxes are moved into the current frame by the camera's image motion since `t_det` (phase correlation, logged
  for 3 s). Measured with 100 ms latency: 22 identity switches when aligned, 164 when used as if current.
- With an IMU gyroscope, the alignment should use the measured rotation instead of phase correlation; phase
  correlation also picks up the ground flow of walking forward (see `temporal.update_track`).

### 6. Adaptive scheduling

The spatial step runs every frame and costs little, so it never needs to be scheduled away. Model 3B can run less often:
with 3B on every third frame the synthetic continuity during misses stays at 92 % and the first report of new damage
takes longer (mean first-report delay over all objects 0.18 s instead of 0.10 s). The vanishing-point horizon can run every third frame (5.4 ms mean instead of 13.8 ms);
with an IMU it is not needed.

### 7. Stale observations and the alert manager

- Announce a hazard only when it is **observed** (fresh), confirmed (3 hits), `in_path` with hysteresis, and not a
  duplicate. Dedup key `hazard:<source>:<track id>`, plus a per-class / side cooldown like the vehicle rule.
- **Never announce on a stale observation, and never announce an expiry.** A stale hazard keeps its rank, so a
  higher-priority message is not displaced by a new low-priority one, but it produces no speech.
- "Previously detected person moved left / right" only from an **observed** position outside the path, never because a
  track went stale or expired.
- Not spoken: `above_horizon`, `off_ground` and `elevated` contacts, non-ground blobs, and relevance whose uncertainty
  range spans the thresholds (`r?`), until it resolves.
- Distances are in camera heights; bands (near / mid / far) may select phrases ("close"), never metres from RGB alone.
- Vehicle direction alerts stay as they are.

### 8. Optional depth

`depth_plane.py` fits the ground plane to a metric depth map (RANSAC + SVD). It gives `Horizon(source="depth")` and
the camera height $h_c$ in metres, so distances become metric: $d_{\text{m}} = d \cdot h_c$. The interface stays the
same; only then could a phrase state a distance in metres (separate agreement).

## Consequences

- Determinism: no random sampling except the depth RANSAC, which uses a fixed seed; ties are broken by source and
  track id.
- Absence of observations is never evidence of a free path; expiry only means the evidence is too old.
- Known failures (unknown walking direction, long objects, class flips between similar classes, top-down views,
  re-entry after more than a second) are listed in `results/hazards/spatial_v1/README.md` §6.

## Revision 2 (phase 3: robustness and iPhone readiness)

Evidence: `results/hazards/spatial_v2/README.md`; capture requirements: `docs/datasets/IPHONE_SPATIAL_CAPTURE.md`.
All numbers below are synthetic or from animated still photos unless marked; there is still no real walking video.

1. **Walking direction is a separate input from device orientation.** §1's IMU input becomes:
   gravity in camera coordinates (gives the horizon, $\mathbf l = K^{-	op}\mathbf g$) and, when available, the
   visual-inertial camera pose (position and yaw in one world frame). The walking direction is the direction of the
   camera's horizontal displacement over the last second, held while the user stands still; never the compass
   heading. `Horizon` gains `heading_sd`, the walking direction's uncertainty, and observations carry relevance ranges
   over it. Synthetic: with VIO, certain in-path decisions are wrong in ≤ 0.2 % of reported frames while walking
   straight, scanning or turning; standing still before walking becomes "uncertain" instead of wrong. Without VIO,
   the gyroscope mean is unreliable in turns and must be reported with its uncertainty.
2. **Hazard output gains** `status` (observed / persisted / predicted), `path` (in / out / uncertain: the hysteresis
   decision is kept only when the relevance range agrees), `class_share` (class vote) and a per-frame `expired` list.
3. **Alert rules (§7) made concrete**, evaluated offline with a reference rule (the alert manager is unchanged):
   announce once per track, only when `status == "observed"`, the track is confirmed and `path == "in"`, with a 4 s
   cooldown per class group and side. Synthetic, 15–30 % misses: no announcement from stale observations (naive rule:
   9–12), fewer announcements for objects truly outside the margin (3 vs 7–8), no in-path object left unannounced,
   about 0.25 s added delay. `uncertain` hazards are not announced as "ahead"; whether they get a softer phrase is a
   team decision. Expired hazards are never announced and never treated as gone.
4. **Footprint:** with the ground region on, upright objects use the contact profile (with a fallback to the box when
   the mask does not resolve the object). Synthetic long objects: false in-path decisions fall from 25 % to 3 %
   (static) with no added misses; real WalkScapes photos (static, labelled): no change in false or missed decisions.
   Class-width priors were rejected: they miss 96 % of barriers and cars that stand across the path.
5. **Class groups:** association across bollard / cone_barrel (and the COCO car / truck / bus, bicycle / motorcycle)
   with a confidence-weighted class vote; a person is never grouped with a vehicle or a two-wheeler. Synthetic with
   30 % flips: identity switches 343 → 23. Real 3A sequences (animated photos): 123 → 80.
6. **Persistence:** `max_age_s` stays 1 s (0.25–3 s compared): shorter loses continuity and fragments tracks, longer
   raises the share of stale hazards wrongly in the path (9 % at 1 s, 18 % at 3 s).
7. **No change** to the minimal shared changes of §4, except that the `Frame` side channel now carries gravity and the
   optional VIO pose rather than a single heading.

