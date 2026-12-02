# 0008: Spatial perception interface with the shared runtime

**Status:** Proposed (2026-11-29, Daniel; revised after the v1 prototype, and again after the phase 3 robustness work,
see "Revision 2", and checked against the frozen Model 3 detectors, see "Compatibility with the frozen Model 3
selection", and "Revision 3" for the integrated Model 3 component). Needs team agreement. Nothing in `ped_assist/`
has been changed.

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

## Compatibility with the frozen Model 3 selection (2026-11-30, branch reconciliation)

Checked against `docs/decisions/2026-11-30-model3-deployment-handoff.md` and
`results/hazards/phase4_final/frozen_manifest.yaml` (3A = E7, YOLOv8n 960 px, conf 0.25, NMS IoU 0.7; 3B = E3
epoch 70, 640 px, conf 0.25, NMS IoU 0.5). No code was changed and no experiment was re-run.

Compatible without change:
- **Classes.** `hazards_3a` v1 (12) and `hazards_3b` v1 (`surface_damage`) in `configs/datasets/ontology.yaml` match
  `models/hazards/spatial/classes.py` name for name; the spatial step reads only class names, never class ids.
- **Coordinates.** Detections enter as `Detection(cls, conf, xyxy, model)` with `xyxy` in original-frame pixels (the
  handoff's §3.5 un-letterboxing; Ultralytics `Results.boxes.xyxy` already does it). The geometry depends only on the
  frame size and `focal_ratio` (focal length / long side of the frame), never on the network input size, so 960 px
  vs 640 px changes nothing geometric.
- **Sources and timing.** Per-source keys `"3a"`, `"3b"`; a source that did not run on a frame is `None` (not an
  empty list); late results as `(detections, t_det)`. This matches the handoff's 3B-every-third-frame recommendation.

To resolve during integration (each changes behaviour that was measured with other settings):
1. **The spatial results used other detectors.** Every real-detector result in `results/hazards/spatial_v0–v2/` used
   3A v1 / 3B v1 at 640 px, NMS IoU 0.5 (the Ultralytics 8.4.220 predict default), passed to the pipeline at
   conf ≥ 0.35. The frozen models run at conf 0.25 and, for 3A, NMS IoU 0.7. Lower confidence adds weak boxes
   (more tentative tracks, lower `class_share`); NMS 0.7 leaves more overlapping same-class boxes, which the duplicate
   merge (IoU ≥ 0.5 or 80 % containment, after tracking) absorbs but which were not measured. Re-run the animated
   sequences and the static WalkScapes evaluation with E7 / E3 before choosing thresholds for alerts.
2. **The spatial step's own confidence floor.** v0–v2 filtered at 0.35 (the runtime threshold). Whether the spatial
   step keeps a floor above the detector's 0.25 (for example for announcement only, with the 3-hit confirmation) is
   an integration decision; the tracker and the class vote can use the 0.25 boxes.
3. **3B box extent.** E3's boxes are larger than the labels (handoff §7), so a flat object's far edge (box top)
   overstates its extent; `distance_range` from the near edge is less affected. Report the far edge as uncertain or
   use only the near edge until measured.
4. **3A at 960 px** finds more small, thin objects (poles, bollards, cones). Those are the objects whose contact point
   is least reliable and that flip between bollard and cone_barrel; the `post` group stays necessary.
5. **`stairs`** is treated as an upright object (box bottom = contact). For stairs going down the box bottom is the
   top step's edge, which is the right near point, but the extent along the path is not modelled.
6. **WalkScapes is no longer independent of 3B.** E3 was trained with 627 WalkScapes train photos as verified negatives
   and selected on 143 WalkScapes val negatives. 143 of the 224 WalkScapes val photos in the spatial static evaluation,
   and 6 of the 7 base photos of the animated sequences, are among those selection negatives (checked by file name).
   With E3, 3B false detections on them will be optimistic; use a WalkScapes subset outside `val_walkscapes.txt`, or
   the iPhone recordings, for the 3B part of a re-evaluation.
7. **Orientation.** The frame given to the detectors and to the spatial step must be the same (portrait rotated
   before detection, or boxes mapped back), and `focal_ratio` must come from the recorded intrinsics of that frame.

## Revision 3 (phase 6B: the integrated Model 3 component, 2026-11-30)

Component: `models/hazards/perception/` (interface in its README; local types, shared contracts unchanged).
Evidence: `results/hazards/model3_v1/README.md`. Swift reference: `tests/fixtures/model3/`. Items 1, 2 and 3 of
"Compatibility with the frozen Model 3 selection" are now measured. The proposal for the shared runtime becomes:

1. **Detector configuration per model**, read from `results/hazards/phase4_final/frozen_manifest.yaml`:
   - 3A: E7, imgsz 960, conf 0.25, NMS IoU 0.7.
   - 3B: E3, imgsz 640, conf 0.25, NMS IoU 0.5.

   The shared `UltralyticsDetector` has no `iou` argument (so it uses the predict default, 0.5), and the hazard configs use conf 0.35. The adapter needs an `iou` option, and the config needs the values above. The component's `FrozenDetector` does this locally.
2. **Result states from the scheduler.** Every detector result carries one of three states:
   - `ran`, with a possibly empty list;
   - `skipped`;
   - `failed`;

   plus the capture time and frame id of the frame it ran on. A skipped run must never be passed as an empty list. Doing so cut in-path continuity from 0.96 to 0.75, and 9 of 45 objects were never eligible [synthetic, 3B every third frame].
3. **Frame side channel**, all optional:
   - per-frame intrinsics;
   - gravity in camera coordinates;
   - the visual-inertial pose: yaw, horizontal position, tracking valid;
   - depth;
   - the image motion if the platform measures it.

   These are the `FrameInput` fields. This supersedes Revision 2 item 7 in detail, not in intent.
4. **Hazard output** as in `perception/interface.py` `Hazard`:
   - stable `track_id`, source, voted class with its share, confidence, original-frame box;
   - contact state and footprint;
   - distance in camera heights with its range, plus metres only with a known scale and its source;
   - far edge (an upper bound for 3B);
   - path state `in` / `out` / `uncertain` with the relevance range;
   - `status` and `age_s`;
   - `duplicate_of`;
   - `eligible` / `newly_eligible` / `not_eligible`;

   plus a per-frame `expired` list.
5. **Announcement eligibility belongs to the component, speech to the alert manager.** Eligible means:
   - observed on this frame;
   - confirmed (3 matches);
   - path `in`;
   - matched detection ≥ 0.35;
   - not a duplicate.

   The alert manager keeps cooldowns (4 s per class group and side in the offline reference rule), phrases and cross-subsystem priority, and needs a decision on a phrase for `uncertain` hazards. Across every data type and schedule, nothing became eligible from a persisted, predicted or expired observation.
6. **Spatial defaults changed by measured evidence.**
   - The duplicate rule is also applied to each source's detections before tracking. With E7, identity switches fell 242 → 30 [animated stills, dev] and 89 → 4 [independent stills]; without it, an object was eligible again under a new track 25 times instead of 9.
   - Tracking uses the whole frozen output (≥ 0.25); eligibility still needs ≥ 0.35.
7. **Open: confirmation at low detector rates.** At 10 / 3 Hz with phone-like latencies, confirmation by 3 matches delays the first eligibility to 0.59 s [synthetic]. Two matches give 0.19 s with no added false or outside eligibility [synthetic], but more eligibility for objects absent from frame 0 on real detections [stills]. Proposed: confirmation by time (for example 2 matches ≥ 0.1 s apart for a model at ≤ 10 Hz). This is a team decision, and it should be checked on real recordings.
8. **Budget [desktop, not iPhone]:**
   - The spatial step takes 6.7 ms mean with the horizon given (one CPU thread, 540 × 960), and 10.4 ms with the vanishing-point horizon.
   - 3A E7 + 3B E3 (every third frame) + spatial take 17.5 ms per frame on the RTX 5080 and 29.5 ms on 4 CPU threads.

**Readiness for iPhone recording replay:**
- **Ready:**
  - every recorded stream has an input;
  - `recording.py` converts ARKit's transform, tracking state and intrinsics (rotated with the image), tested on synthetic poses only;
  - depth gives the camera height and metres;
  - cached detections replay without inference (`model3_detect.py` / `model3_replay.py`).
- **Missing:**
  - the loader for the recorder's actual files, which waits for the iPhone format and should only build `recording.frame_input` records;
  - gravity from CoreMotion (gravity is derived from the ARKit pose for now);
  - the synchronisation check of the capture spec §3;
  - ground truth from the walked path (§5);
  - the principal-point offset, which is reported but not applied.
