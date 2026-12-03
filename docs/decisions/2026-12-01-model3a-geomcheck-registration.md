# Experimental Model 3A geometric verification (horizon test): development result, registration and freeze

**Status:** experimental and frozen as candidate `model3a_geomcheck_v1` (2026-12-01).
- **Authorised by:** Daniel, as one limited correction experiment.
- **Isolation:** it lives outside PR #6, on the local branch `audit/model3-rgb-visual`.
- **Unchanged:** the frozen checkpoints, thresholds, the perception implementation (`models/hazards/perception/`) and
  PR #6.
- **How it is applied:** offline, to a detection cache, before the unchanged replay. The unfiltered predictions are
  kept.

## Rule (`models/hazards/experiments/model3_geomcheck.py`, git blob `bcfe94df`)

**The geometry.** A camera at height $h_c$ sees a point at height $y$ above flat ground, at forward distance $Z$, at
$v = f\,(h_c - y)/Z_c$ pixels below the gravity horizon:
- $f$ is the focal length in pixels;
- $Z_c$ is the depth along the optical axis.

**Consequence.** The top of an object of height $H_{obj} < h_c$ is therefore below the horizon at every distance,
however large its box.

**The test.** For the short classes `dog`, `fire_hydrant`, `bollard`, `cone_barrel` and `trash_bin`, a box is rejected
before tracking when its top-centre lies more than

$$a(c) = \tau + f\,\max(0,\ H_{max}(c) - h_{c,min}) / Z_{min}$$

above the horizon.

| parameter | value | why |
|---|---|---|
| $H_{max}$ | dog 1.0 m, fire_hydrant 1.0, bollard 1.2, cone_barrel 1.2, trash_bin 1.3 | generous class heights |
| $h_{c,min}$ | 1.1 m | lowest chest-held camera seen (LiDAR camera heights 1.05–1.35 m) |
| $Z_{min}$ | 0.8 m | closest distance that still matters for a warning |
| $\tau$ | 5 % of image height (96 px) | gravity horizon error (about 2° is 47 px) and box-edge jitter |

**Scope:**
- Classes that can be taller than the camera are never checked: person, vehicle, two_wheeler, pole, tree, barrier,
  stairs.
- A frame without gravity keeps every box.
- The horizon is the one the perception already computes (`walking.horizon_from_gravity`).
- No confidence threshold is changed. No cross-class duplicate suppression is added.

## Development result (30 November day walk only)

The outputs are in `results/hazards/model3_geomcheck_v1/`.

**Box statistics (all 25,460 frames):**
- 83 % of `dog` boxes and 23 % of `trash_bin` boxes cover more than 30 % of the frame.
- The check rejects 668 boxes in 86 episodes: trash_bin 427, dog 139, bollard 75, cone_barrel 27, fire_hydrant 0.

**Visual review of 32 rejected episodes:**

| verdict | episodes |
|---|---|
| false: frame-filling dog boxes; trash_bin on walls, ceilings, doors; bollard on pendant lights | 26 |
| wrong class on a real object that also has a correct box (a van and a car as vehicle, a person) | 3 |
| wrong-class `cone_barrel` on tall indoor pillars, with no other box: **a real obstacle lost** | 3 |

**On judged audit frames:**
- 3 of 3 rejections were judged false positives.
- Both correct `trash_bin` detections were kept (545.4 s, 670.0 s).

**Announcement eligibility (unchanged replay):**

| | every frame | 3A 15 Hz / 3B 5 Hz |
|---|---|---|
| events | 456 → 438 | 339 → 321 |
| dog | 7 → 2 | 5 → 1 |
| trash_bin | 23 → 11 | 24 → 11 |
| events of all other classes kept | 100 % (415 / 415), no delay | 100 % (303 / 303) |
| eligibility from stale observations | 0 | 0 |

**The 18 removed every-frame events:**
- 16 are false.
- 2 are wide wrong-class boxes over a real obstacle outside the ontology: an indoor pillar (635.5 s) and a
  sandwich-board sign (820.9 s).

**Not solved:**
- Frame-filling boxes that lie entirely below the horizon (most remaining false `dog` boxes) are geometrically
  possible for a large object about 1 m away, so this test cannot refute them.
- Classification errors near the horizon (a sign as `trash_bin`) are also outside its reach.

**Cost:** 0.008 ms per frame on average (0.011 ms p95, 0.39 ms max) on the desktop, in Python. This includes the
gravity horizon, which the perception computes anyway.

**Tests:** `tests/models/test_model3_geomcheck.py` (6 synthetic cases).

## Frozen evaluation protocol (decided now, before any held-out data is read)

**Data:**
- **Evaluate on:** the newly designated held-out sessions only, separated by whole session, once.
- **Not evaluated:** the 30 November night walk, which informed the failure analysis, and the 1 December morning walks
  unless Daniel designates them.

**Procedure:** apply `model3_geomcheck.py filter` to each session's fresh frozen-3A cache, then run the unchanged
replays: `reference`, plus `rate_15_5` (3A 15 Hz, 3B 5 Hz).

**Report, kept separate:**
- rejected boxes per class;
- a visual review of every rejected episode, or of a stratified sample of at most 40, judged false, wrong class on a
  real object that is still boxed, or a real object lost;
- eligibility events per class before and after, and the share of other-class events kept;
- stale eligibility;
- time per frame.

**Acceptance for a deployment proposal** (all must hold):
1. no real obstacle lost that has no other box, except objects outside the ontology, which are listed and judged
   separately;
2. at least half of the false short-class eligibility events removed;
3. 100 % of other-class events kept;
4. no stale eligibility;
5. under 0.1 ms per frame.

**After the evaluation:** no parameter changes in response. Any change is a new candidate that needs new held-out
data.
