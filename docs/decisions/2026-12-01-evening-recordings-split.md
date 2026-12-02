# 1 December afternoon / evening recordings: integrity, visual inventory and Model 3 evaluation split (registered before inference)

**Status:** registered on 2026-12-01, before any detector inference on these sessions. It follows Daniel's
instructions (split by complete session, about 50 / 50) and the Mac agent's handoff
(`<data root>/datasets/iphone_spatial/20261201-evening.HANDOFF.md`).

**Privacy:** recordings and imagery stay local and are never uploaded.

## Integrity (checked independently on Windows)

**Files:**
- every file was checked against the SHA-256 of its original archive member;
- 0 mismatched, missing or unlisted, across 77,528 files;
- the per-file manifests built from the archives are identical to the Mac agent's manifests.

**Read-only:** the six finalised sessions were set read-only (0 writable files). `20261201-173215` already was.

**`20261201-173215` (not finalised; `session.json` still says `status: recording`):**
- **Video:** it decodes **5,460 frames** (`video_index` 0–5459, frame ids 21570–27029, 181.97 s). Tracking is normal on
  all of them. The last 44 written rows have no video frame.
- **Depth:** one row inside the range (26730) lacks its depth PNG.
- **Synchronisation finding:**
  - the video timestamps have three 0.1 s gaps at decoded frames 57–61 (about 1.9–2.1 s) that `frames.csv` does not
    record;
  - from about frame 62 on, decoded frame *k* carries the timestamp of row *k* + 2, a constant **66.7 ms** (two-frame)
    offset; with that shift, every frame matches within 0.83 ms;
  - a finalised session (`20261201-173740`) matches within 0.83 ms with no shift.
- **Consequence:** the standard loaders pair decoded frame *k* with row *k*, so pose, gravity and depth are two frames
  (67 ms) off. **The files are not repaired** (handoff rule).
- **Use:** RGB-only and image-level, as described below.

## Visual inventory

From private contact sheets: every 5 s, and every 2 s or 0.75 s at transitions. No model output was looked at.

| session | start (EST), length | light | content |
|---|---|---|---|
| `20261201-152305` | 15:23, 278.3 s | daylight, overcast | campus brick and concrete paths; many pedestrians; lamp posts, bins, manhole covers; plaza; road crossing on a brick crosswalk with vehicles (205–230 s); ascending exterior granite stair beside the path (245–250 s); glass entrance doors. Hand over the lens at about 15 s and 40 s. The handoff's 17.9 m/s pose speed at 120–210 s is not vehicle travel: the walker is on foot throughout, so these are ARKit pose discontinuities |
| `20261201-171451` | 17:14, 592.8 s | night | **the Chipotle walk** (sign at 586–588 s). Descending steps with rails (about 35–45 s, 160–180 s); stairs beside the path (215–245 s); broken, crumbling sidewalk slab (about 270 s); alligator-cracked asphalt (290–305 s); buses, vehicles; signalised crossing at Waverly Ave with pedestrian head DON'T WALK 376–419.4 s, WALK 419.6–427 s; fire hydrant; storefront strip with sandwich boards, parked cars, poles (480–593 s). Image / gyroscope sync estimate unreliable (handoff) |
| `20261201-173740` | 17:37, 226.0 s | night | sidewalks beside river rock and lawns; distant traffic signals; crosswalks (125–150 s); concrete steps beside the path (155 s); cracked asphalt path (165–170 s); dark residential driveway and parking lot with cracked asphalt and parked cars (185–225 s) |
| `20261201-173215` | 17:32, 182 s readable | night | sidewalks with parked cars, fire hydrant, sign posts, cracked slabs (0–5 s); pedestrians; crossings (80–130 s); **heavy alligator cracking, patches and potholes in the road** (140–150 s, 170–175 s) |
| `20261201-173102` | 17:31, 2.9 s | night | targeted clip: stacked cardboard boxes on the sidewalk, then a parked car close up |
| `20261201-173118` | 17:31, 3.0 s | night | targeted clip: pedestrian ahead, trash bin, concrete blocks on the sidewalk |
| `20261201-173734` | 17:37, 5.1 s | night | targeted clip: sidewalk slab joints with a small displacement, beside river rock |

## Model 3 split (by complete session)

| role | sessions | time | why |
|---|---|---|---|
| **development** | `20261201-171451` (also Model 2 development data, Daniel), `20261201-173102`, `20261201-173118` | 598.7 s (46 %) | the Chipotle walk is already development data; it has stairs, damaged slab and asphalt, crossings, night obstacles |
| **held out** | `20261201-152305`, `20261201-173740`, `20261201-173215` (RGB only, see below), `20261201-173734` | 691.2 s (54 %) | the only daylight session; stairs; the heaviest genuine pavement damage; crossings; night parking lot; targeted slab clip |

**Still held out under their own protocol:** the 1 December morning walks (`20261201-074027`, `-075216`).

**Rules for the held-out sessions:**
- They are used only to evaluate the frozen detectors (3A E7, 3B E3) and the frozen candidate `model3a_geomcheck_v1`
  (`docs/decisions/2026-12-01-model3a-geomcheck-registration.md`), once.
- Nothing is tuned or chosen on them.
- Any later change needs new held-out data.

**Rules for `20261201-173215`:**
- **Image-level only:** raw 3A and 3B boxes judged by eye.
- **Not included:** tracking, eligibility, LiDAR or pose-dependent results, until its frame mapping is resolved.
- **The geometric check:** it uses gravity from rows two frames away (67 ms), so on this session it is reported
  separately.

**Model 2 (Lola):** the Chipotle walk `20261201-171451` is Model 2 development data. Signal times are given above
(the Waverly Ave crossing, 370–430 s).
