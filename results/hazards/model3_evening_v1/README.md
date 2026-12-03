# Model 3A / 3B on the held-out 1 December evening recordings, and the frozen geometric check

**Registered before inference:**
- `docs/decisions/2026-12-01-evening-recordings-split.md`: the split;
- `review_plan.json`: the review sample;
- `docs/decisions/2026-12-01-model3a-geomcheck-registration.md`: the candidate and its criteria.

**Run once:**
- Frozen 3A E7 / 3B E3 ran on CUDA on all 7 sessions (44,708 frames), one at a time, under the Job Object guard
  (peak 3.4 GB committed, 1.3 GB VRAM; `geomcheck_rejections_and_inference.json`).
- Nothing was tuned.

**Audit counts, not accuracy:** these are my judgements on frames I viewed (`judgements_heldout.jsonl`). No annotated
precision or recall exists.

## Coverage

| | |
|---|---|
| targeted sheets (hazard times from the inventory) | **all viewed**: `152305` (7 frames), `173740` (12), `173215` (12), `173734` (4) |
| systematic sheets (one frame per 10 s) | **viewed 3 of 9 sheets**: `152305` 5–155 s, `173740` 85–155 s, `173215` 85–155 s. **Not viewed**: `152305` 165–275 s, `173740` 5–75 s and 165–225 s, `173215` 5–75 s and 165–175 s |
| geometric-check rejections | all 34 rejected episodes (`152305`: 5, `173740`: 29), plus all 21 short-class announcements of the original replay |

## Model 3A

**Overall counts:** 63 frames judged; 283 correct boxes (person 119, vehicle 65, pole 53, tree 41, stairs 3,
hydrant 1, bin 1).

**Day (`152305`, 23 frames):** 148 correct boxes, 0 false.
- Pedestrians ahead, including close ones, were boxed at 0.85–0.89.
- An SUV at the crosswalk was boxed at 0.91.
- The granite stair was boxed at 0.67, and `stairs` boxed it 123 times between 244 and 256 s.

**Night (`173740`, `173215`, `173734`):**
- **Correct:** 135 boxes, including vehicles at crossings, poles, a hydrant (0.84) and the stairs ahead (0.56, 0.45).
- **Misses:** parked cars in dark lots.

**In-path misses (all viewed):**
1. **A car crossing directly ahead**, a few metres away and motion-blurred, with no box (`173215`, 85 s, night).
2. **A pedestrian about 0.5 m away** filling a third of the frame (`152305`, 246 s, day).
3. **Stairs directly ahead at close range** (`173740`, 156 s; `152305`, 246 s), although both flights were boxed from
   farther away.

**False announcements:** frame-filling `trash_bin` and `dog` boxes over empty night sidewalks, dark paths and the
walker's own shadow.
- 18 of the 21 short-class announcements were false. 2 (`152305`) were real bins.
- They are the dominant false-announcement type, as on 30 November.

## Model 3B

| | |
|---|---|
| boxes judged | 11 |
| on genuine damage, well localised | 2 (a cracked lot strip, 0.49; a distressed patched road stretch, 0.33) |
| on genuine damage, frame-sized box | 1 (0.70) |
| false | 6 (manhole cover, slab joints, kerb ramp, grass, stair kerb) |
| unclear | 2 |
| genuine damage missed | heavy alligator cracking (150 s); broken, patched road (171 s and 174 s); a minor displaced slab (`173734`) |
| correct silence | on clean or ordinarily cracked pavement in several frames |

**The new recordings do contain genuine damaged pavement:** the `173215` road at 140–176 s, plus lot asphalt. 3B
finds it only occasionally, coarsely, and not consistently.

## The frozen geometric check `model3a_geomcheck_v1` (`geom_eligibility_effect.json`)

**Rejected:**
- 7 boxes in `152305`, 73 in `173740`, 0 in `173734`;
- 0.008 ms per frame.

**Visual review of the 34 rejected episodes:**
- **29 were false:** frame-filling dog boxes over paths and bushes; tiny `fire_hydrant`, `bollard` and `cone` boxes on
  distant red lights and windows; frame-filling bins.
- **5 were wrong-class boxes on real objects that were boxed correctly too:** a push-button pole (also boxed `pole`
  0.61), and a stair close-up already boxed as `stairs`.
- **None was a lost real obstacle.**

**Announcement eligibility:**
- `152305`: 137 → 137 events; `173740`: 98 → 96 events (−1 dog, −1 trash_bin, both false).
- Other-class events kept: 100 %. Stale eligibility: 0, before and after.

**Registered criteria:**

| # | criterion | result |
|---|---|---|
| 1 | no real obstacle lost | pass |
| 2 | at least half of the false short-class announcements removed | **FAIL: 2 of 18 (11 %)** |
| 3 | 100 % of other-class events kept | pass |
| 4 | no stale eligibility | pass |
| 5 | under 0.1 ms per frame | pass |

**Why it fails:** on these sessions the false boxes lie at or just below the horizon, which is physically possible
for a large near object, so the test cannot refute them.

**Verdict:** the candidate is safe but ineffective, and is **not qualified**. It stays frozen as an experimental record.
