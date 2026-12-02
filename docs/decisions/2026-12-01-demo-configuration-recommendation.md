# Recommendation: experimental demonstration configuration for Thursday 3 December (proposal, 2026-12-01)

## Final update after the held-out evening evaluation (`results/hazards/model3_evening_v1/`)

**Unchanged:** the configuration below still holds; the held-out results support it.

**3A (person, vehicle, pole announced):**
- day: 148 correct boxes, 0 false;
- night: vehicles, people and poles are reliable at crossings.
- **Caveats, observed on held-out data:**
  - a car crossing directly ahead at night, motion-blurred, was missed;
  - a pedestrian about 0.5 m away was missed once.
- **Implication:** close-range RGB detection is not dependable, so the demo must not imply collision protection.

**3A `stairs`:** better than on 30 November (both held-out flights boxed from a distance, 0.45–0.67), but it misses
stairs at close range. Keep LiDAR v1 for level-change warnings.

**3B:**
- 2 of 11 held-out boxes were well placed on genuine damage, and 6 were false;
- most of the genuine damage on the evening road was missed.
- **Keep it diagnostic only, with no announcements.**

**The geometric check `model3a_geomcheck_v1`:** **not qualified** on held-out data (it removed 2 of 18 false
short-class announcements; registered criterion 2). **Do not include it.**
- **Why it is not needed for the demo:** announcing only person, vehicle and pole already removes every `dog` and
  `trash_bin` false announcement, without changing the detector.

**Status:** recommendation to Daniel. The Mac agent receives the final deployment configuration separately; nothing
here changes the app, PR #6, the frozen checkpoints or thresholds.

**Evidence:**
- `results/hazards/model3_rgb_audit_v1/` (visual audit);
- `results/hazards/model3_evening_v1/` (held-out evening evaluation, 3A / 3B / geometric check);
- `results/hazards/model3_heldout_v1/` (LiDAR);
- `docs/decisions/2026-12-01-lidar-final-freeze.md`;
- `docs/decisions/2026-12-01-model3a-geomcheck-registration.md`.

## Configuration

| component | role in the demo | operational announcements | why |
|---|---|---|---|
| **Model 3A E7** (frozen, conf 0.25, NMS 0.70, imgsz 960, 15 Hz) | common-object detection: **person, vehicle, pole** (validated); tree, two-wheeler, fire hydrant shown, not emphasised | person, vehicle, pole | person 161 + 75 and vehicle 196 + 73 boxes judged correct in the day + night samples, including people approaching in the path at 0.72–0.88 |
| 3A `stairs`, `barrier`, `cone_barrel` | **not relied on**; not announced | none | stairs found in 0 of 10 day and 2 of 29 night frames; jersey barriers and barricades never detected as `barrier`, at night labelled `vehicle` |
| 3A `dog`, `trash_bin`, `bollard` | visualisation only | none | most real-walk `dog` and many `trash_bin` / `bollard` outputs are frame-filling or misplaced false boxes (83 % of day `dog` boxes cover > 30 % of the frame) |
| **Model 3B E3** (frozen, 5 Hz) | **diagnostic visualisation only** | **none** | 0 of 15 day boxes and 5 of 25 night boxes on real damage, all coarse; texture false positives up to 0.82; boxes flicker (median 2 frames) |
| **LiDAR v1** `lidar_levelchange_dev_v1` (frozen, 30 Hz) | **the demo's level-change warnings** (stairs, kerbs) | elevation_drop, elevation_rise | descending stairs warned 1.83 s (day), 1.70 s (night) and 2.53 s (independent short stair) before the descent; RGB stair detection is not used |
| spatial perception (tracking, path relevance, eligibility) | unchanged | as configured | no tracking or stale-observation failure seen in the audit |

## Experimental, not deployed

- **The geometric horizon check** (`model3a_geomcheck_v1`) is frozen. It failed held-out criterion 2
  (`results/hazards/model3_evening_v1/`), so it is not part of the demo.
- **LiDAR v2–v4** are research records only.

## Known limitations to state in the demo

**LiDAR v1:**
- false drops on downhills of about 20 % and steeper;
- warnings at stair tops only 0.6–1 m ahead;
- no claim for potholes or other centimetre-scale hazards.

**3A:**
- no stair or construction-barrier detection;
- weaker at night (parked cars missed or labelled two-wheeler);
- a stopped truck at 1–2 m was once missed, then mislabelled.

**Validation:** all real-walk figures are audit judgements on viewed frames, not annotated precision or recall.

## Demo-day procedure

- **Daylight:** use daytime, pre-checked routes and clips.
- **Pre-check:** review every clip by eye for false announcements and for faces and plates; anonymisation is best
  effort only.
- **Announcements:** keep 3B and the non-validated 3A classes off the audio path. They can stay as overlays, labelled
  "diagnostic".
