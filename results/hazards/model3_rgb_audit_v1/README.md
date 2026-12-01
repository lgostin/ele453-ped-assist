# Model 3A / 3B real-world visual audit (1 December 2026)

**Models:** frozen 3A E7 (`model3a_e7_960.pt`) and 3B E3 epoch 70 (`model3b_e3_epoch70.pt`), on the two 30 November
walks.

**Unchanged:** no model, threshold or perception code was changed.

**Privacy:** all imagery is local and git-ignored, under `artifacts/hazards/model3_rgb_audit/`.

**These are audit counts, not accuracy.** No complete annotations exist, so there is no precision or recall. Every
count below is my judgement of predictions in frames I actually viewed (`judgements.jsonl`, 292 records;
`aggregate_final.json`).

## Evaluation roles (Daniel, 2026-12-01)

| session | role |
|---|---|
| 30 Nov day `20261130-151440` | development |
| 30 Nov night `20261130-185958` | its original independent baseline evaluation stands. It has now informed this failure analysis, so it can no longer be an untouched test of corrections designed around these failures |
| 1 Dec morning `20261201-074027`, `075216` | keep their existing designation (held out; the RGB results were not inspected or tuned) |
| new recordings | independent evaluation by default, separated by whole session |

## 1. Verification and fresh CUDA inference

| check | result |
|---|---|
| checkpoints vs `frozen_manifest.yaml` | SHA-256 match (3A `6c5b4431…`, 3B `f30719b5…`) |
| operating points | 3A conf 0.25, NMS IoU 0.70, imgsz 960; 3B conf 0.25, IoU 0.50, imgsz 640 |
| software | torch 2.11.0+cu128, Ultralytics 8.4.220 (as frozen); RTX 5080, CUDA |
| recordings vs manifests | day 50,544 / 50,544 files, night 35,234 / 35,234 |
| fresh CUDA inference | all 43,075 frames, `model3_ios_detect.py --device 0`, sequential, under the resource monitor |
| fresh vs earlier caches | **bit-identical on every frame** (`compare_*.json`) |
| CUDA time per frame | 3A 6.45 ms (inference 4.1 ms), 3B 5.2–5.4 ms (3.7–3.8 ms); both models at 49–50 frames/s |
| peaks | VRAM 1.4 GB, RAM 23 %, job 1.8 GB, pagefile 0 % |

## 2. What was reviewed

**Unbiased samples.** Each sheet shows a clean row of frames first, then the same frames with numbered boxes.

| | day (protocol subset, 390 frames) | night (new subset, 330 frames, chosen from segments only) |
|---|---|---|
| sequences reviewed | **26 / 26** | **22 / 22** |
| frames viewed | 121 | 111 (11 of them at the very start or end of the recording, indoors with the phone pointed down) |

4–6 frames were viewed per sequence. The night display was brightened (gamma 1.6) for viewing only.

**Targeted review (kept apart):**
- the 8 highest-confidence 3B episodes per walk;
- detection statistics over every frame (`detection_stats.json`, `candidates_*.json`).

## 3. Model 3A (obstacles): sample counts

| | day (121 frames) | night (111 frames) |
|---|---|---|
| correct boxes | **614**: vehicle 196, pole 169, person 161, tree 82, fire hydrant 4, trash bin 2 | **227**: person 75, vehicle 73, pole 68, tree 8, stairs 2, fire hydrant 1 |
| false positives | 14 (trash bin 6, person 2, tree 2, vehicle 2, dog 1, pole 1) | 16 (dog 7, cone 3, pole 3, trash bin 2, person 1) |
| wrong class | 2 (distant people as fire_hydrant) | 10 (barriers or drum as vehicle 6; cars as two_wheeler 3; truck as trash_bin 1) |
| duplicates | 22 (pole 12, vehicle 5, tree 3, person 2) | 10 |
| poor localisation | 3 | 1 |
| unclear (mostly tiny, distant) | 55 | 33 |
| frames with a visible object missed | barrier 13, stairs 10, trash bin 7, person 4, pole 4, bollard 3, tree 2 | stairs 27, vehicle 10, barrier 9, pole 6, cone or drum 5 |
| frames with a miss **in the walking path** | 9, all stairs | 18, all stairs |
| frames correctly empty | 9 (empty corridors) | 12 (empty paths and driveways) |

**Reliable:**
- people, by day and night, indoors and out, including pedestrians approaching in the path (0.72–0.88);
- vehicles by day, and stopped or nearby vehicles at night;
- poles and lamp posts;
- empty corridors and paths stay silent.

**Not reliable (recurring, by importance):**
1. **Stairs:**
   - by day, 0 of 10 frames;
   - at night, 2 of 29 frames: one good hit on the descending exterior stair at 560.6 s;
   - long ascending flights and steps directly ahead are missed throughout.
2. **Construction barriers:**
   - jersey barriers and striped barricades are never detected as `barrier`, by day (13 frames) or at night;
   - at night they are labelled `vehicle` (0.50–0.66), and traffic drums are missed.
3. **Frame-filling false boxes:**
   - `dog`, `trash_bin`, `person`, `cone_barrel` and `tree` boxes covering much of the frame, for example `dog` 0.65
     over an empty sidewalk, `trash_bin` 0.68–0.76 over a wall, `cone_barrel` over a dark sidewalk;
   - over the whole walks, a box larger than 30 % of the frame appears on 903 day and 1,503 night frames;
   - these boxes become eligible for announcement: there are 25 false `dog` announcements at night.
4. **Night misclassification:** parked cars as `two_wheeler`; a stopped truck at 1–2 m missed, then labelled
   `trash_bin`; parked cars missed in a dark lot.
5. **Duplicates** on poles and trees, sometimes with a second class.

**Confidence does not separate the errors:** wrong boxes at 0.65–0.76 overlap the correct range.

## 4. Model 3B (surface damage)

| | day | night |
|---|---|---|
| boxes judged (sample + targeted) | 15 | 25 |
| on actual surface damage | **0** | **5**, all heavy alligator cracking, all coarse (half to whole frame) |
| false positives | 12, plus 2 duplicates | 18 |
| unclear | 1 | 2 |
| false-positive surfaces | sidewalk joints, leaves, river rock (0.78), water stain (0.75), door frame | crosswalk asphalt (0.68), grass (0.71, 0.82), kerbs, manhole, pavers, ceiling, distant houses, step tread, carpet |
| real damage missed | alligator-cracked crosswalk (201–205 s) | crumbling patch (360 s), raised slab joint (299 s) |
| false-positive confidence (median, range) | 0.36 (0.31–0.78) | 0.41 (0.25–0.82) |
| episodes; median / p90 length | 223; 2 / 15 frames | 182; 2 / 22 frames |

**Where it was correct:** 3B stayed silent on many clean or lightly cracked pavements (day outdoor_03, night
outdoor_00, outdoor_04, roadway_02). Ordinary cracks are not damage under the ontology.

**Night lens condition:** at 478–482 s, frames show a diagonal smudge or reflection streak.

## 5. Every frame vs the mobile schedule; detector vs downstream failures

| eligibility events (RGB-only replays) | day every frame | day 3A 15 Hz / 3B 5 Hz | night every frame | night 15 / 5 Hz |
|---|---|---|---|---|
| all | 456 | 339 | 272 | 189 |
| `surface_damage` | 74 | 6 | 56 | 15 |
| `dog` (false) | 7 | 5 | 25 | 14 |
| `stairs` | 2 (false) | 0 | 8 | 7 |
| every-frame events kept in the mobile run | | 65 % (mean delay 0.23 s) | | 63 % (0.28 s) |
| eligibility from stale observations | 0 | 0 | 0 | 0 |

**Where each failure comes from:**
- **Detector failures:** every missed hazard and every false box.
- **Tracking and eligibility:** they pass these through unchanged; no tracking or stale-observation failure was seen.
- **The mobile schedule:** it suppresses most 3B announcements because the boxes rarely persist, not because they
  improve.

## 6. Representative examples for Thursday (local sheets; videos at the same times)

**Sheets** are in `sheets/<day|night>_subset/<sequence>.jpg` and `sheets/targeted_*`. **Videos** are in `videos/`:
`day_*.mp4` and `night_*.mp4`, with original and annotated side by side.

**Works (safe to show):**

| time | what | where |
|---|---|---|
| day 844.6 s | person approaching in an indoor corridor, 0.83 | `day_subset/indoor_05` |
| day 432.6–434.6 s | pedestrian ahead on the sidewalk, 0.77–0.88 | `day_subset/outdoor_06` (avoid frame 433.6: 3B false box) |
| day 21.8–24.6 s | parked cars while walking through a lot, 0.88–0.94 | `day_subset/parking_lot_01` |
| night 179.7–182.5 s | pedestrians approaching on a lit path, 0.83–0.86 | `night_subset/outdoor_02` |
| night 98.3–101.1 s | waiting pickup truck beside the crosswalk, 0.80, and people crossing | `night_subset/crossing_00` |
| night 560.6 s | `stairs` 0.46 on the descending stair (the single good RGB stair hit) | `night_subset/stairs_02` |
| day 608–610 s, night 528–531 s | correctly empty output on clear paths | `day_subset/indoor_01`, `night_subset/roadway_02` |

**Fails (show as limitations):**

| time | what | where |
|---|---|---|
| day 325–335 s | descending staircase with yellow nosing missed by 3A (LiDAR v1 warns 1.8 s ahead) | `day_subset/stairs_00`, `stairs_01` |
| night 240–243 s | long ascending flight missed throughout | `night_subset/stairs_01` |
| day 73.0 s | `dog` 0.65 box over the whole sidewalk | `day_subset/outdoor_00` |
| day 719.6 s | building sign as `trash_bin` 0.76 | `day_subset/crossing_05` |
| night 332–345 s | orange jersey barriers missed or labelled `vehicle` | `night_subset/roadway_00`, `roadway_01` |
| night 114.4–115.2 s | stopped truck at 1–2 m missed, then labelled `trash_bin` | `night_subset/crossing_01` |
| 3B | river rock 0.78 (day 433.6 s); grass 0.82 (night 468.6 s); crosswalk asphalt 0.68 (night 112.4 s) | `day_subset/outdoor_06`, `targeted_night`, `night_subset/crossing_01` |
| 3B | real alligator cracking found coarsely (night 358–359 s); missed (day 201–205 s) | `night_subset/crossing_02`, `day_subset/crossing_00` |

**Before showing any clip:** the anonymisation is best effort only (heads and plates from 3A boxes), so review each
clip by eye.

## 7. Recommendation for Thursday's controlled demonstration

**3<user path>uitable for a limited daytime demonstration.**
- **Show:** people, vehicles and poles, and correct silence on clear paths, on pre-checked clips.
- **Do not claim:** stairs (LiDAR v1), construction barriers, or night reliability.
- **Avoid:** clips with frame-filling false boxes.

**3<user path>xperimental only.** It is not suitable for operational damage announcements. Show it as a documented
limitation.

## 8. Most important corrections (none applied; each needs authorisation)

1. **Presentation framing, now, no code:** 3B experimental, stairs credited to LiDAR v1, demo clips pre-checked.
2. **Reject frame-filling boxes** of small-object classes before tracking. A small perception change: register it,
   develop it on the day walk, and evaluate it on new sessions.
3. **Merge duplicates across classes** for thin objects.
4. **Annotate the two subsets**, for precision and recall.
5. **Retrain 3B** with hard negatives and localised damage, and **3A** with approach-view stairs and construction
   barriers. Not before Thursday.

## 9. Resource incident during the audit

At 17:23–17:27 my sheet tool buffered every frame between two distant times.
- **Effect:** RAM reached 100 %, the pagefile peaked at 111.7 GB, and 142.2 GB was written to PhysicalDrive3 (Samsung
  990 PRO 4TB, C:, which holds the pagefile).
- **Drive health afterwards:** Healthy, wear 0 %, no errors.
- **Fixed:** the tool now reads one frame per tile. All heavy jobs now run under the Windows Job Object guard
  (`RESOURCE_PROTECTION.md`).
- **Evidence:** `incident_2026-12-01/`, with SHA-256 checksums.
