# Model 3 final integration handoff for the Mac agent (2026-12-01)

**Status:**
- **Accepted by Daniel** on 2026-12-01; this is the frozen Thursday configuration and the fallback for any later
  fine-tuning.
- **Unchanged here:** the checkpoints, the thresholds, the perception code, PR #6 and `main`.
- **Closed:** Model 3 training and algorithm development. `model3a_geomcheck_v1` is rejected and kept as a completed
  negative experiment.

## 1. Checkpoints (SHA-256; `results/hazards/phase4_final/frozen_manifest.yaml`)

| model | file | SHA-256 | bytes |
|---|---|---|---|
| 3A E7 (obstacles) | `model3a_e7_960.pt` | `6c5b443197cfd8c018fdd6978b0c1f3dcec7926ad5dd11721e36da276f374105` | 6,550,826 |
| 3B E3 (surface damage) | `model3b_e3_epoch70.pt` | `f30719b5a664c920f0a47a35f034cc66c6a333b93dd5ac807e23b6017f5bbc32` | 6,503,072 |

**Verified:** both were checked again before every 1 December run (`results/hazards/model3_rgb_audit_v1/README.md` §1).

## 2. Preprocessing and detector configuration

**Full procedure:** `docs/decisions/2026-11-30-model3-deployment-handoff.md` §3 and §6 (letterbox, Core ML export).

**Software:** Ultralytics 8.4.220, yolov8n.

**Frame:** the canonical iPhone image is the 1920 × 1440 sensor frame rotated 90° clockwise to 1440 × 1920 (portrait). Boxes,
gravity and LiDAR use the same orientation.

| | 3A E7 | 3B E3 |
|---|---|---|
| input size | 960 | 640 |
| confidence | 0.25 | 0.25 |
| NMS IoU (class-aware) | 0.70 | 0.50 |
| max detections | 300 | 300 |
| rate (mobile schedule) | 15 Hz | 5 Hz |

- **LiDAR v1** (`lidar_levelchange_dev_v1`, `results/hazards/model3_depth_v1/frozen_baseline.json`) runs at 30 Hz.
  Its interface is in `docs/decisions/2026-11-30-lidar-level-change-handoff.md`.
- A frame on which a source did not run is passed as `None`, never as an empty list.

## 3. Announcements

| output | spoken | on screen |
|---|---|---|
| 3A `person`, `vehicle`, `pole` | **yes** | yes |
| LiDAR v1 `elevation_drop`, `elevation_rise` | **yes** (stairs, kerbs) | yes |
| 3A `tree`, `two_wheeler`, `fire_hydrant` | no | yes |
| 3A `stairs`, `barrier`, `cone_barrel` | no (not relied on) | diagnostic |
| 3A `dog`, `trash_bin`, `bollard` | no (frequent frame-filling false boxes) | diagnostic |
| 3B `surface_damage` | **no** | diagnostic, labelled as such |

**Speech:** phrases come only from `ped_assist/alerts/phrases.py`. A missed detection is never evidence of a free path.

## 4. Representative segments (times in seconds from the session start)

**Sessions:**
- 30 November development walks: `20261130-151440` (day) and `20261130-185958` (night; also analysed, so not
  independent).
- 1 December held-out sessions: `20261201-152305` (day) and `-173740`, `-173215`, `-173734` (night).

**Successful (suitable to show, after checking each clip by eye):**

| session | time | what |
|---|---|---|
| `151440` | 21.8–24.6 | parked cars in a lot, 0.88–0.94 |
| `151440` | 432.6–434.6 | pedestrian ahead on the sidewalk, 0.77–0.88 (avoid 433.6: 3B false box) |
| `151440` | 844.6 | person approaching in an indoor corridor, 0.83 |
| `151440` | 325–335 | descending stair: **LiDAR v1** warns 1.8 s ahead (RGB misses it) |
| `152305` | 25–155 | crowded campus paths, pedestrians ahead at 0.85–0.89, no false box |
| `152305` | 220 | SUV at the brick crosswalk, 0.91 |
| `152305` | 249 | `stairs` 0.67 on the granite stair (on screen only) |
| `185958` | 98.3–101.1 | pickup truck beside the crosswalk, 0.80, and people crossing |
| `185958` | 179.7–182.5 | pedestrians approaching on a lit path, 0.83–0.86 |
| `173740` | 128–143 | vehicles at a night crossing, signal pole 0.60 |

**Failures (show as limitations, or avoid):**

| session | time | what |
|---|---|---|
| `173215` | 85 | car crossing directly ahead, motion-blurred, **no box** |
| `152305` | 246 | pedestrian about 0.5 m away missed; granite stair at close range missed |
| `173740` | 156 | steps directly ahead missed (boxed at 154–155 s from farther away) |
| `185958` | 114.4–115.2 | stopped truck at 1–2 m missed, then labelled `trash_bin` |
| `185958` | 332–345 | orange jersey barriers missed or labelled `vehicle` |
| `185958` | 240–243 | long ascending flight missed by 3A throughout |
| `151440` | 73.0 | `dog` 0.65 box over the whole sidewalk |
| `173740` | 215 | `dog` 0.48 on the walker's own shadow |
| `173740` | 205–222 | parked cars in a dark lot missed or labelled `two_wheeler` |
| `173215` | 150, 171–176 | 3B misses heavy cracking and patched road; a 0.57 box on grass and kerb |
| `152305` | 252 | 3B 0.56 on a manhole cover |

## 5. Known limitations and failure modes

**3A:**
- **Close range is not dependable:** people and vehicles within about 1–2 m, or motion-blurred, can be missed.
  The demo must not imply collision protection.
- **Night:** weaker on parked cars in dark lots, which are missed or labelled `two_wheeler`.
- **Stairs:** detected from a distance at best, never at close range. **Barriers:** never detected.
- **False short-object boxes:** frame-filling `dog` and `trash_bin` boxes over empty paths and shadows are the main
  false-announcement type. They are why those classes are silent. The horizon check did not fix them (2 of 18 removed).

**3B:** genuine damage is found only occasionally and coarsely. It also fires on manhole covers, joints, kerb ramps
and grass.

**LiDAR v1:**
- false drops on downhill grades of about 20 % and steeper;
- warnings at stair tops only 0.6–1 m ahead;
- no claim for potholes or other centimetre-scale hazards.

## 6. Validity of the evidence

- **The held-out review was targeted, not exhaustive.**
  - Viewed: every targeted hazard time, and 3 of the 9 one-frame-per-10-s sheets.
  - Not viewed: `152305` 165–275 s, `173740` 5–75 s and 165–225 s, `173215` 5–75 s and 165–175 s.
- **The counts are visual audit judgements on viewed frames.** They are not formal precision or recall estimates;
  no annotations exist.
- **`20261201-173215` was used only for image-level RGB evaluation.** The reason is a synchronisation discrepancy
  in this unfinalised session: from about 2 s on, decoded video frame $k$ carries the timestamp of row $k+2$ (67 ms).
  - **Consequence:** pose, gravity and depth are two frames off.
  - **Excluded on this session:** tracking, eligibility, LiDAR and pose-dependent results.

## 7. Reports and commits (branch `audit/model3-rgb-visual`, pushed)

| report | location | commit |
|---|---|---|
| this handoff | `docs/decisions/2026-12-01-model3-final-handoff.md` | `ee3b27f` |
| the configuration | `docs/decisions/2026-12-01-demo-configuration-recommendation.md` | `792feca` |
| held-out 1 December evening evaluation, 3A / 3B / geometric check | `results/hazards/model3_evening_v1/README.md` | `71db360` |
| held-out review plan (fixed before predictions were read) | `results/hazards/model3_evening_v1/review_plan.json` | `22d2aa8` |
| evening recordings: integrity, inventory, split | `docs/decisions/2026-12-01-evening-recordings-split.md` | `2864016` |
| 30 November visual audit; geometric check registration; resource guard | `results/hazards/model3_rgb_audit_v1/`, `docs/decisions/2026-12-01-model3a-geomcheck-registration.md`, `scripts/guarded_run.py` | `db87bba` |
| LiDAR v1–v4 freeze and held-out comparison | `docs/decisions/2026-12-01-lidar-final-freeze.md`, `results/hazards/model3_heldout_v1/` | `6b17ac9` (PR #6) |
