# PedAssist: consolidated technical results (ELE 453/653 final presentation, Thursday 3 December 2026)

Compiled 2026-12-01 from the committed documentation, experiment reports and decision records. Nothing here is a new
measurement. Every number is copied from the file cited next to it. Missing results are marked **⟨PENDING⟩** and are
not estimated.

## 0. How to read this report

**Where the sources are.** Every citation is `path:line` at one of three source commits. Paths are relative to the
repository root. Branches keep moving, so cite and read by commit hash, not branch name:
`git show <commit>:<path>`.

| tag | source commit (exact) | branch at review time | contents |
|---|---|---|---|
| (none) | `7b7fb2a1a47427063ee3a18b2ce52ab3bed70390` | `feat/model3-rgb-baseline` | datasets, Models 1–3 training and evaluation, spatial perception, LiDAR v1 / v2 |
| **[ios]** | `ac981fabf01c2dde76f7ec44983f11a87839ed1c` | `origin/feat/ios-deployment` (26 commits beyond `7ea4908`, not merged) | iPhone app, Core ML export and parity, on-device benchmarks, recordings |
| **[interp]** | `137b3ba3cec7674e17806ecf6328394710c3d80b` | `origin/feat/interpretation-m12` (1 commit beyond `7ea4908`, not merged) | Models 1 / 2 interpretation layer (Python reference) |

**Other branches reviewed.** Each of these was already an ancestor of `7b7fb2a`, so its content is covered by the
first row:

| branch at review time | commit |
|---|---|
| `origin/main` | `7ea49083953bfb58591d6072d7ecd2fc6ce4a739` |
| `origin/feat/hazards-foundation` | `83aa0f3ba4e420a1fea1d1fb443605b63b9928ab` |
| `origin/feat/spatial-perception` | `1ba4ed55fb092e349c72c29c55cc2676172cf469` |
| `origin/feat/model3-integration` | `eb61ee0f4da2f18b32cb1864854e49cfa89155d6` |
| `origin/feat/signals-v2` | `ca9538f6d7bed131771bd690532a656e7a3453e8` |
| `origin/feat/context-v2` | `9037473823dc3e73512bdf4d515e0dcfdd2a3c22` |
| `origin/feat/sweep-size-capacity` | `6dfa29081ae667b238da96c652064d1339cfefab` |
| `origin/models-1-2/v1` | `706edf66f2227f3c82bf3834170528b2aacf8420` |
| `origin/refactor/repository-structure` | `4d3ac3a1a2cc46b3ef9bdc240b8d59378d0e16b1` |
| `integration/dataset-engineering` (local) | `49256e1b47c42c85166ed462573f653250f850e3` |

`feat/offline-visualization` was at `7b7fb2a` when it was reviewed. It has moved on since, and its later commits are
not covered by this report.

**Publication check.** This report contains:

- no credentials;
- no recording imagery (walk sessions appear only as session IDs);
- no absolute machine paths; local media are named relative to a worktree's git-ignored `artifacts/`.

The held-out 1 December recordings were not opened for this report.

**Frozen references cited:**

- LiDAR v1 baseline: `450bf90d4c00e144cad3c09a8056748fda086ed5`, tag `lidar-dev-baseline-v1`.
- Model 3 selection freeze, committed before the test partitions were opened:
  `996fa09009f91a3dc82bffd0645b1e53f9b23917`.

**Labels used in every table**

| label | meaning |
|---|---|
| **M** | measured: the number was computed by a run that is recorded in the repository |
| **P** | proposed, pre-registered or planned: written down, not measured (or a configuration not yet agreed) |
| **Dev** | development data: used for design, tuning or selection, so it is optimistic |
| **Ind-P** | **partially verified independence**: held out from training and selection and opened once after the freeze, with leakage checked against the known training sources, but some contamination is unquantified (see the independence table below) |
| **Ind-V** | **fully verified independence**: no result in this report qualifies (see below) |
| **Det** | detection or segmentation metric, per image or per box, against labels |
| **Evt** | event-consistency metric: behaviour of tracks, eligibility events or announcements over time |

**Data roles and degree of independence**

| data | role | what is verified | what is not |
|---|---|---|---|
| Public validation splits | Dev | — | used for checkpoint and model selection |
| 3A test, GuideCaneOD (2,294 images) | **Ind-P** | the selection was committed in `996fa09` before opening. v2 models: 0 group links to test images. 93 images linked to 3A v1's training data and 30 confirmed COCO train2017 images are reported; the "leakage-reduced" subset removes them | COCO overlap was compared against only 1,581 downloaded images (1.3 % of train2017), so the 30 are a lower bound. The leakage-reduced partition is "reduced, not clean". The report calls the partitions "not fully independent" (`results/hazards/phase4_final/README.md:34-56`) |
| 3B test: IndianFootpath (86), HRP4K (836), RDD2022 (336) | **Ind-P** | 0 links to any training set under the global leak-group rule | the same partial COCO check applies. There is no verified-negative test set, so the false-detection rate $f$ is unmeasurable on test (`results/hazards/phase4_final/README.md:160-164`) |
| Models 1 / 2 test splits (official or regrouped by leak group; `clean_eval` subsets) | **Ind-P** | within-source leakage controlled (`docs/datasets/DATASET_REPORT.md:256-284`, `:392-398`). 802 `rf_pedtl` photos removed as copies of PTL val / test | test sets were evaluated by the developer, not frozen in advance like Model 3's. The cross-dataset partition of ADR 0009 is Proposed, not implemented. The PTL gain is "partly same-collection domain match" (`results/signals/yolov8n_640_masked_v2/README.md:48-50`) |
| CeyMo and PTL for Model 1 presence ("unseen" datasets) | **Ind-P** at dataset level | never used in Model 1 training | no frozen protocol; thresholds were reported at several values |
| WalkScapes val, 224 static photos (spatial geometry) | **Ind-P for 3A only** | not used to train or select 3A | used as 3B E3 negatives, so **not independent for 3B**; also used while designing the spatial geometry (`docs/decisions/0008-spatial-perception-interface.md:189-193`) |
| Animated-photo "indep" split (3 photos, 12 objects) | **Ind-P for the pre-merge choice only** | evaluated once (`results/hazards/model3_v1/README.md:11`, `:188`) | tiny; animated still photos, not video |
| Synthetic scenes and depth fixtures | Dev, exact ground truth | — | built to test the design |
| Day walk `20261130-151440` | Dev | — | every LiDAR v1 threshold was set on it (`results/hazards/model3_depth_v1/frozen_baseline.json:2-4`) |
| Night walk `20261130-185958` | held out **for LiDAR v1 thresholds only**; Dev for LiDAR v2 and for the current system | v1 was run on it once after freezing | no labels; a different route and lighting from the day walk (`results/hazards/model3_night_v1/README.md:4`; `docs/decisions/2026-11-30-lidar-v2-slope-proposal.md:92`) |
| Morning walks `20261201-074027`, `20261201-075216` | **held out, not accessed** (intended independent evaluation) | integrity checks only ([ios] `docs/decisions/2026-12-01-heldout-morning-walks.md:5-29`) | **⟨PENDING⟩**: no candidate has been frozen and evaluated on them |

**No result in this report reaches fully verified independence (Ind-V).** The strongest evidence is the Model 3 test
partitions, which are Ind-P.

**No real walk has ground truth.** Walk numbers are event counts and lead times, judged by the author from the event
frames. They are not accuracy, precision or recall (`results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md:4`, `:44-48`).

## 1. Headline results (slide candidates)

| # | result | value | labels | source |
|---|---|---|---|---|
| 1 | 3A obstacle detector E7 (YOLOv8n, 960 px, 12 classes), GuideCaneOD test | mAP50 **0.690** [0.676, 0.707], mAP50-95 **0.425** (3A v1: 0.664 / 0.401) | M, Ind-P, Det | `results/hazards/phase4_final/README.md:61-62`, `:100-102` |
| 2 | E7 vs runtime COCO yolov8n, test, person / vehicle AP50 | 0.783 / 0.771 vs 0.671 / 0.586 (COCO at 640) | M, Ind-P, Det | `results/hazards/phase4_final/README.md:114-120` |
| 3 | 3B surface damage E3, IndianFootpath test | region recall 0.655 [0.565, 0.735]; high-severity 34 / 42 | M, Ind-P, Det | `results/hazards/phase4_final/README.md:132-158` |
| 4 | Model 1 crosswalk segmentation v2 (LR-ASPP MobileNetV3, 384 px), pooled pixel IoU | **0.861** (v1: 0.638) on 1,172 test images | M, Ind-P, Det | `results/context/lraspp_mbv3_all_384_v2/README.md:31-38` |
| 5 | Model 2 signals v2, PTL lit-signal decision accuracy | 12.8 % → **95.5 %**; unsafe GO 0 / 241 (clean subset) | M, Ind-P, Det (image level) | `results/signals/yolov8n_640_masked_v2/README.md:37-41` |
| 6 | LiDAR level-change v1, descending stairs, day walk | eligible **1.83 s** before the descent (edge 0.9 m ahead) | M, Dev, Evt | `results/hazards/model3_depth_v1/README.md:18` |
| 7 | Same, night walk (held out for v1) | **1.70 s** before, edge 0.9 m; all 3 ascending flights found | M, held out for v1, Evt | `results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md:29-31` |
| 8 | RGB-D fusion never removed an RGB event | day 454 / 454; night 264 / 264; 0 stale eligibilities | M, Dev, Evt | `results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md:35-36` |
| 9 | iPhone 16 Pro, 3A E7 (736 × 960) at 15 Hz + 3B E3 (480 × 640) at 5 Hz, sustained 5 min | 3A 20.5 ms median inference, 0 skipped frames, serial worker ≈ 46 % busy | M | [ios] `results/ios/device_benchmark_v1/README.md:56-65` |
| 10 | Core ML vs PyTorch, 3A E7 camera-shaped export, portrait val | AP50 0.6314 vs 0.6329 (Δ −0.0015 [−0.0031, −0.0005]) | M, Dev, Det | [ios] `results/ios/input_shape_v1/README.md:46` |
| 11 | Swift ports reproduce Python exactly | LiDAR 8,577 / 8,577 depth maps; pose filter 25,460 / 25,460 frames | M, Dev | [ios] `results/ios/lidar_v1/README.md:18`; [ios] `results/ios/pose_filter_v1/README.md:13-14` |
| 12 | LiDAR v2 (experimental, downhill fix), pre-registered criteria | **11 of 13 pass**; S1 and D2 fail; not a candidate as is | M, Dev, P (criteria) | `results/hazards/model3_depth_v2/acceptance.json:6-56` |

## 2. Project objectives and system architecture

**Goal.** A phone camera pipeline for visually impaired pedestrians at street crossings (`README.md:6-9`):

- find the accessible pedestrian signal (APS) pushbutton;
- read the pedestrian signal (WALK / DON'T WALK / uncertain);
- announce only obstacles that are relevant to the walking path.

The original proposal targeted a Coral Edge TPU (`docs/proposal/proposal_slides.md:14`). The deployment target became
the iPhone 16 Pro with LiDAR ([ios] `results/ios/device_benchmark_v1/README.md:3`).

**Safety constraints [Agreed]** (`ARCHITECTURE.md:16-28`):

- The system never says or implies "clear", "safe" or "no cars".
- It reports positive observations and uncertainty only.
- Every sentence comes from a whitelist, `ped_assist/alerts/phrases.py`. The iPhone port, `Phrases.swift`, carries
  the same whitelist plus a banned-word list ([ios] `deployment/ios/PedAssist/Alerts/Phrases.swift:9-20`).
- Alert prioritization is deterministic.

**Three perception subsystems** (`ARCHITECTURE.md:47-55`; ADR 0001):

| | Model 1: crossing context | Model 2: signals and pushbuttons | Model 3: environment / hazards |
|---|---|---|---|
| task | crosswalk segmentation, giving presence and geometry | detection: 8 signal classes + `aps_button` | 3A: 12 obstacle classes; 3B: surface damage; LiDAR level changes; spatial and temporal reasoning |
| network (selected) | LR-ASPP MobileNetV3-Large, 512 px | YOLOv8s, 640 px (480 × 640 on the iPhone), **provisional** | 3A YOLOv8n E7 960 px (736 × 960 on the iPhone); 3B YOLOv8n E3 640 px (480 × 640 on the iPhone) |
| rate on the iPhone | 3 Hz; 5 Hz in crossing mode | 1 Hz; 7.5 Hz in crossing mode | 3A 15 Hz, 3B 5 Hz, LiDAR 30 Hz (15 Hz fallback) |
| owner | Lola | Lola | Daniel |

Sources for the table:

- Model 1 and Model 2 selection: [interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md:10-12`;
  [ios] `deployment/ios/PedAssist/Inference/ModelCatalog.json:61-79`.
- Rates: [ios] `deployment/ios/PedAssist/Alerts/CrossingScheduler.swift:3-12`;
  [ios] `deployment/ios/PedAssist/App/AppModel.swift:294`, `:309-315`.
- Owners: `CONTRIBUTING.md:10-18`.

**Runtime chain** (`ARCHITECTURE.md:30-43`):

- acquisition → scheduler → perception → tracking → spatial perception → alert prioritization → speech;
- the contracts in `ped_assist/contracts/` sit between perception and everything after it (ADR 0006).

**Alert priorities**, lower number spoken first (`ARCHITECTURE.md:85-91`; [ios] `deployment/ios/PedAssist/Alerts/AlertManager.swift:24-25`):

| priority | alerts |
|---|---|
| 0 | vehicle |
| 1 | APS button, WALK, DON'T WALK, signal uncertain |
| 2 | crossing ahead, crowd |
| 3 | person in path |
| 4 | previously detected person moved |

**Status of the architecture decisions**

| decision | status |
|---|---|
| ADR 0001–0006 | Accepted (2026-11-28) |
| ADR 0007 (Models 1 / 2) | **Proposed** |
| ADR 0008 (spatial perception interface) | **Proposed** |
| ADR 0009 (shared external evaluation partition) | **Proposed**; `eval_external_v1.csv` not yet created |

Sources: `docs/decisions/README.md`; the decision files themselves.

> `ARCHITECTURE.md` predates the iPhone work. It still lists depth, the scheduler and iPhone deployment as **[Open]**
> or "not started" (`ARCHITECTURE.md:65`, `:68`, `:133`). The later decision records and the [ios] branch supersede it
> on those points (§17).

## 3. Dataset selection and preparation

**Preparation rules** (ADR 0003; `docs/datasets/DATASET_REPORT.md:86`, `:256-284`, `:384-398`):

- Original datasets are read-only, under `$PED_ASSIST_DATA_ROOT`. Prepared images are NTFS hard links to them.
- Leakage is grouped by union-find over three links:
  - SHA-256 duplicates;
  - pHash Hamming distance ≤ 6;
  - sequence adjacency (frames within 2, pHash ≤ 16), plus metadata groups.
- The higher-priority split wins: test > val > train.
- 13,201 prepared images verified: 0 leak groups span splits, 0 errors.

### 3.1 Models 1 and 2: audited public datasets

The audit covered 15,521 photos and 4,803 masks, with 0 corrupt files (`DATASET_REPORT.md:37-42`, `:103-111`).

| dataset | task | photos | official train / val / test | eval images linked to train | licence |
|---|---|---|---|---|---|
| CeyMo | detection (car view) | 2,887 | 1,784 / 315 / 788 | test 302 / 788 | MIT |
| FPVCrosswalk2025 | segmentation | 3,300 (+150 unlabelled) | none (split 40/30/30 by video) | — | undocumented |
| PTL / ImVisible | image-level signal class | 5,059 | 3,456 / 864 / 739 | val 265 / 864; test 228 / 739 | MIT |
| TLoNY | detection | 151 | 128 / 23 / — | 0 / 23 | MIT |
| Roboflow ped-light | detection | 2,471 (1,190 unique) | 2,095 / 254 / 122 | test 77 / 122 | CC BY 4.0 |
| WalkScapes | segmentation | 1,503 | 1,057 / 224 / 222 | 1 / 224; 2 / 222 | CC BY-NC 4.0 |

The linked-image counts are from `DATASET_REPORT.md:256-284`. Night data from the pedestrian's viewpoint are scarce
(`DATASET_REPORT.md:121-126`; lighting bins at `:128`).

**Prepared views for Models 1 and 2**

- **Model 1 `seg_v1`** (WalkScapes strict + FPV partial): train 1,054 / 3,118, val 222 / 91, test 222 / 91
  (`DATASET_REPORT.md:451-455`).
- **Model 1 `seg_v2`** adds 4 Roboflow CC BY 4.0 sets. Training images go from 4,172 to 6,491; the test set is 1,172
  images (`results/context/lraspp_mbv3_all_384_v2/README.md:13-23`).
- **Model 2 `signals_aps_v1`**:
  - train: Roboflow 853, TLoNY 127, pushbutton crops 1,748;
  - val: 23 TLoNY images, plus Roboflow val and pushbutton crops;
  - test: Roboflow 119, pushbutton crops 101;
  - pushbutton crops are 3–5× zoomed.
  - Source: `results/signals/yolov8n_640_masked/README.md:8-9`; `models/signals/README.md:41-43`.
- **Model 2 `signals_aps_v2`** adds UCI, imagelable-a (`rf_pedtl`, which adds `ped_countdown`) and Combined Proj.
  Training images go from 2,728 to 5,684. 802 `rf_pedtl` photos were excluded as copies of PTL val / test photos
  (`results/signals/yolov8n_640_masked_v2/README.md:9-17`; `data/manifests/prepared/traffic_signals/stats_v2.json:73`).

### 3.2 Model 3 datasets

Sources: `results/hazards/dataset_audit_v1/README.md:28-30`; `results/hazards/ground_audit_v1/README.md:21`.

| dataset | images (train / val / test) | labels | use |
|---|---|---|---|
| GuideCaneOD | 15,237 (10,684 / 2,259 / 2,294) | 136,723 boxes, 17 classes, near-exhaustive | 3A main source; **3A test = 2,294 images, 17,641 boxes** |
| ROD | 24,326 | 40,195 boxes, 25 classes | 3A v3 (E6) only; 817 leak groups span its official splits |
| COCO (subset) | 1,197 train images added | — | 3A v3 (E6) only |
| HRP4K | 4,086 (2,286 / 900 / 900) | 4,748 boxes | 3B |
| IndianFootpath | 583 (411 / 85 / 87) | masks + severity; annotator mask IoU median 0.55 | 3B (pedestrian view) |
| RDD2022 | 38,385 | 59,167 boxes (3,354 usable pothole images) | 3B v2b (E4) only |
| WalkScapes, verified sidewalk negatives | 209 / 143 / 0 | none | 3B false-detection rate |
| ProjectSidewalk | 9,092 | points + tags | external check only |

Prepared views:

- `hazards_3a/yolo_v2`: 14,595 images, 98,477 boxes. 642 GuideCaneOD train images were removed as PTL-linked
  (`data/manifests/prepared/hazards_v2/stats.json:8`, `:60-63`).
- `hazards_3b/yolo_v2`: 8,112 images (`hazards_v2/stats.json:66-69`).

**Cross-dataset leakage** (ADR 0009, Proposed):

- 107,230 images from 12 datasets were checked.
- GuideCaneOD train holds 132 PTL-validation and 85 PTL-test photos (`docs/decisions/0009-shared-external-evaluation-partition.md:12-17`).
- Recommended fix, option A: drop the 85 photos from the integrated PTL evaluation. **⟨PENDING: team decision; the
  `eval_external_v1.csv` partition is not created⟩**

### 3.3 iPhone recordings (development)

| session | duration | frames | depth | notes |
|---|---|---|---|---|
| day `20261130-151440` | 848.6 s | 25,460, 0 dropped | 25,270 maps (99.25 %) | 133 single-frame ARKit jumps; gyro sync −2 ms |
| night `20261130-185958` | 589.1 s, ≈660 m | 17,615 | 17,615 / 17,615 | 60 frames missed by ARKit; exposure at 1/60 s throughout |

Sources: [ios] `results/ios/recordings_v1/README.md:19-49`; [ios] `docs/decisions/2026-11-30-night-walk-handoff.md:14-43`.

A 390-frame annotation protocol was written for the day walk: 26 sequences × 15 frames, 13 classes
(`docs/datasets/MODEL3_ANNOTATION_PROTOCOL.md:10-25`). **⟨PENDING: annotation not done⟩**

## 4. Model architectures and selection rationale

| subsystem | candidates tried | selected | why (as written) | source |
|---|---|---|---|---|
| Model 1 | LR-ASPP MobileNetV3-Large (3.2 M parameters) at 384 / 512 / 640, data v1 / v2 | **LR-ASPP 512, `seg_v2`** (sha256 `d6bf7675…`) | sweep: larger inputs find more small crosswalks; CeyMo false alarms rise at 640; cost grows with input side² | `results/sweeps/2026-11-30_size_capacity/README.md:34-45`; [interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md:10` |
| Model 2 | YOLOv8n / s at 640 / 832, data v1 / v2 | **YOLOv8s 640** (sha256 `76159fc4…`), **provisional** | "s 640 is the best all-round model (pushbuttons + PTL decision) at 3.5x the compute of n 640" | `results/sweeps/2026-11-30_size_capacity/README.md:27-30`; [ios] `ModelCatalog.json:61-72` |
| 3A | COCO yolov8n (no training); 3A v1; E1, E2, E5, E6, E7 | **E7: YOLOv8n, 960 px, 12 classes** | pre-registered rule: highest $A$ at 640 (E1), then 960 if thin-class and small-object AP50 each gain ≥ 0.03. Gains measured: +0.079 and +0.105 | `results/hazards/phase4_campaign/PLAN.md:110-117`; `results/hazards/phase4_campaign/README.md:11` |
| 3B | Canny edge proposals; 3B v1; E3, E4, E5 | **E3 `epoch70`** (application-driven) | the rule picks E4 ($B$ 0.5565 vs 0.5524). E3 was chosen because pedestrian-view high-severity recall and area precision matter more than road potholes; the $B$ gap is below checkpoint noise. Decided before any test partition was opened | `results/hazards/phase4_campaign/PLAN.md:181-191` (amendment 7) |
| LiDAR | level-change geometry v1; v2 iterations 1–2 | **v1 frozen** (`450bf90`, tag `lidar-dev-baseline-v1`) | v2 fails 2 of 13 pre-registered criteria | `results/hazards/model3_depth_v1/frozen_baseline.json`; `results/hazards/model3_depth_v2/README.md:13` |

Frozen operating points:

- 3A: conf 0.25, NMS IoU 0.7. 3B: conf 0.25, NMS IoU 0.5 (`results/hazards/phase4_final/frozen_manifest.yaml:57-62`).
- Model 2: detector floor 0.25, NMS IoU 0.45, decision 0.40 ([interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md:11-12`).

Weight checksums are recorded in `results/hazards/phase4_final/frozen_manifest.yaml:15-49`,
`results/sweeps/2026-11-30_size_capacity/weights.yaml:3-8` and each run's `weights.yaml`.

## 5. Training methodology and evaluation metrics

### 5.1 Methodology

- Every detector is YOLOv8n or YOLOv8s fine-tuned from COCO weights. Model 1 is torchvision LR-ASPP fine-tuned from
  ImageNet. Software: Ultralytics 8.4.220, torch 2.11.0+cu128 (`results/hazards/phase4_final/frozen_manifest.yaml:9-10`).
- **Phase 4 campaign (3A / 3B)** (`results/hazards/phase4_campaign/README.md:26-44`; `PLAN.md:17-26`, `:51-72`, `:121-129`):
  - 7 runs, seed 42, at most 100 epochs, AMP, nominal batch 64;
  - 3A uses MuSGD lr0 0.01; 3B uses AdamW lr0 0.002;
  - selection metrics and per-run success criteria were **pre-registered**;
  - the whole campaign took ≈ 9.5 GPU hours.
- **Model 2 per-source class-loss masking.** Each source's photo only contributes loss for the classes that source
  labels (`models/signals/README.md:20-32`). This is **flawed under mosaic** (§13).
- **Reproducibility.** Each run folder records the script, `args.yaml`, dataset version and weights sha256 (pattern
  `results/baseline/infra_yolov8n_320/`).
- **Workstation.** Ryzen 9 9950X3D, RTX 5080. Measured defaults: 6 workers, pinned memory. yolov8n batch 64 at 640
  (501 img/s, 8.1 GB); batch 16 at 960 (210 img/s, 4.6 GB) (`results/workstation/throughput_v1/README.md:24-64`;
  `docs/training-defaults.md:20-30`).

### 5.2 Metric definitions

**Detection.** A prediction matches a label of the same class when their **intersection over union** is large enough:

$$\mathrm{IoU}(A,B) = \frac{|A \cap B|}{|A \cup B|}$$

Here $A$ and $B$ are the predicted and labelled regions, and $|\cdot|$ is an area in pixels.

- Precision $P = TP/(TP+FP)$ and recall $R = TP/(TP+FN)$. $TP$, $FP$ and $FN$ count true-positive, false-positive and
  missed boxes at a confidence threshold.
- **AP50** is the area under the precision–recall curve for one class, with a match at $\mathrm{IoU} \ge 0.5$.
  **mAP50** is its mean over classes.
- **mAP50-95** averages mAP over the IoU thresholds $0.50, 0.55, \dots, 0.95$, so it also rewards tight boxes.

**3A selection metric.** $A$ is the 12-class mAP50-95 on GuideCaneOD val (`PLAN.md:51-65`).

**3B selection metric** (`PLAN.md:51-72`):

$$B = \tfrac14\left[\overline{\mathrm{mAP50}} + \overline{\text{region recall}} + \overline{\text{area precision}} + (1-f)\right]$$

- Each bar is the mean over IndianFootpath val and HRP4K val.
- Region recall is the fraction of labelled damage regions touched by a prediction.
- Area precision is the fraction of predicted box area that lies on labelled damage.
- $f$ is the fraction of verified-clean WalkScapes sidewalk frames with any detection.

**Segmentation (Model 1).** Pixel IoU of the crosswalk class, pooled over all test pixels.

**Model 1 presence.** An image is positive when the crosswalk fraction $\ge t$, with $t = 0.005$. The crosswalk
fraction is the share of valid pixels with $p(\text{crosswalk}) \ge 0.5$. Recall and specificity are image-level.

**Model 2 PTL decision.** An image-level GO / STOP answer at confidence 0.40 (`results/signals/yolov8n_640_masked/README.md:37-40`):

- "lit accuracy" = correct answers / all lit-signal images;
- "reject rate" = images with no answer;
- "unsafe GO" = GO answered when the true signal is red.

**Event-consistency metrics** (spatial perception and LiDAR; `docs/decisions/0008-spatial-perception-interface.md:233-240`):

- **Eligible event.** A track becomes eligible for an announcement when all of these hold:
  - it is observed on this frame;
  - it is confirmed by 3 matches;
  - its path state is `in`;
  - its matched detection confidence is ≥ 0.35;
  - it is not a duplicate.
- **Continuity during misses**: the share of missed frames on which the object is still carried by its track.
- **ID switches**: the number of times one true object changes track identity.
- **Excess flips/min**: in / out path-state changes per minute beyond those in the truth.
- **Stale eligibility**: eligibility granted from a persisted or predicted (not observed) track. It must be 0.
- **Lead time**: time from first eligibility to the moment the camera height starts to change at the hazard.

## 6. Detection and segmentation results (per model)

### 6.1 Baseline (frozen two-model system, Model B: YOLOv8n 320 px, 4 classes)

Test set, 273 images (`results/baseline/infra_yolov8n_320/README.md:16-24`). Labels: M, Det; independence of the merged baseline test split was not audited in this review.

| class | P | R | AP50 | AP50-95 |
|---|---|---|---|---|
| all | 0.876 | 0.827 | **0.829** | 0.549 |
| aps_button | 0.697 | 0.649 | 0.598 | 0.200 |
| ped_walk | 0.986 | 0.921 | 0.927 | 0.648 |
| ped_dont_walk | 0.912 | 0.822 | 0.844 | 0.561 |
| crosswalk | 0.910 | 0.918 | 0.948 | 0.786 |

Size and speed: 3.1 M parameters, 8.6 GFLOPs, 1.3 ms/image on an RTX 5060 Ti.

### 6.2 Model 1: crosswalk segmentation

All rows are on the same `seg_v2` test set (`results/context/lraspp_mbv3_all_384_v2/README.md:31-53`;
`results/sweeps/2026-11-30_size_capacity/README.md:34-42`). Labels: M, Ind-P (see §0), Det.

| metric | v1, 384 | v2, 384 | v2, 512 (**selected**) | v2, 640 |
|---|---|---|---|---|
| pooled pixel IoU (1,172 images) | 0.638 | **0.861** | 0.856 | 0.858 |
| WalkScapes / FPV IoU | 0.776 / 0.898 | 0.777 / 0.901 | 0.773 / 0.881 | 0.800 / 0.913 |
| presence @0.005, WalkScapes: recall / specificity | 0.650 / 0.950 | 0.633 / 0.987 | 0.667 / 0.975 | 0.683 / 0.975 |
| presence @0.005, CeyMo (car view, unseen): recall / specificity | 0.065 / 0.942 | 0.447 / 0.983 | 0.504 / 0.978 | 0.610 / 0.904 |
| presence, PTL recall | 0.994 | 0.988 | 0.992 | 0.988 |
| CPU latency, batch 1 (desktop) | 15.2 ms | 16.8 ms | 27.7 ms | 36.7 ms |

Notes:

- The v1 column's WalkScapes / FPV IoU and presence values come from v1's own test report
  (`results/context/lraspp_mbv3_all_384/README.md:18-34`).
- Model 1 v1 alone, on its own 313-image test set, scores pooled IoU 0.864 (`results/context/lraspp_mbv3_all_384/README.md:18-22`).

### 6.3 Model 2: pedestrian signals and pushbuttons

mAP50 per test source (`results/signals/yolov8n_640_masked_v2/README.md:23-41`;
`results/sweeps/2026-11-30_size_capacity/README.md:12-25`). Labels: M, Ind-P (see §0), Det.

| test source | v1 n 640 | v2 n 640 | v2 **s 640 (selected)** | v2 n 832 | v2 s 832 |
|---|---|---|---|---|---|
| Roboflow ped-light | 0.791 | 0.792 | 0.793 | 0.794 | 0.817 |
| TLoNY (val, 23 images, tiny signals) | 0.149 | 0.183 | 0.268 | 0.291 | 0.319 |
| imagelable-a (`rf_pedtl`) | 0.045 | 0.896 | 0.911 | 0.893 | 0.925 |
| close-up pushbuttons | 0.692 | 0.705 | 0.759 | 0.706 | 0.705 |
| pole pushbuttons (29 images) | 0.000 | 0.636 | 0.799 | 0.705 | 0.633 |
| UCI (51 images, near-copies) | 0.373 | 1.000 | 1.000 | 1.000 | 1.000 |
| **PTL lit accuracy / reject rate** | 12.8 % / 87.2 % | 95.5 % / 4.1 % | **96.8 % / 2.9 %** | 95.9 % / 4.0 % | 96.6 % / 3.2 % |
| PTL unsafe GO, clean subset | 1 / 241 | 0 / 241 | 0 / 241 | 0 / 241 | 0 / 241 |
| parameters / GFLOPs | 3.0 M / 8.2 | 3.0 M / 8.2 | 11.1 M / 28.7 | 3.0 M / ~13.9 | 11.1 M / ~48.5 |

Caveats:

- The PTL gain is partly a same-collection domain match (`results/signals/yolov8n_640_masked_v2/README.md:48-50`).
- TLoNY is unsolved: the median signal is about 6 px at 640.

### 6.4 Model 3 detectors on the held-out test partitions

**3A, GuideCaneOD test, 2,294 images** (`results/hazards/phase4_final/README.md:59-108`). Labels: M, Ind-P, Det.

| metric | 3A v1 @640 | E1 @640 | **E7 @960 (selected)** |
|---|---|---|---|
| mAP50 [bootstrap 95 % CI] | 0.664 [0.649, 0.682] | 0.635 [0.620, 0.652] | **0.690 [0.676, 0.707]** |
| mAP50-95 (leakage-reduced, 2,171 images) | 0.401 (0.398) | 0.375 (0.379) | **0.425 (0.424)** |
| recall @0.25 | 0.738 | 0.710 | 0.768 |
| small-object AP50 (8,481 boxes) | 0.574 | 0.500 | 0.625 |
| pole / bollard / cone_barrel, mean AP50 | 0.770 | 0.739 | 0.807 |
| E7 − v1, mAP50, paired bootstrap | | | [+0.016, +0.036] |

Per class, E7 AP50 on test:

| class | AP50 | class | AP50 | class | AP50 |
|---|---|---|---|---|---|
| person | 0.783 | pole | 0.758 | stairs | **0.329** |
| two_wheeler | 0.616 | bollard | 0.804 | trash_bin | 0.728 |
| vehicle | 0.771 | cone_barrel | 0.858 | fire_hydrant | 0.730 |
| dog | 0.498 | barrier | 0.665 | tree | 0.740 |

The bootstrap covers test-sample variation only, not training-seed variation (one seed per configuration).

**E7 vs the runtime's COCO yolov8n**, 5 shared classes, test, AP50 (`results/hazards/phase4_final/README.md:114-123`):

| class | COCO @640 | COCO @960 | E7 @960 |
|---|---|---|---|
| person | 0.671 | 0.710 | **0.780** |
| vehicle | 0.586 | 0.661 | **0.767** |
| two_wheeler | 0.312 | 0.352 | **0.599** |
| fire_hydrant | 0.488 | 0.538 | **0.679** |
| dog | 0.689 | **0.703** | 0.531 |

This script differs from `val_3a.py` by up to 0.03 (`results/hazards/phase4_final/README.md:111-112`).

**3B surface damage, test** (`results/hazards/phase4_final/README.md:132-168`). Labels: M, Ind-P, Det.

| metric | 3B v1 | **E3 ep70 (selected)** | E4 ep30 |
|---|---|---|---|
| IndianFootpath (86 images) mAP50 | 0.407 | 0.372 | 0.377 |
| IndianFootpath region recall [Wilson 95 %] | 0.664 [0.574, 0.743] | 0.655 [0.565, 0.735] | 0.707 [0.618, 0.782] |
| IndianFootpath high-severity recall (42 regions) | 34 / 42 | 34 / 42 | 35 / 42 |
| IndianFootpath area precision | 0.352 | 0.354 | 0.338 |
| HRP4K (836 images) area precision | 0.376 | 0.472 | 0.310 |
| HRP4K undamaged images with a detection (300) | 12.7 % | 8.3 % | 5.0 % |
| RDD2022 region recall (supplementary) | 0.232 | 0.139 | 0.457 |

The report's own reading:

- "E3 and E4 are within the uncertainty of each other".
- The val high-severity advantage behind choosing E3 does not replicate.
- All three models predict 2.2–2.4× the labelled damage area.
- The sidewalk false-detection rate $f$ cannot be measured on test: no verified-negative test frames exist.

Source: `results/hazards/phase4_final/README.md:26-32`, `:160-164`.

**Leakage on the test partitions** (`results/hazards/phase4_final/README.md:36-55`):

- v2 models: 0 known links to test images.
- 93 GuideCaneOD test images are linked to 3A v1's training set.
- 30 are COCO train2017 images (lower bound: the COCO check covered 1.3 % of train2017).

**Validation-only results** (Dev, `results/hazards/phase4_campaign/README.md:73-121`):

- E7 val mAP50 0.665, $A$ 0.409.
- 3B $f$: 0.210 (v1) → 0.014 (E3) → 0.000 (E4).

Test and val numbers are not comparable: GuideCaneOD test scores 0.008–0.025 higher than val.

## 7. Model 3 spatial and temporal perception

**Method** (`results/hazards/spatial_v0/README.md:27-124`, `results/hazards/spatial_v1/README.md:46-108`,
`results/hazards/spatial_v2/README.md:35-85`, ADR 0008):

- **Distance.** A flat-ground pinhole model inverts the image position of the box's ground contact
  (`results/hazards/spatial_v0/README.md:27-41`):

  $$\frac{X}{h_c} = \frac{u/v}{\cos\theta}, \qquad \frac{Z}{h_c} = \frac{f/v - \sin\theta\cos\theta}{\cos^2\theta}$$

  - $(u, v)$ is the contact point in pixels relative to the principal point.
  - $f$ is the focal length in pixels and $\theta$ the camera pitch.
  - $h_c$ is the camera height.
  - $X$ and $Z$ are the lateral and forward ground distances.

  Distance is reported in camera heights, $d = Z/h_c$, and in metres only when ARKit or depth gives $h_c$.
- **Horizon.** A gravity horizon $l = K^{-\top} g$ from ARKit replaces the earlier vanishing-point horizon. $K$ is
  the camera intrinsic matrix and $g$ the gravity vector in camera coordinates.
- **Walking corridor.** $|X| \le k\,h_c$ with $k = 0.45$, where $X$ is the lateral offset. A 1.3 m camera gives
  ±0.6 m. Lookahead is 10 camera heights. Path state is in / out / uncertain, from the relevance range against the
  thresholds 0.3 / 0.6.
- **Walking direction** from VIO displacement over 1 s, valid at ≥ 0.3 m/s. It is held for 10 s when stationary,
  with σ growing 1°/s.
- **Tracking.**
  - IoU tracker with camera-motion compensation.
  - Alpha-beta prediction for mobile classes.
  - Re-link and duplicate-merge rules.
  - Confidence-weighted class vote over the last 15 detections.
  - Per-source trackers: a skipped run is not a miss.
- **Temporal rules.**
  - Persistence 1 s, with track statuses observed / persisted / predicted / expired.
  - Time to contact from a least-squares fit of $q = 1/d$ over 1 s.
  - 4 s cooldown per class group and side.

**Event-consistency results** (labels: M, Dev, Evt; synthetic data unless stated)

| experiment | metric | before | after | source |
|---|---|---|---|---|
| spatial v0 → v1, synthetic (7,008 in-corridor object-frames) | continuity during misses | 0 % | **97 %** | `results/hazards/spatial_v1/README.md:127-142` |
| | ID switches | 63 | **20** | same |
| | excess path flips / min | 20.9 | 16.5 | same |
| | tracks per object | 1.58 | 1.19 | same |
| spatial v1, animated still photos | continuity during misses | 0 % | 88.7 % | `results/hazards/spatial_v1/README.md:164-170` |
| spatial v2, class vote, synthetic | ID switches | 343 | 23 | `results/hazards/spatial_v2/README.md:141-142` |
| spatial v2, announcement gating at 15 % misses | announcements from stale tracks | 9 / min (naive rule) | **0** (gated rule) | `results/hazards/spatial_v2/README.md:178-183` |
| | in-path objects never announced | 0 | 0 | same |
| | first-announcement delay | 0.04 s | 0.29 s | same |
| model3 v1, frozen E7 / E3 + pre-merge, **independent animated split** (3 photos, 12 objects) | ID switches | 54 (v1 detectors) → 89 (E7) | **4** | `results/hazards/model3_v1/README.md:42-80` |
| model3 v1, scheduling | continuity when a skipped run is passed as "no detections" | 0.96 (correct) | 0.745 | `results/hazards/model3_v1/README.md:141-151` |

**Static-photo geometry** (M, Det-like; WalkScapes val, 224 photos; independent for 3A, **not independent for 3B E3**):

| metric | value | source |
|---|---|---|
| contact distance within 10 % of the labelled contact, E7 @0.35 | 0.861 | `results/hazards/model3_v1/README.md:106` |
| corridor obstacles found by E7 @0.35 (81 objects) | 68 % (73 % @0.25) | `results/hazards/model3_v1/README.md:93-111` |
| pitch error 1° → median distance error | 9.7 % | `results/hazards/spatial_v1/README.md:186-192` |

Latency of the spatial step (desktop):

- spatial v1: 3.1 ms with an IMU horizon, 13.8 ms with an RGB-only horizon (`results/hazards/spatial_v1/README.md:206-208`).
- Model 3 end to end (3A E7 + 3B every third frame + spatial): 17.5 ms on GPU, 29.5 ms on CPU (`results/hazards/model3_v1/README.md:176`).
- Swift component on the iPhone: 0.1 ms/frame ([ios] `results/ios/device_benchmark_v1/README.md:107-111`).

## 8. LiDAR geometry and RGB-D fusion

### 8.1 LiDAR level-change detector v1 (frozen `450bf90`)

**Method** (`results/hazards/model3_depth_v1/README.md:45-59`):

1. Take high-confidence ARKit depth points into a gravity-aligned frame.
2. Find the ground reference: the 25th percentile of the nearest 0.3 m of corridor points, 0.4–2.5 m ahead.
3. Build a 0.1 m height grid along the corridor.
4. A **drop** is a fall of ≥ 0.10 m at grade ≥ 0.35 within 0.6 m. The hidden-gap branch also accepts grade ≥ 0.2 out
   to 1.5 m.
5. A **rise** is 0.06–0.4 m with a flat top.
6. Keep components at least 0.3 m wide.
7. Output `elevation_drop` / `elevation_rise` as Model 3 source `lidar`.

Every threshold was set on the day walk (`frozen_baseline.json:2-4`).

**Walk results** (labels: M, Evt; day = Dev; night = held out for v1). Sources:
`results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md:20-37`; `results/hazards/model3_depth_v1/README.md:16-25`, `:96-111`.

| | day walk (14.1 min) | night walk (9.8 min) |
|---|---|---|
| descending stairs, LiDAR at 30 Hz | **1.83 s** before, edge 0.9 m | **1.70 s** before, edge 0.9 m |
| same at 15 Hz / 5 Hz | 1.77 s / 1.43 s | 1.60 s / 0.73 s |
| RGB 3A `stairs` on the visible descending flight | 1 of 450 frames | — |
| ascending stairs (rises) | none on the route | all 3 flights |
| kerbs at crossings | 3 events at 2 crossings | 7 events at 4 crossings |
| sidewalk events | 0 in 9.2 min | 15 in 6.1 min, **10 false** on a 17–21 % downhill |
| indoor / parking events | 0 / 1 (likely false) | 0 / 0 |
| outdoor ground reference found | 97.5 % | 99.1 % |
| ground height noise (median) | 1.6 mm | 1.6 mm |

Effect of the LiDAR rate on the day walk (`results/hazards/model3_depth_v1/README.md:96-101`):

| LiDAR rate | stair lead | second flight | kerb drop 713 s | kerb rise 721 s |
|---|---|---|---|---|
| 30 Hz | 1.83 s | yes | yes | yes |
| 15 Hz | 1.77 s | yes | yes | no |
| 10 Hz | 1.57 s | yes | no | no |
| 5 Hz | 1.43 s | no | no | no |

**v1 drop diagnostics** (`docs/decisions/2026-11-30-lidar-v2-slope-proposal.md:11-23`):

- Every false drop fires through the hidden-gap rule.
- Night downhill false drops: grade 0.20–0.21, largest fall 0.03–0.07 m.
- Real kerbs: grade 0.21, fall 0.15–0.24 m.

### 8.2 LiDAR v2: experimental downhill correction

Parameters and 13 acceptance criteria were **pre-registered** before any v2 code was written (commits `3a2ea8f`,
`ad7a849`; `docs/decisions/2026-11-30-lidar-v2-slope-proposal.md:94-133`). Both walks are development data for v2.

- **Iteration 1 fails S1.** Sparse far cells look like occlusion gaps, so drops remain on 20–30 % slopes at about
  2.7 m. It was not run on the walks (`docs/decisions/2026-11-30-lidar-v2-slope-proposal.md:141-144`).
- **Iteration 2** adds `gap_needs_steep`, registered before running (`:146-151`). Results:

| # | pre-registered criterion | result | measured |
|---|---|---|---|
| S1 | no drop on 15 / 20 / 25 / 30 % synthetic downhills | **FAIL** | 15–25 %: none; 30 %: drop at 2.0 m |
| S2 | 23 v1 fixtures unchanged | pass | |
| S3 | edges found by v1 still found within 0.3 m | pass | |
| D1 | day stair no later than v1 | pass | 1.83 s |
| D2 | day second flight and kerbs at 713 / 721 s kept | **FAIL** | 713 s kerb drop lost (gap fall 0.26–0.33 < 0.35) |
| D3 | no more day events on sidewalk / indoor / parking | pass | 0 / 0 / 1 |
| N1 | ≥ 8 of 10 night downhill false drops removed | pass | **10 of 10** |
| N2 | night stair no later than v1 | pass | 1.70 s / 1.60 s |
| N3 | rises unchanged | pass | |
| N4 | each night crossing with a v1 event keeps one | pass | 7 of 7 |
| N5 | no new events elsewhere | pass | |
| — | RGB events kept, no stale eligibility | pass | day 454 / 454, night 264 / 264, stale 0 |
| C | cost ≤ +10 % | pass | −0.3 % day, +0.2 % night |

Source: `results/hazards/model3_depth_v2/acceptance.json:6-56`. Verdict: "not a candidate as is; reported, not
adjusted" (`results/hazards/model3_depth_v2/README.md:13`). v2 is not deployed and not ported to Swift.

**⟨PENDING: LiDAR iteration 3.** Measure the fall across a gap relative to the fitted slope of the surface before it
(`results/hazards/model3_depth_v2/README.md:43-49`). Evaluate it on the held-out 1 December walks, once it is frozen.
No result exists.⟩

### 8.3 RGB-D fusion

- Fusion adds LiDAR tracks as a separate source next to RGB 3A / 3B. A `lidar` track that overlaps a 3A `stairs`
  track is marked as a duplicate (`docs/decisions/2026-11-30-lidar-level-change-handoff.md:42`, `:54`).
- **Measured (Dev / held-out-for-v1, Evt):** fusion never removed an RGB event:
  - day: 454 / 454 at every frame, 339 / 339 at the mobile rates (3A 15 Hz / 3B 5 Hz / LiDAR 15 Hz);
  - night: 264 / 264 and 182 / 182;
  - 0 stale eligibilities in every configuration (`results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md:35-36`).
- RGB-only vs fused on the stairs: RGB alone gave no usable stair warning on the day walk (1 of 450 frames), while
  LiDAR gave 1.83 s.

## 9. iPhone deployment and scheduling

**Device.** iPhone 16 Pro, iOS 27.0.1, ARKit world tracking at 1920 × 1440, 30 fps, with LiDAR depth
([ios] `results/ios/device_benchmark_v1/README.md:3`). Canonical image: portrait 1440 × 1920.

**Threading** ([ios] `deployment/ios/README.md:140-146`):

- The camera feeds a preview, the recorder and a one-slot inference mailbox. A newer frame replaces the waiting one
  and the replaced frame counts as "skipped".
- One serial worker runs the scheduled models in turn.
- The camera never waits for inference.

**Schedule (fixed, provisional, team-accepted; the adaptive scheduler is later work)**
([ios] `deployment/ios/README.md:218-221`; [ios] `docs/decisions/2026-11-30-ios-alerts-and-scheduler.md:30-39`):

| source | normal | crossing mode | status |
|---|---|---|---|
| 3A E7 736 × 960 | 15 Hz (every 2nd frame) | 15 Hz | M (benchmarked) |
| 3B E3 480 × 640 | 5 Hz (every 6th frame) | 5 Hz | M (benchmarked) |
| LiDAR geometry v1 | 30 Hz (15 Hz fallback) | same | M (device rates, indoor) |
| Model 1 LR-ASPP 512 | 3 Hz | 5 Hz | P: **on-device cost not measured** |
| Model 2 YOLOv8s 480 × 640 | 1 Hz | 7.5 Hz | P: **on-device cost not measured**, model provisional |

Crossing-mode hysteresis is **P**: enter on Model 1 fraction ≥ 0.005 or on a confirmed signal or button; leave 3 s
after the last evidence ([ios] `CrossingScheduler.swift:13-14`).

**Alerts on the phone** ([ios] `docs/decisions/2026-11-30-ios-alerts-and-scheduler.md:14-29`; [ios] `deployment/ios/DEMO.md:57-62`)

Each alert category has two separate rules:

- **Eligibility**: when the alert manager produces an alert.
- **Speech**: whether the speaker voices it.

Rules that apply to every category:

- Speech has a master switch in the panel, **off by default**.
- Only the 14 whitelisted phrases can be spoken; the speaker refuses any other text.
- An alert older than 1.5 s is dropped.
- Every alert is logged and shown in the developer panel, spoken or not.

Sources: [ios] `deployment/ios/PedAssist/Alerts/Speaker.swift:3-13`, `:43-47`;
[ios] `deployment/ios/PedAssist/Alerts/AlertManager.swift:24-34`, `:50-125`.

| category | eligibility (when an alert is produced) | speech policy | source |
|---|---|---|---|
| **Pedestrian signal** (WALK, DON'T WALK, signal uncertain) | Model 2 track with 3 hits; vote over 15 Model 2 runs, ≥ 70 % agreement, confidence ≥ 0.40, full window before committing. Used only when no pushbutton was seen in the last 2 s | **disabled**: `Speaker.signalSpeech = false`. Logged, shown and counted as `withheld`, **never spoken even with speech on**, until Model 2 (provisional) and the interpretation port are validated (team decision 2026-12-01) | `Speaker.swift:7-11`, `:43-47`; `AlertManager.swift:103-125`; [ios] `docs/decisions/2026-12-01-pr7-swift-integration-plan.md:3-6` |
| APS pushbutton ("Pedestrian button detected …") | Model 2 `aps_button` track, confidence ≥ 0.45; cooldown 6 s | spoken when speech is on (provisional scaffold interpretation) | `AlertManager.swift:33`, `:61` |
| Crossing ahead | Model 1 crosswalk presence, or a crossing-class Model 2 track; cooldown 20 s | spoken when speech is on | `AlertManager.swift:26`, `:50` |
| Vehicle (left / ahead / right) | observed 3A vehicle track, not a duplicate, box height ≥ 6 % of the image; once per track and direction | spoken when speech is on | `AlertManager.swift:74` |
| Person ahead | ADR 0008 eligibility: observed now, 3 hits, path `in`, confidence ≥ 0.35, not a duplicate; once per track | spoken when speech is on | `AlertManager.swift:83` |
| Previously detected person moved; crowded area ahead | moved from an observed in-path position; ≥ 4 people in the path (cooldown 10 s) | spoken when speech is on | `AlertManager.swift:79`, `:88` |
| Other obstacles (3A non-person / non-vehicle classes), stairs, LiDAR level changes, 3B surface damage | the same ADR 0008 eligibility is computed; newly eligible tracks are recorded as `unspoken` | **never spoken: no agreed phrase exists.** Candidate phrases are P (review pending); "Possible drop ahead" would stay disabled because of the downhill false drops | `AlertManager.swift:91-96`; [ios] `docs/decisions/2026-11-30-ios-alerts-and-scheduler.md:40-56` |

Two gating differences to note: the speaker withholds signal alerts specifically (keys beginning `signal`), while the
obstacle categories are never turned into phrases in the first place.

**Signal confirmation latency** is an analytical estimate (P), not measured: about 1.5 s in crossing mode, about 4.5 s
or more on the 1 Hz fallback ([ios] `docs/decisions/2026-11-30-ios-alerts-and-scheduler.md:57-67`).

**Models 1 / 2 interpretation layer** ([interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md`), status P:

- Signal-head tracking and a 1.2 s state window.
- WALK needs go for ≥ 0.3 s and ≥ 70 % of sightings, giving ≈ 0.4 s at 7.5 Hz.
- DON'T WALK needs 2 stop observations or a flashing hand.
- Tested on 12 synthetic signal scenarios, 4 crossing cases and a 300-frame schedule ([interp] `tests/models/test_interpretation.py`).
- **⟨PENDING: not run on real recordings⟩**

## 10. Core ML conversion and parity

**Conversion contract.** Float16 ML program, no quantization. Apple's NMS runs inside the model. The app default
compute units are `cpuAndNeuralEngine` ([ios] `deployment/ios/README.md:105-118`; [ios] `results/ios/device_benchmark_v1/README.md:52`).

**Pre-set tolerances** ([ios] `results/ios/coreml_fixture_check_v1/README.md:28-31`):

- class agreement 1.0;
- mean IoU ≥ 0.98;
- max |Δconf| ≤ 0.02;
- mask IoU ≥ 0.99.

**Accuracy after conversion** (labelled validation data; Dev for selection, but no tuning on it). Source:
[ios] `results/ios/input_shape_v1/README.md:38-51`; [ios] `results/ios/parity_nms_v1/README.md:50-56`.

| model, data | PyTorch reference | Core ML deployed export | Δ |
|---|---|---|---|
| 3A E7, GuideCaneOD val portrait 3:4 (341 images) | AP50 0.6329 (rectangular) | **0.6314** (736 × 960, all units) | −0.0015 [−0.0031, −0.0005] |
| 3A E7, GuideCaneOD val all (2,259) | 0.6530 | 0.6543 (square) | +0.0014 [−0.0039, +0.0062] |
| 3B E3, IndianFootpath + HRP4K val (932) | 0.3269 | 0.3276 (square) | +0.0008 [−0.0071, +0.0095] |

Every conversion difference is ≤ 0.0023 AP50 and ≤ 0.006 in P / R.

**Decision-level parity on walk frames** (day walk, 283 unlabelled frames; Dev). Source:
[ios] `results/ios/input_shape_v1/README.md:58-95`; [ios] `results/ios/parity_nms_v1/README.md:34-41`, `:63-66`.

| export | frames where Core ML matches the Python reference | 0.25-threshold crossings | mean (p95) \|Δconf\| |
|---|---|---|---|
| 3A E7 square 960 | ≈ 49 % (143 of 283 differ) | 245 of ~1,717 boxes | 0.047 (0.18) |
| **3A E7 camera-shaped 736 × 960** | **≈ 92 %** (22 of 283 differ) | 24 | 0.005 (0.013) |
| **3B E3 camera-shaped 480 × 640** | 280–281 of 283 (2 / 3 differ, CPU / all units) | 2 / 3 of 16 | 0.006 / 0.010 |

- Most of the square-export disagreement is the letterbox shape, not the conversion. The same PyTorch network with a
  square vs a rectangular letterbox: max |Δconf| 0.166 ([ios] `results/ios/coreml_fixture_check_v1/README.md:42-48`).
- Apple's NMS vs Ultralytics NMS: mean |Δconf| ≤ 0.0006, IoU 0.999.

**Models 1 and 2** (200 frames each from the 30 Nov walks; Dev). Source: [ios] `results/ios/models12_parity_v1/README.md:44-72`.

| model | measure | result |
|---|---|---|
| Model 1 LR-ASPP 512 (all units) | presence decision agreement @0.005 | 198 / 200 (the 2 flips are at PyTorch fractions 0.0045 and 0.0049) |
| | min mask IoU / confident pixel flips | 0.810 / 127 |
| Model 2 YOLOv8s 480 × 640 | boxes matched / mean IoU / max \|Δconf\| | 248 / 250, 0.974, 0.023 |
| | decided classes agree @0.40 | 199 / 200 frames |
| | images differing from Ultralytics `predict`, square vs camera-shaped | 60 / 200 vs **4 / 200** |

**Honest reading.** The pre-set tolerances are **not met**:

- E7 has max |Δconf| 0.36–0.74.
- Every export fails some limit on "all" compute units.
- Model 1 misses the mask-IoU limit; Model 2 misses the IoU and Δconf limits (small boxes).

The models were accepted for integration on the AP and decision-level evidence above, and the failures are recorded
as failures ([ios] `results/ios/input_shape_v1/README.md:77-79`; [ios] `results/ios/models12_parity_v1/README.md:53-55`, `:71-72`).

**Swift ports of the Python logic** (exact equality, Dev):

- LiDAR geometry: 24 / 24 geometry fixtures, 12 / 12 sequence fixtures, **8,577 / 8,577** real depth maps
  ([ios] `results/ios/lidar_v1/README.md:15-18`).
- Model 3 spatial component: 11 / 11 fixtures ([ios] `docs/decisions/2026-11-30-ios-runtime-integration.md:9-12`).
- Pose filter: 25,460 / 25,460 walk frames ([ios] `results/ios/pose_filter_v1/README.md:13-14`).

## 11. Real-world recording evaluation (development data only)

Both 30 November walks are development data for the current system. Nothing in this section is accuracy against
labels.

| measure (day walk unless stated) | value | labels | source |
|---|---|---|---|
| frames written / dropped / ARKit-missed | 25,460 / 0 / 0 | M | [ios] `results/ios/recordings_v1/README.md:34-49` |
| image ↔ gyroscope sync, drift | −2 ms, 0.28 ms/min | M | same |
| walking direction, VIO vs ARKit, median / p95 (day; night) | 1.6° / 6.2°; 1.9° / 6.9° | M | `results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md:25` |
| 3A eligibility events, outdoor (day; night) | 34.6 / min; 24.8 / min | M, Evt (not recall) | `results/hazards/model3_night_v1/README.md:104` |
| frames with any 3B detection (outdoor; indoor) | 6.0 %; 0.8 % | M | `results/hazards/model3_rgb_v1/README.md:61-70` |
| pose-filter replay: eligible events raw / reference / live | 454 / 456 / 448; 0 extra tracks | M, Evt | [ios] `results/ios/pose_filter_v1/README.md:23-37` |
| pose filter: frames with heading step > 10°, raw → live | 225 → 88 | M | same |
| mobile rates (15 / 5 Hz) vs every frame | 65 % of eligibility events matched; median first eligibility 0.48 s → 1.27 s | M, Evt | [ios] `docs/decisions/2026-11-30-ios-runtime-integration.md:107-109` |
| LiDAR events | §8.1 | M, Evt | |

Live demonstration check of the integrated build, 43 s indoors ([ios] `results/ios/device_benchmark_v1/README.md:107-111`):

- camera 30.0 fps;
- 3A 15.03 Hz, 3B 5.00 Hz;
- Model 3 component 0.1 ms/frame;
- 514 MB memory.

**⟨PENDING: independent real-world evaluation.** The 1 December morning walks (`20261201-074027`, `20261201-075216`)
are held out ([ios] `docs/decisions/2026-12-01-heldout-morning-walks.md:5-29`). They have not been accessed for this
report. Results: ⟨to be filled after a frozen candidate is evaluated⟩.⟩

**⟨PENDING: labelled iPhone frames.** Per-frame detection metrics on the phone need the 390-frame annotation
(`docs/datasets/MODEL3_ANNOTATION_PROTOCOL.md`).⟩

## 12. Computational performance

### 12.1 iPhone 16 Pro (measured, plugged in, indoors, static)

Single models, median inference (p95). Source: [ios] `results/ios/device_benchmark_v1/README.md:16-46`.

| model / input | "all" units | cpuAndNeuralEngine | end-to-end median | memory |
|---|---|---|---|---|
| 3A E7 960 × 960 | 25.2–26.2 ms (32.4–32.8) | 20.8 ms | 95–97 ms | 423–429 MB |
| **3A E7 736 × 960** | **18.2–18.3 ms** (23.9–25.1) | 18.3 ms | 87.4–87.5 ms | 389–391 MB |
| 3B E3 640 × 640 | 7.8–8.2 ms | 8.2 ms | 76.6–77.0 ms | 292–300 MB |
| **3B E3 480 × 640** | 8.4–8.8 ms | 8.2 ms | 77.3 ms | 306–326 MB |

Notes on the single-model table:

- End-to-end ≈ 60 ms capture-to-inference floor + compute ([ios] `results/ios/device_benchmark_v1/README.md:31-33`).
- The camera-shaped E7 is 29 % faster in inference than square.
- cpuAndGPU stalled the camera: 26–28 fps, ARKit frames missed.

Deployed pair, 3A 15 Hz + 3B 5 Hz ([ios] `results/ios/device_benchmark_v1/README.md:56-89`):

| segment | 3A median (p95) | 3B median | achieved rates | skipped | thermal |
|---|---|---|---|---|---|
| camera-shaped, LiDAR on | 22.1 ms (25.0) | 6.6 ms | 14.99 / 5.00 Hz | 0 | serious |
| **camera-shaped, sustained 5 min** | **20.5 ms (24.4)** | 7.1 ms | 15.00 / 5.00 Hz | 0 | fair |
| square, LiDAR on | 28.8 ms (31.8) | 6.6 ms | | 0 | serious |

- The serial worker is busy about 46 %.
- LiDAR capture costs nothing measurable.
- With no rate limit, the camera is starved to about 1 fps.
- Thermal state was never critical.

LiDAR geometry on the phone ([ios] `results/ios/lidar_v1/README.md:29-41`):

- 1.19 ms mean at 30 Hz (3.6 % of one core); 1.76 ms at 15 Hz.
- 0 ARKit misses while 3A / 3B held 15 / 5 Hz.
- Desktop Python takes 9.6 ms mean.

### 12.2 Desktop (RTX 5080 / CPU)

| model | GPU mean (p95) | CPU mean (p95) | source |
|---|---|---|---|
| 3A E1 @640 | 5.42 ms (6.45) | 10.36 ms (12.12) | `results/hazards/phase4_campaign/README.md:139-147` |
| 3A E7 @960 | 6.51 ms (7.87) | 17.36 ms (23.69) | same |
| 3B E4 @640 | 4.83 ms (5.54) | 10.07 ms (13.53) | same |
| Model 1 LR-ASPP 384 / 512 / 640 | 4.5 / 4.38 / 4.49 ms | 16.8 / 27.7 / 36.7 ms | `results/sweeps/2026-11-30_size_capacity/README.md:34-42`, `context_*_eval_presence.json:110-111` |
| Model 3 end to end (E7 + 3B every 3rd frame + spatial) | 17.5 ms/frame | 29.5 ms/frame (4 threads) | `results/hazards/model3_v1/README.md:176` |

Model sizes:

- 3A / 3B YOLOv8n: 3.14 M parameters, 8.8 GFLOPs at 640, 19.7 at 960.
- Model 2 YOLOv8s: 11.1 M parameters, 28.7 GFLOPs.
- LR-ASPP: 3.2 M parameters.

Sources: `results/hazards/3a_vs_coco_v1/README.md:92-95`; `results/sweeps/2026-11-30_size_capacity/README.md:12-25`.

**⟨PENDING: four-network + LiDAR pipeline benchmark on the iPhone.** The script `deployment/ios/pipeline_bench.sh`
and the report `pipeline_report.py` exist on [ios] (`ac981fa`), with no results. Phases: each network alone, normal
rates, crossing rates, 600 s sustained.⟩

**⟨PENDING:** further iPhone measurements:

- Models 1 / 2 on-device latency;
- unplugged runs;
- outdoor walking runs;
- runs longer than 5 min.

Source: [ios] `results/ios/device_benchmark_v1/README.md:102-111`.⟩

**Not measured:** Coral Edge TPU and INT8 latency (`results/sweeps/2026-11-30_size_capacity/README.md:49`).

## 13. Failed experiments (reported as failures)

| experiment | outcome | source |
|---|---|---|
| 3B via Canny edge proposals + classifier | HRP4K val recall@0.25 = 0.019; "Not worth pursuing" | `results/hazards/proposals_hrp4k_v1/README.md:21-51` |
| 3B v1 transfer to ProjectSidewalk | point-hit recall 0.040 vs chance 0.030 | `results/hazards/3b_surface_damage_v1/README.md:104-109` |
| E2, no mosaic | −0.025 $A$ vs E1 | `results/hazards/phase4_campaign/README.md:35` |
| E5, one unified 13-class model (would halve latency) | no candidate passed the pre-registered minimums (best $A$ 0.3296 < 0.3314) | `results/hazards/phase4_campaign/PLAN.md:171-174` |
| E6, 3A + ROD + COCO data | missed its criterion: dog AP50 0.528 (needs 0.701), fire_hydrant 0.578 (needs 0.625) | `results/hazards/phase4_campaign/PLAN.md:175-176` |
| E3 pre-registered criterion "IndianFootpath area precision ≥ 0.31" | measured 0.307; the reports do not call this out | `PLAN.md:125`; `results/hazards/phase4_campaign/README.md:113` |
| E4 criterion "high-severity recall above E3" | 0.741 < 0.815 (val) | `results/hazards/phase4_campaign/README.md:112` |
| 3A at 640 px | nothing beat 3A v1 on val or test | `results/hazards/phase4_final/README.md:18-21` |
| E7 without pre-merge | NMS 0.7 tripled ID switches | `results/hazards/model3_v1/README.md:57` |
| Re-identification by image position; width prior for long objects | removed / rejected (width prior misses 96.5 % of objects across the path) | `results/hazards/spatial_v2/README.md:122-130`, `:186-188` |
| LiDAR v1 hidden-gap rule on steep downhill | 10 false drops at night | `results/hazards/model3_night_v1/README.md:72`, `:118` |
| LiDAR v2 iterations 1 and 2 | fail S1 / S1 + D2 | §8.2 |
| Model 2 masked loss under mosaic | only the first mosaic tile's source mask is applied to all 4 tiles: unlabelled classes are trained as background and some positives get no class gradient. Affects v1, v2 and every sweep run | `docs/decisions/2026-11-29-masked-loss-note-for-model2.md:23-38` |
| Core ML parity tolerances | not met (§10) | [ios] `results/ios/parity_nms_v1/README.md:63-66` |
| iPhone cpuAndGPU and unlimited rates | camera stalls (26–28 fps; ≈ 1 fps when saturated) | [ios] `results/ios/device_benchmark_v1/README.md:41-52`, `:78-83` |

## 14. Known limitations

- **No ground truth on real walks.** Walk results are event counts and lead times, not accuracy. Thresholds for
  LiDAR v1 were set on a single walk.
- **Short warning distance.** About 1.8 s, or 0.6–1 m. Stairs are not found from 3 m. Nothing is claimed below about
  6 cm. One flight gives 2–3 events (`results/hazards/model3_depth_v1/README.md:157-166`).
- **Downhill false drops** (LiDAR v1). The drop phrase is disabled on the phone.
- **Stairs from RGB are weak:** E7 stairs AP50 0.329 on test; 1 of 450 frames on the real flight.
- **Dog** is worse than COCO; **two_wheeler** regresses on test vs 3A v1.
- **3B boxes over-cover damage** by 2.2–2.4×. There is no verified-negative test set, and 3B adoption is still
  conditional (ADR 0005).
- **Model 2 is provisional:** masked-loss retrain pending; TLoNY-size signals unsolved. Signal speech is withheld on
  the phone.
- **Single training seed** per configuration. Bootstrap intervals cover test sampling only.
- **Desktop vs device.** Desktop latencies do not transfer. The iPhone numbers are indoor, plugged in, ≤ 5 min.
- **Privacy.** Walk imagery is private, and faces and plates are not blurred (`results/hazards/model3_depth_v1/README.md:7`;
  [ios] `results/ios/recordings_v1/annotations.json:30-38`). Check this before showing any walk frame in the presentation.
- **Licences.** WalkScapes and GuideCaneOD are non-commercial; FPV is undocumented
  (`docs/datasets/DATASET_REPORT.md` §12).

## 15. Pending experiments (placeholders)

| item | status | where the result will go |
|---|---|---|
| Held-out evaluation on the 1 December morning walks (next LiDAR candidate) | ⟨PENDING: no frozen candidate yet⟩ | `results/hazards/model3_depth_v*/` |
| LiDAR iteration 3 (slope-relative gap fall) | ⟨PENDING: proposed only⟩ | same |
| Four-network + LiDAR pipeline benchmark on the iPhone | ⟨PENDING: script only⟩ | [ios] `results/ios/` (no folder yet) |
| Models 1 / 2 on-device latency | ⟨PENDING⟩ | same |
| Model 2 retrain with corrected masked loss | ⟨PENDING: Lola's decision / in progress⟩ | `results/signals/` |
| Models 1 / 2 interpretation on real recordings | ⟨PENDING⟩ | [interp] |
| Integrated system evaluation (all subsystems, alerts) | ⟨PENDING: "has not been done"⟩ | `docs/decisions/2026-11-30-model3-deployment-handoff.md:108-111` |
| 390-frame walk annotation → per-frame detection metrics on iPhone frames | ⟨PENDING⟩ | `results/hazards/` |
| Outdoor on-device LiDAR verification; unplugged / long runs | ⟨PENDING⟩ | [ios] `results/ios/lidar_v1/README.md:57-59` |
| ADR 0009 shared external evaluation partition | ⟨PENDING: Proposed⟩ | `data/manifests/eval_external_v1.csv` |
| Confirmation by time instead of match count | ⟨PENDING: proposed⟩ | ADR 0008:244 |

## 16. Figures and demonstration clips

**Committed figures (ready to use)**

| path | shows | best slide |
|---|---|---|
| `docs/datasets/figures/inventory_splits.png` | photos per dataset and official split | datasets |
| `docs/datasets/figures/official_split_leakage.png` | official eval images linked to train | datasets / leakage |
| `docs/datasets/figures/lighting_bins.png` | luma bins per dataset (night scarcity) | datasets |
| `docs/datasets/figures/box_size_ecdf_640.png` | box short side at 640 px; TLoNY signals mostly < 8 px | Model 2 limitations |
| `docs/datasets/figures/class_distributions.png`, `prepared_traffic_signals.png`, `prepared_crossing_presence.png` | class counts, prepared Model 1 / 2 data | datasets (backup) |
| `results/baseline/infra_yolov8n_320/BoxPR_curve.png`, `val_batch0_pred.jpg` | baseline PR curves, example predictions | baseline |
| `results/signals/yolov8n_640_masked_v2/val_batch0_pred.jpg`, `BoxPR_curve.png` | Model 2 v2 predictions / PR (Ultralytics plots understate masked models) | Model 2 |
| `results/hazards/obstacles_pretrained_v0/examples_640.jpg` | COCO yolov8n missing a bollard, fallen sign and stairs | motivation for 3A |
| `results/hazards/phase4_campaign/E7_3a_v2_mosaic_960/results.png` (and E1–E6) | training curves | training methodology |
| `results/hazards/ground_proposals_v0/figures/poland_1_000099.jpg`, `results/hazards/proposals_hrp4k_v1/valid_default/failures.jpg` | why edge proposals failed | failed experiments |
| `results/hazards/spatial_v0/figures/in_vs_out.jpg`, `near_vs_far.jpg`, `uncertain.jpg` | path relevance, distance bands, uncertain contacts | spatial perception |
| `results/hazards/spatial_v0/figures/motion_poland_000191_tilt.jpg` | vanishing-point horizon failure (crane scene) | limitations / why gravity horizon |
| `results/hazards/spatial_v1/figures/synthetic_crossing_120.jpg`, `synthetic_scan_120.jpg` | tracks persisting through misses; head scanning | temporal perception |
| `results/hazards/spatial_v1/figures/real_walk_045.jpg` | 3A + 3B on an **animated still photo** (not a real walk, despite the name) | spatial perception |
| `tests/fixtures/model3_depth/stairs_down_at_1.5m_depth.png`, `kerb_down_0.12m_at_1.5m_depth.png`, `slope_down_20pct_depth.png` | synthetic LiDAR depth fixtures | LiDAR method / v2 S1 |

No LiDAR, depth-map, night or real-walk images are committed (`results/hazards/model3_depth_v1/README.md:7`).

**Demonstration clips (git-ignored `artifacts/`, not in the repository)**

| path (relative to a worktree) | shows | status |
|---|---|---|
| `artifacts/hazards/spatial_v1/demo/demo_synthetic_crossing.mp4` | synthetic crossing: people, bicycle, dog; stale boxes during misses | rendered on the Model 3 development machine by `models/hazards/experiments/spatial_demo.py` |
| `artifacts/hazards/spatial_v1/demo/demo_synthetic_scan.mp4` | head scanning with a known walking direction | same |
| `artifacts/hazards/spatial_v1/demo/demo_synthetic_street.mp4` | railing and parked cars (long-object limitation) | same |
| `artifacts/hazards/spatial_v1/sequences/demo_poland_3_000143.mp4` | real 3A + 3B on an animated still photo (public WalkScapes image, CC BY-NC) | rendered by `models/hazards/experiments/spatial_sequences.py` |
| `artifacts/recordings/overlays/20261130-151440_320-345.mp4` | day walk, descending stairs at 327–339 s, Core ML 3A / 3B boxes and LiDAR v1 boxes | ⟨NOT RENDERED here. Tool: [ios] `deployment/ios/render_overlay.py:6-8`. Contains private walk imagery⟩ |
| clip cutter | any time range of a recording | [ios] `deployment/ios/recording_clip.py` (`--start --end --out artifacts/recordings/clips/<name>`) |
| live demo | the app's "Demo 3A 15 Hz + 3B 5 Hz" preset; tag `ios-demo-2026-11-30` | build in `artifacts/builds/ios-demo-2026-11-30/`; profile valid until 7 Dec 2026 ([ios] `deployment/ios/DEMO.md:10-12`) |

Slide-ready table: [ios] `results/ios/device_benchmark_v1/table.md`.

## 17. Documentation inconsistencies to resolve before the slides

| item | conflict | sources |
|---|---|---|
| Architecture status | `ARCHITECTURE.md` says iPhone "not started", depth and scheduler "Open"; later records supersede it | `ARCHITECTURE.md:65`, `:68`, `:133` |
| LiDAR demo rate | 30 Hz (current code and decision) vs 15 Hz in older text | [ios] `AppModel.swift:309-315`; [ios] `results/ios/lidar_v1/README.md:34`, `:53` |
| "Held-out" night walk | held out for v1 thresholds only; development data for v2 and the current system | `results/hazards/model3_night_v1/README.md:4`; [ios] `docs/decisions/2026-12-01-heldout-morning-walks.md:28-29` |
| Day-walk ARKit jumps | 132 vs 133 | [ios] `docs/decisions/2026-11-30-night-walk-handoff.md:33` vs `results/ios/recordings_v1/README.md` |
| Model 1 v1 best epoch | 29 in the README vs epoch 24 holding the maximum in `history.csv` | `results/context/lraspp_mbv3_all_384/README.md:4`; `history.csv:25` |
| Sweep "best epoch" for s640 / n832 | chosen by mAP50 (108 / 97), whereas v1 / v2 use mAP50-95; the handoff metadata (0.513 / 0.295) matches epoch 116 | `results/sweeps/2026-11-30_size_capacity/README.md:12-25`; [ios] `results/ios/models12_parity_v1/README.md:22` |
| YOLOv8n size | 3.1 M / 8.6 GFLOPs (v1) vs 3.0 M / 8.2 (sweep) | `results/signals/yolov8n_640_masked/README.md:5`; sweep README:12-25 |
| iOS README status | still says "foundation, not run on a real iPhone"; Model 2 IoU 0.7 (now 0.45) | [ios] `deployment/ios/README.md:3-18`, `:106` |
| Baseline-vs-proposal | lists PTL baseline and size runs as "pending" (as of 28 Nov) | `docs/proposal/baseline_vs_proposal.md:39-42` |

## 18. Source index

Short names used in this report:

| short name | path |
|---|---|
| Phase 4 final (Ind-P test) | `results/hazards/phase4_final/README.md`, `frozen_manifest.yaml`, `bootstrap_3a_test.json` |
| Phase 4 campaign (val, pre-registration) | `results/hazards/phase4_campaign/README.md`, `PLAN.md` |
| Model 3 integration | `results/hazards/model3_v1/README.md` |
| Spatial | `results/hazards/spatial_v0/`, `spatial_v1/`, `spatial_v2/` READMEs; ADR 0008 |
| LiDAR v1 / v2 | `results/hazards/model3_depth_v1/`, `model3_depth_v2/` (`acceptance.json`, `cost.json`); `docs/decisions/2026-11-30-lidar-v2-slope-proposal.md` |
| Day / night | `results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md`, `results/hazards/model3_night_v1/README.md`, `results/hazards/model3_rgb_v1/README.md` |
| Model 1 | `results/context/lraspp_mbv3_all_384{,_v2}/` |
| Model 2 | `results/signals/yolov8n_640_masked{,_v2}/`; `docs/decisions/2026-11-29-masked-loss-note-for-model2.md` |
| Sweep | `results/sweeps/2026-11-30_size_capacity/` |
| Datasets | `docs/datasets/DATASET_REPORT.md`, `results/hazards/dataset_audit_v1/`, `results/hazards/ground_audit_v1/` |
| iPhone | [ios] `results/ios/{device_benchmark_v1,input_shape_v1,parity_nms_v1,models12_parity_v1,coreml_fixture_check_v1,lidar_v1,pose_filter_v1,recordings_v1}/`; [ios] `deployment/ios/README.md`, `DEMO.md` |
| Interpretation | [interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md`, `tests/models/test_interpretation.py` |
