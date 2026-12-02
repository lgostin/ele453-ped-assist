# PedAssist: consolidated technical results (ELE 453/653 final presentation, Thursday 3 December 2026)

Compiled 2026-12-01 from the committed documentation, experiment reports and decision records. It was first compiled
in the morning, at `4f926e9`, and revised in the afternoon with the LiDAR v3 / v4 iterations, the held-out morning
walks, the integrated iPhone benchmark and the iPhone 14 Pro check. It was revised again in the evening with the
Model 2 retrain (`feat/signals-v3-anchor-loss`) and the team decisions listed in §0. Nothing here is a new measurement. Every number is
copied from the file cited next to it. Missing results are marked **⟨PENDING⟩**, and claims the evidence does not
support are listed in §19. Neither is estimated.

## 0. How to read this report

**Where the sources are.** Every citation is `path:line` at one of the source commits below. Paths are relative to the
repository root. Branches keep moving, so cite and read by commit hash, not branch name:
`git show <commit>:<path>`.

| tag | source commit (exact) | branch at review time | contents |
|---|---|---|---|
| (none) | `6b17ac94cbd1a04b58f759a0bfb4b870e8061173` | `origin/feat/model3-rgb-baseline` | datasets, Models 1–3 training and evaluation, spatial perception, LiDAR v1–v4, held-out morning walks |
| **[ios]** | `ac981fabf01c2dde76f7ec44983f11a87839ed1c` | `origin/feat/ios-deployment`, morning review | iPhone app, Core ML export and parity, first device benchmarks, recordings. Kept for the citations made at that commit |
| **[ios2]** | `2c0b34b76796025b9a1a20798e8de4ac552c0cdc` | `origin/feat/ios-deployment`, afternoon review (7 commits beyond `ac981fa`, not merged) | integrated four-network + LiDAR benchmark, iPhone 14 Pro check, strict vs application-level parity, current panel and demo build |
| **[interp]** | `137b3ba3cec7674e17806ecf6328394710c3d80b` | `origin/feat/interpretation-m12` (no new commits since the morning) | Models 1 / 2 interpretation layer (Python reference) |
| **[viz]** | `a244a67b60f1d15eb52442a766454297caa9551c` | `feat/offline-visualization`, **local only: not on `origin`** | offline walk viewer, annotated clip export, clip list |
| **[sig3]** | `b9038233929d8fcb7f1968e9e17047ac1b63f756` | `origin/feat/signals-v3-anchor-loss` (2 commits beyond `7ea4908`, not merged; the training option is `2e0b05e840f0f3cc3dbaa19ce6643dfa5817c2ea`) | Model 2 retrain with the corrected class-loss mask and mosaic off; evaluation and recorded outcome |

**PR #7** (the Models 1 / 2 interpretation): its head on GitHub at the evening fetch was `137b3ba`, the [interp]
commit above. The revised implementation awaiting code review is therefore not yet visible on `origin`, and nothing in
this report describes it.

The unlabelled tag moved from `7b7fb2a` (morning) to `6b17ac9`. Between them, the only existing file modified is
`models/hazards/experiments/model3_depth_detect.py`; the other 69 changed files are new. So every unlabelled citation
made at `7b7fb2a` reads the same at `6b17ac9`. [ios] citations stay at `ac981fa`, because `DEMO.md`, `README.md` and
`results/ios/models12_parity_v1/README.md` were rewritten after it; new [ios] material is cited at [ios2].

**Other branches reviewed.** After `git fetch` on the afternoon of 1 December, none of these had new commits. Each was
already an ancestor of `7b7fb2a`, so its content is covered by the first row:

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

**Team decisions of 1 December 2026.** The team communicated these for this report. None of them is yet recorded in
`docs/decisions/` on any branch, and several branch documents still describe them as open (§17).

| decision | status | what remains unvalidated |
|---|---|---|
| Model 2: keep the original checkpoint `yolov8s_640_masked_v2`; the retrained v3 candidate is not adopted (§6.3) | decided | the original checkpoint still carries the masked-loss training error |
| Adaptive execution rates (Model 1 3 / 5 Hz, Model 2 1 / 7.5 Hz; 3A 15, 3B 5, LiDAR 30 Hz) | approved, implemented and benchmarked (§9, §12.1) | whether they help at real crossings |
| Crossing-mode exit after 3 s without evidence | approved as an interface decision | integration validation. The entry conditions are not covered by this approval |
| LiDAR v1 as the demonstration baseline; v2, v3, v4 and the hybrid H frozen | decided: every experimental alternative is **rejected for deployment** (§8.2.5) | — |
| Models 1 / 2 interpretation architecture | approved in principle | PR #7's revised implementation awaits code review; the phone still runs the scaffold |
| Pedestrian signal speech | stays **disabled** (`Speaker.signalSpeech = false`) | — |

**Publication check.** This report contains:

- no credentials;
- no recording imagery (walk sessions appear only as session IDs);
- no device identifiers (the source READMEs give partial UDIDs; they are left out here);
- no absolute machine paths; local media are named relative to a worktree's git-ignored `artifacts/` or the data
  root's `derived/`.

No recording, contact sheet, rendered clip or event frame was opened for this report: the held-out results below are
read from the committed result files only, and the clips in §16 are listed by file name.

**Frozen references cited:**

- LiDAR v1 baseline: `450bf90d4c00e144cad3c09a8056748fda086ed5`, tag `lidar-dev-baseline-v1`.
- Model 3 selection freeze, committed before the test partitions were opened:
  `996fa09009f91a3dc82bffd0645b1e53f9b23917`.
- LiDAR registrations, each committed before its code:
  - v2: `3a2ea8fd6de254b0865df072d674ec7049775b34`;
  - v3: `b831dccbf11a2e84ac4585f39aeddfbc1b2603ce`;
  - v4: `007899058b27c1afa9629479bd46c9297b366064`.
- LiDAR v1–v4 frozen for the held-out comparison, with the protocol amendment:
  `8d7b07fc82ac8c8042e3f1197a258453f049ef84`.
- Held-out scene segments, committed before any detector ran on the morning walks:
  `8c768f955b691b0d79b97b2197d9c20a3e34f275`.
- Held-out results: `20607bdfbf261e3c01d12d82b5640c67811d5805`. Final freeze of all four versions: `6b17ac9` (above).
- Benchmarked iPhone build: `8cce2ce9c33a3083ed4c8fd7c617476e3a129d12`. Current demonstration build:
  `ea8c291d1beecd1f041e794ffa51a6da4037f20a`. Between them only the panel and the screen-awake rule changed
  (`AppModel.swift`, `DiagnosticsPanel.swift`); no inference, scheduling or perception code.

**Labels used in every table**

| label | meaning |
|---|---|
| **M** | measured: the number was computed by a run that is recorded in the repository |
| **P** | proposed, pre-registered or planned: written down, not measured (or a configuration not yet agreed) |
| **A** | assumption or analytical estimate: reasoned, not measured (for example an explanation the source marks "not investigated") |
| **Dev** | development data: used for design, tuning or selection, so it is optimistic |
| **HO** | held-out real recording: frozen versions run once after freezing, never used for design. There is no ground truth, so it carries only Evt results |
| **Ind-P** | **partially verified independence**: held out from training and selection and opened once after the freeze, with leakage checked against the known training sources, but some contamination is unquantified (see the independence table below) |
| **Ind-V** | **fully verified independence**: no result in this report qualifies (see below) |
| **Det** | detection or segmentation metric, per image or per box, against labels |
| **Evt** | event-consistency metric: behaviour of tracks, eligibility events or announcements over time |
| **Func** | functional validation: the system runs, holds its rates and produces outputs. Says nothing about whether the outputs are right |
| **Acc** | accuracy validation: outputs compared against labels or against a reference implementation |

**Data roles and degree of independence**

| data | role | what is verified | what is not |
|---|---|---|---|
| Public validation splits | Dev | — | used for checkpoint and model selection |
| 3A test, GuideCaneOD (2,294 images) | **Ind-P** | the selection was committed in `996fa09` before opening. v2 models: 0 group links to test images. 93 images linked to 3A v1's training data and 30 confirmed COCO train2017 images are reported; the "leakage-reduced" subset removes them | COCO overlap was compared against only 1,581 downloaded images (1.3 % of train2017), so the 30 are a lower bound. The leakage-reduced partition is "reduced, not clean". The report calls the partitions "not fully independent" (`results/hazards/phase4_final/README.md:34-56`) |
| 3B test: IndianFootpath (86), HRP4K (836), RDD2022 (336) | **Ind-P** | 0 links to any training set under the global leak-group rule | the same partial COCO check applies. There is no verified-negative test set, so the false-detection rate $f$ is unmeasurable on test (`results/hazards/phase4_final/README.md:160-164`) |
| Models 1 / 2 test splits (official or regrouped by leak group; `clean_eval` subsets) | **Ind-P** | within-source leakage controlled (`docs/datasets/DATASET_REPORT.md:256-284`, `:392-398`). 802 `rf_pedtl` photos removed as copies of PTL val / test | test sets were evaluated by the developer, not frozen in advance like Model 3's. The same Model 2 test lists chose the size (sweep) and decided v2 vs v3 (§6.3), so for Model 2 they are also selection data. The cross-dataset partition of ADR 0009 is Proposed, not implemented. The PTL gain is "partly same-collection domain match" (`results/signals/yolov8n_640_masked_v2/README.md:48-50`) |
| CeyMo and PTL for Model 1 presence ("unseen" datasets) | **Ind-P** at dataset level | never used in Model 1 training | no frozen protocol; thresholds were reported at several values |
| WalkScapes val, 224 static photos (spatial geometry) | **Ind-P for 3A only** | not used to train or select 3A | used as 3B E3 negatives, so **not independent for 3B**; also used while designing the spatial geometry (`docs/decisions/0008-spatial-perception-interface.md:189-193`) |
| Animated-photo "indep" split (3 photos, 12 objects) | **Ind-P for the pre-merge choice only** | evaluated once (`results/hazards/model3_v1/README.md:11`, `:188`) | tiny; animated still photos, not video |
| Synthetic scenes and depth fixtures | Dev, exact ground truth | — | built to test the design |
| Day walk `20261130-151440` | Dev | — | every LiDAR v1 threshold was set on it (`results/hazards/model3_depth_v1/frozen_baseline.json:2-4`) |
| Night walk `20261130-185958` | held out **for LiDAR v1 thresholds only**; Dev for LiDAR v2–v4 and for the current system | v1 was run on it once after freezing | no labels; a different route and lighting from the day walk (`results/hazards/model3_night_v1/README.md:4`; `docs/decisions/2026-11-30-lidar-v2-slope-proposal.md:92`) |
| Morning walks `20261201-074027` (8.0 min, 542 m), `20261201-075216` (4.8 min, 344 m) | **HO** for LiDAR v1–v4 and for the frozen RGB E7 / E3 | every file matched its SHA-256 manifest. The versions were frozen at `8d7b07f` and run once. Scene segments were committed at `8c768f9` before any detector ran. Nothing was tuned afterwards (`results/hazards/model3_heldout_v1/README.md:3-17`; `run_info.json`) | **no ground truth**. Segments and event judgements are the developer's own, made with each version's boxes drawn, so they are not blind (`event_judgements.json`). The comparative protocol was adopted after the development results were known, though before any held-out data was read (`docs/decisions/2026-12-01-heldout-comparative-amendment.md:3-7`). The hill reaches only −16 % grade, so it does not exercise v1's slope failure. There is **one** descending stair. The walks are now used up: a later iteration needs new data |
| Evening return walk, 1 December | intended as a further independent session | — | not used by any result; its status is not documented beyond "stays a separate independent session" (`docs/decisions/2026-12-01-heldout-comparative-amendment.md:24-25`) |

**No result in this report reaches fully verified independence (Ind-V).** The strongest labelled evidence is the
Model 3 test partitions, which are Ind-P. The morning walks are the only independent real-world data, and they carry
event observations only.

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
| 9 | iPhone 16 Pro, **all four networks + LiDAR**, crossing-mode rates, sustained 10 min | every source at its nominal rate (3A 15.00, 3B 5.00, Model 1 5.00, Model 2 7.50, LiDAR 29.98 Hz); 0 failed runs; worker 42 % busy; 12 of 18,210 frames skipped; thermal `serious`, never `critical` (plugged in, charging) | M, Func | [ios2] `results/ios/pipeline_benchmark_v1/README.md:35-39`, `:50`, `:59-75` |
| 10 | Core ML vs PyTorch, 3A E7 camera-shaped export, portrait val | AP50 0.6314 vs 0.6329 (Δ −0.0015 [−0.0031, −0.0005]) | M, Dev, Det, Acc | [ios] `results/ios/input_shape_v1/README.md:46` |
| 11 | Swift ports reproduce Python exactly | LiDAR 8,577 / 8,577 depth maps; pose filter 25,460 / 25,460 frames | M, Dev, Acc (against the reference) | [ios] `results/ios/lidar_v1/README.md:18`; [ios] `results/ios/pose_filter_v1/README.md:13-14` |
| 12 | **LiDAR v1, held-out morning walk**, short descending stair | eligible **2.53 s** before the descent (2.23 s at 15 Hz), edge 1.8 / 1.6 m. Ascending stair, kerb rise and indoor step all found. 0 continuous-slope false drops on a hill of at most −16 % | M, HO, Evt (one stair case; no ground truth) | `results/hazards/model3_heldout_v1/README.md:36-49` |
| 13 | LiDAR slope corrections v2 → v4, pre-registered | development: v4 passes **13 of 15** and removes every synthetic and night slope false drop. **No version qualifies**: v4 warns 0.26–0.30 s later on development stairs, and **misses** the held-out stair that v1 warns of 2.5 s ahead. v1 stays deployed | M, Dev + HO, Evt | `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:32-56`, `:113-123` |
| 14 | iPhone 14 Pro, second device | installs, loads all four networks + LiDAR, holds the normal rates for 54 s, records a valid session. **Functional check, not a benchmark**, not comparable with row 9 | M, Func | [ios2] `results/ios/device_validation_iphone14pro_v1/README.md:3-9`, `:18-37` |
| 15 | Model 2 retrain, corrected class-loss mask **and** mosaic off (v3), vs the deployed v2 | not better overall. Pushbuttons 0.759 → 0.672 and pole pushbuttons 0.799 → 0.708; countdown 0.882 → 0.909; PTL lit accuracy 96.8 % → 96.4 %; unsafe GO 0 / 241 (clean) for both. **The original checkpoint is kept.** Two factors changed at once, so their effects are not separated | M, Ind-P (test lists also used for this decision), Det | [sig3] `results/signals/yolov8s_640_anchor_v2/README.md:16-35` |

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
| network (selected) | LR-ASPP MobileNetV3-Large, 512 px | YOLOv8s, 640 px (480 × 640 on the iPhone); original checkpoint kept after the retrain (§6.3) | 3A YOLOv8n E7 960 px (736 × 960 on the iPhone); 3B YOLOv8n E3 640 px (480 × 640 on the iPhone) |
| rate on the iPhone (held on device, §12.1) | 3 Hz; 5 Hz in crossing mode | 1 Hz; 7.5 Hz in crossing mode | 3A 15 Hz, 3B 5 Hz, LiDAR 30 Hz (15 Hz fallback) |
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
| Model 2 | YOLOv8n / s at 640 / 832, data v1 / v2; YOLOv8s 640 v3 (corrected mask, mosaic off) | **YOLOv8s 640 `masked_v2`** (sha256 `76159fc4…`), **kept** after the v3 comparison; still carries the masked-loss training error | size: "s 640 is the best all-round model (pushbuttons + PTL decision) at 3.5x the compute of n 640". v3: "Net: not better" | `results/sweeps/2026-11-30_size_capacity/README.md:27-30`; [ios] `ModelCatalog.json:61-72`; [sig3] `results/signals/yolov8s_640_anchor_v2/README.md:29-35` |
| 3A | COCO yolov8n (no training); 3A v1; E1, E2, E5, E6, E7 | **E7: YOLOv8n, 960 px, 12 classes** | pre-registered rule: highest $A$ at 640 (E1), then 960 if thin-class and small-object AP50 each gain ≥ 0.03. Gains measured: +0.079 and +0.105 | `results/hazards/phase4_campaign/PLAN.md:110-117`; `results/hazards/phase4_campaign/README.md:11` |
| 3B | Canny edge proposals; 3B v1; E3, E4, E5 | **E3 `epoch70`** (application-driven) | the rule picks E4 ($B$ 0.5565 vs 0.5524). E3 was chosen because pedestrian-view high-severity recall and area precision matter more than road potholes; the $B$ gap is below checkpoint noise. Decided before any test partition was opened | `results/hazards/phase4_campaign/PLAN.md:181-191` (amendment 7) |
| LiDAR | level-change geometry v1; v2 (iterations 1–2), v3, v4, hybrid H | **v1 kept as the deployed demonstration baseline** (`450bf90`, tag `lidar-dev-baseline-v1`). v2–v4 and hybrid H frozen and **rejected for deployment** | each experimental version fails registered criteria (v2: S1, D2; v3: S2, S4, D1, N2; v4: D1, N2), and v3 / v4 miss the held-out stair (§8.2) | `docs/decisions/2026-12-01-lidar-final-freeze.md:12-17`; `results/hazards/model3_depth_v1/frozen_baseline.json` |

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
  labels (`models/signals/README.md:20-32`). This is **flawed under mosaic** (§13). A corrected per-anchor mask
  (`train.py --loss anchor`, reusing `models/hazards/masked_loss.py`) was added in [sig3] `2e0b05e`. It requires
  mosaic off, because tiles from sources with different masks cannot share one mask (§6.3).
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
- Every number in this table comes from training under the flawed masked loss (§13).

**Model 2 v3 retrain: corrected class-loss mask, mosaic off** ([sig3] `results/signals/yolov8s_640_anchor_v2/`).

**What changed.** Compared with the deployed `yolov8s_640_masked_v2`, the run uses the same:

- data (`prepared/signals_aps_v2`);
- network (YOLOv8s, COCO-pretrained) and input size (640);
- schedule (150 epochs, patience 30, batch 32, seed 0, lr0 0.01);
- evaluation lists, with conf 0.40 for PTL.

The two `args.yaml` files differ only in `mosaic` (1.0 → 0.0) and the run name. The loss is selected by a script flag,
`--loss anchor`, which does not appear in `args.yaml`. MixUp, CutMix and copy-paste were already 0 in the v2 run.

Sources: `README.md:3-14`; `args.yaml`; `results/sweeps/2026-11-30_size_capacity/signals_yolov8s_640_masked_v2_args.yaml`.

**Two factors changed at once.**

- **The loss.** The per-anchor class mask means a labelled box always trains its own class. A class is trained as
  background only on images whose source labels it exhaustively.
- **The augmentation.** Mosaic is off, because the corrected mask cannot be applied to tiles from different sources.

**The experiment therefore does not isolate the effect of either change.** Neither "corrected mask, mosaic on" nor
"old mask, mosaic off" was trained. The source's own reading attributes the gains to the mask and the losses to
mosaic. That attribution is a plausible interpretation (**A**), not a measured decomposition
(`README.md:31-32`).

**Test results** (M, Det; Model 2 test lists, Ind-P, now also used for this decision). Source: [sig3]
`results/signals/yolov8s_640_anchor_v2/README.md:16-27`, `eval_metrics.json`; v2 from
`results/sweeps/2026-11-30_size_capacity/signals_yolov8s_640_masked_v2_eval.json`.

| test source (mAP50) | v2 masked, mosaic on (**kept**) | v3 corrected mask, mosaic off | Δ |
|---|---|---|---|
| Roboflow ped-light | **0.7925** | 0.731 | −0.06; `ped_stop` 0.793 → 0.668, recall 0.756 → 0.582 |
| close-up pushbuttons (`aps_button`) | **0.759** | 0.672 | −0.09 |
| pole pushbuttons (29 images) | **0.799** | 0.708 | −0.09 |
| TLoNY (val, 23 images) | 0.268 | 0.262 | −0.01; `veh_red` 0.386 → 0.470 |
| UCI | 1.000 | 0.999 | 0 |
| imagelable-a (`rf_pedtl`) | 0.911 | 0.910 | 0; `ped_countdown` 0.882 → **0.909** |
| PTL lit accuracy / reject rate, all (609 images) | **96.8 % / 2.9 %** | 96.4 % / 3.4 % | −0.4 pt |
| PTL lit accuracy, clean subset (462 images) | 96.3 % | 96.3 % | 0 |
| PTL unsafe GO, all / clean | 1 / 280; 0 / 241 | 1 / 280; 0 / 241 | 0 |

**Limits on reading the table.**

- **No uncertainty is reported.** There is one seed per configuration, and no bootstrap or Wilson intervals. The
  pushbutton sets are small (the pole set has 29 images), so the size of each difference is not established
  statistically.
- **Checkpoint selection used a non-comparable metric.** v3 stopped at epoch 122, with its best epoch at 92, chosen on
  a validation mAP50 that "scores every class on every image, including classes a source never labels"
  (`README.md:13-14`).
- **Test lists as selection data.** The test lists were used to choose between v2 and v3, so for Model 2 they now
  serve as selection data as well as test data.

**Decision (team, 1 December 2026).**

- **Keep `yolov8s_640_masked_v2` as the deployed Model 2**, and document its training error.
- The v3 checkpoint (sha256 `e6b8e136…`) is recorded with `deployed: false` ([sig3] `weights.yaml`).
- The proposed fix that keeps mosaic is a same-source mosaic sampler, in which all four tiles come from sources with
  the same class mask. It is **P**: neither model has it ([sig3] `README.md:32-35`).
- The app bundles the kept checkpoint (`76159fc4…`) unchanged, so no Core ML export, parity or benchmark result in this
  report is affected.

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

### 8.2 LiDAR v2–v4: experimental slope corrections (none adopted)

**The problem.** v1 accepts a fall at grade ≥ 0.2 behind an unobserved stretch, and never checks that anything is
actually hidden. That rule gives its 10 false drops on the 17–21 % night downhill
(`results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:11-16`).

**Procedure.**

- Each version was **registered before its code**: v2 at `3a2ea8f` / `ad7a849`, v3 at `b831dcc`, v4 at `0078990`.
  v4 reuses v3's 15 criteria unchanged.
- Each was run once, and reported without adjustment.
- The synthetic terrains and both 30 November walks are development data for every version.

#### 8.2.1 LiDAR v2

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

#### 8.2.2 LiDAR v3 and v4: falls measured against the local surface gradient

**v3** (`results/hazards/model3_depth_v3/README.md:1-16`). The evidence for a hidden drop is a fall below the
surface's own local gradient, not an absolute grade:

$$F_{ij} = h_i + s_i\,(j-i)\,c - h_j \;\ge\; 0.10\ \text{m}$$

- $h_k$ is the height of grid row $k$, and $c = 0.1$ m is the cell size.
- $s_i$ is the least-squares slope of the observed rows in the 0.6 m up to row $i$ (at least 3 rows).
- $F_{ij}$ is how far row $j$ lies below row $i$'s surface extended forward. It is about 0 on a uniform slope of any
  grade, and about $h$ behind a drop of depth $h$.

**v4** (`results/hazards/model3_depth_v4/README.md:1-16`) adds two corrections to v3:

- **A. Reference-anchored gradient.** Where fewer than 3 rows are observed, the gradient is fitted through the frame's
  ground reference, but only 0.2–1.5 m beyond it.
- **B. Shadow-only gaps.** An occlusion gap needs at least 2 consecutive rows with no confident point.

**Development results** (M, Dev, Evt; `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:32-41`):

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| synthetic 15–30 % downhills with a false drop (of 8) | 6 | 2 | 0 | **0** |
| synthetic crests / sags with a false drop (of 12) | 10 | 2 | 1 | **0** |
| night 17–21 % downhill false drops | 10 | 0 | 0 | **0** |
| day kerb drop at 713 s | kept | **lost** | kept | kept |
| day / night stair, eligible before the descent (every frame) | 1.83 / 1.70 s | 1.83 / 1.70 s | 1.57 / 1.40 s | 1.57 / 1.40 s |
| registered criteria passed | baseline | 11 / 13 (fails S1, D2) | 11 / 15 (fails S2, S4, D1, N2) | **13 / 15 (fails D1, N2)** |
| detector time vs v1 (desktop, interleaved, day / night) | | +0.0 / +0.2 % | +0.3 / +1.0 % | +1.1 / +1.8 % |

Sources: `results/hazards/model3_depth_v3/acceptance.json`; `results/hazards/model3_depth_v4/acceptance.json`;
`results/hazards/model3_depth_v4/README.md:58-62`.

**Hybrid H, investigated and rejected** (`results/hazards/model3_depth_v4/README.md:45-56`). H combines v3's
gradient-relative gap test with v2's absolute steep window.

- It keeps the day stair at 1.83 s.
- It brings back the 30 % synthetic downhill and crest false drops (S1, S4).
- It still delays the night stair: 1.43 s against v1's 1.70 s.

#### 8.2.3 Comparative held-out evaluation: morning walks of 1 December

**Protocol** (`docs/decisions/2026-12-01-heldout-comparative-amendment.md`):

- The v3 registration had said that a version failing a development criterion is not run on the held-out walks.
  An amendment, decided after the development results and before any held-out data was read, allowed v1–v4 to each be
  run **once**, side by side, at `8d7b07f`.
- No tuning, no criterion change, no v5.
- Scene segments come from ARKit grade profiles and private contact sheets, committed at `8c768f9` before any detector
  ran.

**Route.** 12.8 min and 886 m in total, with:

- a hill of 136 m at −13 % median and −16 % max grade;
- a short descending stair of 3–4 steps;
- an ascending stair of +4.4 m;
- 0.67 min of damaged asphalt;
- kerb ramps at every crossing.

Results (M, HO, Evt; `results/hazards/model3_heldout_v1/README.md:17-49`):

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| continuous-slope false drops (judged), every frame / 15 Hz | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **descending stair, eligible before the descent**, every frame / 15 Hz | **2.53 s / 2.23 s** (edge 1.8 / 1.6 m) | 2.20 s / missed | **missed / missed** | **missed / missed** |
| frames with a corridor drop at the stair top (of 111) | 24 | 9 | 3 | 3 |
| ascending stair; kerb rise; indoor step | all found | all found | all found | all found |
| low kerb beside the hill path | found | not found | found | found |
| LiDAR events on damaged pavement | 0 | 0 | 0 | 0 |
| events judged "no level change" elsewhere (a planter base) | 1 | 1 | 1 | 1 |
| RGB events kept in fused runs; stale eligibility | 100 %; 0 | 100 %; 0 | 100 %; 0 | 100 %; 0 |
| detector time vs v1 (interleaved) | | +0.2 / +0.1 % | +0.1 / 0.0 % | +1.1 / +0.6 % |
| confirmation latency, first event of each case (30 Hz) | 0.07–0.20 s | same | same | same |

Every real-walk figure is an event observation judged by eye. No accuracy, precision, recall or miss rate is reported,
and the stair "miss" is one identified case without an eligible event
(`results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:91-96`).

#### 8.2.4 Two different causes of stair-warning degradation

The same change, measuring falls against the local gradient, degrades the stair warning in both datasets, but at
different stages of the pipeline (`results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:72-90`;
`results/hazards/model3_depth_v4/README.md:19-43`; `results/hazards/model3_heldout_v1/README.md:68-92`):

| | development walks (30 Nov) | held-out short stair (1 Dec) |
|---|---|---|
| effect in v3 / v4 | warning **late** by 0.26–0.30 s (1.83 → 1.57 s day; 1.70 → 1.40 s night) | warning **missing** at every rate |
| initial detection | **not** the cause: v3 / v4 first detect the stair top on the same frame as v1 (day 325.20 s, night 560.87 s) | **the cause**: a drop on only 3 of 111 frames, against 24 for v1 |
| geometry | flight top at grade 0.35–0.40, about 0.045 m fall per cell. Partly explained as slope, so components are narrower or shifted (edge 1.0–1.6 m instead of 0.9 m on some frames) | stair top at grade ≈ 0.20–0.33, 0.02–0.04 m per cell, fully observed, no occlusion gap. Detrended to about 0, as designed for slopes |
| association / confirmation | box IoU with the previous frame falls below the tracker's 0.3 (night 0.27 and 0.22, against v1's 0.40 and 0.37), so the 3 matches arrive later | never reached: no track forms |
| why v4's correction A does not help | the ground reference is the landing's last strip, 0.56–1.02 m ahead, so the edge cell lies inside A's 0.2 m minimum baseline | same: the reference is on the landing next to the edge |

**The conflict this exposes** (A: the source's interpretation, consistent with both datasets but not proven).

- From its top, a stair is a smooth surface of about 20–40 % grade, and a steep path is a smooth surface of about
  10–30 %.
- The user's own surface, which would tell the two apart, is outside the depth map's view near the user.
- So a single 0.1 m depth frame cannot both reject continuous slopes and keep stair tops.

**What the held-out walks do *not* show.**

- At −16 % at most, the hill is below where v1 fails (about 20 %). "0 slope false drops on held-out data" holds for
  every version, v1 included, so it is **not** evidence that the correction generalises
  (`results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:85-90`).
- Steep-slope rejection is shown only on synthetic data and the development night walk.

#### 8.2.5 Decision: keep v1 for deployment

- **v1 is the deployed demonstration baseline**, with its known limitations:
  - false drops on downhills of about 20 % and steeper;
  - a short warning distance at stair tops;
  - poor kerb confirmation at 5 Hz;
  - object bases occasionally reported as drops;
  - no claim below the decimetre scale.
- **v2, v3, v4 and the hybrid H are frozen and rejected for deployment** (team decision, §0). v4 is the final research candidate
  (`results/hazards/model3_depth_v4/frozen_candidate.json`).
- Development is concluded: no v5, no tuning, no Swift port, no further evaluation. The expected failures are kept as
  strict `xfail` tests.

Sources: `docs/decisions/2026-12-01-lidar-final-freeze.md:3-43`; `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:113-123`.

**Future work, proposed (P).** Each item changes an agreed interface and needs team approval
(`results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:125-145`):

- the user's surface gradient estimated from the recent ARKit trajectory;
- frame-to-frame association of LiDAR hazards in metric ground coordinates, instead of by image-box IoU;
- 0.05 m cells within 2 m.

### 8.3 RGB-D fusion

- Fusion adds LiDAR tracks as a separate source next to RGB 3A / 3B. A `lidar` track that overlaps a 3A `stairs`
  track is marked as a duplicate (`docs/decisions/2026-11-30-lidar-level-change-handoff.md:42`, `:54`).
- **Measured (Dev / held-out-for-v1, Evt):** fusion never removed an RGB event:
  - day: 454 / 454 at every frame, 339 / 339 at the mobile rates (3A 15 Hz / 3B 5 Hz / LiDAR 15 Hz);
  - night: 264 / 264 and 182 / 182;
  - 0 stale eligibilities in every configuration (`results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md:35-36`).
- RGB-only vs fused on the stairs: RGB alone gave no usable stair warning on the day walk (1 of 450 frames), while
  LiDAR gave 1.83 s.
- **Held-out morning walks (M, HO, Evt):** fused runs again kept 100 % of RGB events for every LiDAR version. Part 1:
  284, 188 and 188 events across the three fused configurations; part 2: 85, 59 and 59. There were 0 stale
  eligibilities (`results/hazards/model3_heldout_v1/README.md:47-48`).
- **RGB-side observations on the held-out walks** (developer judgements, not labels; `event_judgements.json`):
  - The frozen 3A `stairs` class fired on alligator-cracked asphalt (judged "none").
  - It did find the ascending stair from about 4.5 m away, and a stair beside the path.

  Damaged pavement and potholes gave no LiDAR event, consistent with the decimetre scale of the geometry.

## 9. iPhone deployment and scheduling

**Device.** iPhone 16 Pro, iOS 27.0.1, ARKit world tracking at 1920 × 1440, 30 fps, with LiDAR depth
([ios] `results/ios/device_benchmark_v1/README.md:3`). Canonical image: portrait 1440 × 1920.

**Threading** ([ios] `deployment/ios/README.md:140-146`):

- The camera feeds a preview, the recorder and a one-slot inference mailbox. A newer frame replaces the waiting one
  and the replaced frame counts as "skipped".
- One serial worker runs the scheduled models in turn.
- The camera never waits for inference.

**Current app architecture** ([ios2] `deployment/ios/README.md:20-50`, `:138-146`, `:179-209`):

| layer (`deployment/ios/PedAssist/`) | what it does |
|---|---|
| `Acquisition/` | one ARKit stream: 1920 × 1440 at 30 fps, scene depth, gravity, pose and motion |
| `Inference/` | catalog of compiled Core ML models (`ModelCatalog.json`), Core Image letterbox, YOLO decoding, crosswalk segmenter; **one serial inference worker** |
| `Perception/` | Swift port of the Model 3 spatial / temporal component (11 / 11 fixtures), pose filter, LiDAR level-change geometry v1 |
| `Alerts/` | phrase whitelist, alert manager, speaker queue, `CrossingScheduler` |
| `App/UnifiedRuntime.swift` | Models 1 / 2 interpretation, still the **provisional scaffold**. The architecture of Lola's Python reference ([interp]) is approved in principle; its Swift port (PR #7, revised) awaits code review |
| `Recording/`, `Diagnostics/`, `Views/` | session recorder, pipeline log and benchmark, preview overlay and diagnostics panel |

**Adaptive scheduling: two modes, implemented and running on device**
([ios2] `deployment/ios/PedAssist/Alerts/CrossingScheduler.swift:3-28`; [ios2] `deployment/ios/PedAssist/App/AppModel.swift:295-335`):

| source | normal | crossing mode | on device (§12.1) |
|---|---|---|---|
| 3A E7 736 × 960 | 15 Hz (every 2nd frame) | 15 Hz | M: rate held |
| 3B E3 480 × 640 | 5 Hz (every 6th frame) | 5 Hz | M: rate held |
| LiDAR geometry v1 | 30 Hz (every frame; 15 Hz fallback) | same | M: rate held |
| Model 1 LR-ASPP 512 | 3 Hz (every 10th) | 5 Hz (every 6th) | M: rate held |
| Model 2 YOLOv8s 480 × 640 | 1 Hz (every 30th) | 7.5 Hz (every 4th) | M: rate held; original checkpoint |

- **Switching rule.** Crossing mode is entered on crossing evidence: a Model 1 crosswalk fraction ≥ 0.005, or a
  confirmed Model 2 signal or pushbutton track. It is left 3 s after the last evidence. Model 2's periodic run is the
  fallback for a crossing Model 1 missed.
- The rule is deterministic for given inputs (ADR 0004).
- **Status (team decisions, §0):**
  - The **execution rates** in the table are **approved**, implemented and benchmarked.
  - The **3 s exit hysteresis** is **approved as an interface decision**, pending integration validation.
  - The **entry conditions** were not part of that approval. They also differ from Lola's reference, which enters on
    one Model 1 run with a crosswalk present, a signal head in a decided state, or a pushbutton ≥ 0.40 ([interp]
    `docs/decisions/2026-11-30-models-1-2-interpretation.md:22-24`; §17).
  - The code comments still call the rates and hysteresis proposals (`CrossingScheduler.swift:3-8`;
    `ARCHITECTURE.md:104`; §17).
- **What is validated (M, Func only).**
  - The rates hold in both modes (§12.1).
  - The switch reacts to evidence. On the device it was triggered **spuriously indoors**:
    - Model 1 read a floor pattern as a crosswalk (benchmark run 1);
    - Model 2 reported a WALK signal indoors and held crossing mode for 16 s;
    - the iPhone 14 Pro spent 11 % of its 54 s in crossing mode.

    Sources: [ios2] `results/ios/pipeline_benchmark_v1/README.md:79-87`;
    [ios2] `results/ios/device_validation_iphone14pro_v1/README.md:14`.
- **Not validated:** whether crossing mode is entered at real crossings, and in time, and so whether the approved
  rates are effective there. No outdoor crossing has been measured.

**Deployment and application capabilities** ([ios2] `deployment/ios/DEMO.md:11-37`; [ios2] `deployment/ios/README.md:218-257`):

- **Current demonstration build.** `ios-2026-12-01-panel` (`ea8c291`), Release, 13 compiled models, installed on both
  phones on 1 December.
  - It is signed with a free Personal Team profile that **expires 8 December 2026, 16:43 UTC**. That is after the
    presentation; a later build must be re-signed.
  - `install_build.sh` checks the signature on a clean copy before installing.
- **Panel.**
  - Models start off after every launch.
  - One button, **"Demo: Models 1, 2, 3A, 3B + LiDAR"** (or `-demo`), starts the four current models at the agreed
    rates, with LiDAR at 30 Hz.
  - Legacy / alternative models (7) and test fixtures (2) are grouped and collapsed.
  - The Benchmark button (a ~17 min run) sits at the bottom.
- **Screen awake.** Auto-Lock is disabled only during a demo, a recording or a benchmark.
- **Recording.** It runs alongside the demo, in the format of `docs/datasets/IPHONE_RECORDING_FORMAT.md`.
- **Measurement.** `-pipeline-log`, `-force-crossing` and `-demo-only`; `pipeline_bench.sh` runs the agreed ~26 min
  set.
- **Second phone.** A 4-model build and an IPA were produced for the iPhone 14 Pro (`75f123d`). The IPA holds the
  compiled models only: no checkpoints, recordings or private keys.

Earlier schedule source, superseded for status only: [ios] `docs/decisions/2026-11-30-ios-alerts-and-scheduler.md:30-39`.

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
| **Pedestrian signal** (WALK, DON'T WALK, signal uncertain) | Model 2 track with 3 hits; vote over 15 Model 2 runs, ≥ 70 % agreement, confidence ≥ 0.40, full window before committing. Used only when no pushbutton was seen in the last 2 s | **disabled**: `Speaker.signalSpeech = false`. Logged, shown and counted as `withheld`, **never spoken even with speech on**. The team confirmed on 1 December that it stays disabled; it was originally tied to validating Model 2 and the interpretation port | `Speaker.swift:7-11`, `:43-47`; `AlertManager.swift:103-125`; [ios] `docs/decisions/2026-12-01-pr7-swift-integration-plan.md:3-6` |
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

**Models 1 / 2 interpretation layer** ([interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md`).

- **Status:** the architecture is approved in principle.
- The revised implementation in PR #7 awaits code review and is not visible on `origin` (§0).
- On the phone, the scaffold `UnifiedRuntime` is still what runs.
- **⟨PENDING: final interpretation integration results⟩**

Contents of the reference:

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

**Models 1 and 2: strict parity and application-level acceptance are now reported separately.** Source:
[ios2] `results/ios/models12_parity_v1/README.md:42-111`, `app_pipeline_acceptance.json`.

| test | limits | when the limits were set | result |
|---|---|---|---|
| **strict parity** (`verify_coreml.py`), Model 1 | no confident flips, max \|Δp\| ≤ 0.05, min mask IoU ≥ 0.99 | 2026-11-30, on tooling fixtures, **before** any project model | **FAIL**: 127 flips, max \|Δp\| 0.085, min mask IoU 0.810 (all units) |
| **strict parity**, Model 2 480 × 640 | classes 1.0, mean IoU ≥ 0.98, max \|Δconf\| ≤ 0.02 | same | **FAIL**: mean IoU 0.974, max \|Δconf\| 0.023 (all units) |
| application level, decisions | Model 1 presence @0.005 and Model 2 decided classes @0.40 agree on ≥ 98 % of frames | 2026-12-01, **after** seeing the measurements | pass: 198 / 200 and 199 / 200 |
| application level, Swift app pipeline (simulator CPU) | Model 1 per-frame agreement ≥ 0.96 (the first limit tried, 0.99, failed on 8 / 200 frames); Model 2 matched IoU ≥ 0.7, max \|Δconf\| ≤ 0.1 | same, after a first run | pass: Model 1 min 0.966; Model 2 min IoU 0.820, max \|Δconf\| 0.053 |

The source itself says: "Passing it does not make the conversion strictly equivalent." The likely causes of the strict
failures (float16 moving small masks and boxes by about a pixel) are an **A**: "not proven". Parity was not measured
on the iPhone's Neural Engine; the device benchmark measures cost only.

**Honest reading.** The pre-set tolerances are **not met**:

- E7 has max |Δconf| 0.36–0.74.
- Every export fails some limit on "all" compute units.
- Model 1 misses the mask-IoU limit; Model 2 misses the IoU and Δconf limits (small boxes).

The models were accepted for integration on the AP and decision-level evidence above, and the failures are recorded
as failures ([ios] `results/ios/input_shape_v1/README.md:77-79`). For Models 1 and 2, the acceptance limits were
chosen after measurement (above).

**Swift ports of the Python logic** (exact equality, Dev):

- LiDAR geometry: 24 / 24 geometry fixtures, 12 / 12 sequence fixtures, **8,577 / 8,577** real depth maps
  ([ios] `results/ios/lidar_v1/README.md:15-18`).
- Model 3 spatial component: 11 / 11 fixtures ([ios] `docs/decisions/2026-11-30-ios-runtime-integration.md:9-12`).
- Pose filter: 25,460 / 25,460 walk frames ([ios] `results/ios/pose_filter_v1/README.md:13-14`).

## 11. Real-world recording evaluation

Nothing in this section is accuracy against labels: no real walk has ground truth.

- The two 30 November walks are development data (§11.1).
- The two 1 December morning walks are held out, and were run once with frozen versions (§11.2).

### 11.1 Development walks (30 November)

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

### 11.2 Held-out morning walks (1 December)

**Integrity (M).** Both sessions were transferred to Windows and verified against their manifests, with 0 pose
discontinuities:

- `20261201-074027`: 28,798 / 28,798 files;
- `20261201-075216`: 17,334 / 17,334 files.

Sources: [ios2] `results/ios/recordings_v1/README.md:157-163`; `results/hazards/model3_heldout_v1/README.md:19-22`.

**What was evaluated (M, HO, Evt).** Only the LiDAR comparison of §8.2.3, together with the frozen E7 / E3 RGB events
in the fused runs (§8.3). These are the only independent real-world results in the project. They are event
observations judged by the developer, on one route of 12.8 min.

**What was not evaluated on them:**

- Models 1 and 2;
- the alert stream;
- 3B surface damage (the damaged segment only shows that LiDAR raised no event there);
- any per-frame detection metric.

**⟨PENDING: labelled iPhone frames.** Per-frame detection metrics on the phone need the 390-frame annotation
(`docs/datasets/MODEL3_ANNOTATION_PROTOCOL.md`).⟩

## 12. Computational performance

### 12.1 iPhone 16 Pro: integrated pipeline, four networks + LiDAR (M, Func)

**Conditions** ([ios2] `results/ios/pipeline_benchmark_v1/README.md:3-15`):

- **Build and device.** Build `8cce2ce`, iOS 27.0.1, ARKit 1920 × 1440 at 30 fps with scene depth. The app's own
  pipeline log was used, with the first 5 s of each phase left out.
- **Rates and settings.** The agreed rates and thresholds, unchanged; signal speech off.
- **Power.** **Plugged in and charging (85–90 %) throughout**: wireless debugging could not reach the phone, so an
  unplugged run was not possible.
- **Placement.** The phone was propped **upside down**, so **the networks saw inverted images**. Cost and rates do
  not depend on image content, but **the detections in these phases are not meaningful**.
- **Thermal start.** The sustained phase started at `serious`, right after the other phases: a worst case, not the
  time needed to reach it.

Inference median / p95 / max, with achieved rates ([ios2] `results/ios/pipeline_benchmark_v1/README.md:17-39`):

| phase | 3A | 3B | Model 1 | Model 2 | LiDAR geometry |
|---|---|---|---|---|---|
| each alone, at its crossing rate | 17.8 / 21.1 / 24.8 ms, 15.01 Hz | 9.5 / 11.4 / 17.0 ms, 4.99 Hz | 7.1 / 7.9 / 8.9 ms, 5.00 Hz | 12.5 / 14.9 / 19.0 ms, 7.51 Hz | ground check failed (all skipped) |
| all, normal rates, 175 s | 11.6 / 14.4 / 39.9 ms, 15.00 Hz | 4.6 / 7.0 / 10.8 ms, 5.00 Hz | 4.3 / 6.1 / 9.8 ms, 3.00 Hz | 6.9 / 9.1 / 12.0 ms, 1.00 Hz | 6 runs (ground check failed) |
| all, crossing rates, 175 s | 12.8 / 18.5 / 81.4 ms, 14.93 Hz | 5.8 / 11.6 / 26.0 ms, 4.99 Hz | 4.7 / 6.8 / 27.9 ms, 4.99 Hz | 7.3 / 11.2 / 31.1 ms, 7.48 Hz | 0.8 / 2.0 / 17.2 ms, 29.56 Hz |
| **all, crossing rates, 10 min sustained** | **12.2 / 15.3 / 30.3 ms, 15.00 Hz** | 4.5 / 6.3 / 16.9 ms, 5.00 Hz | 4.4 / 6.2 / 11.8 ms, 5.00 Hz | 6.4 / 9.0 / 19.3 ms, 7.50 Hz | 0.6 / 1.1 / 9.4 ms, 29.98 Hz (9,153 runs) |

System behaviour per phase ([ios2] `results/ios/pipeline_benchmark_v1/README.md:41-50`):

| phase | worker busy | camera Hz | ARKit missed | frames skipped by worker | memory median / max | thermal |
|---|---|---|---|---|---|---|
| all, normal | 34 % | 30.00 | 0 | 2 / 5,625 | 564 / 620 MB | fair → serious |
| all, crossing | 48 % | 29.93 (one 0.5 s stall) | 5 | 71 / 6,315 (one burst) | 567 / 641 MB | serious |
| all, crossing, 10 min | 42 % | 30.00 | 0 | 12 / 18,210 | 566 / 599 MB | serious throughout, never critical |

**Findings** ([ios2] `results/ios/pipeline_benchmark_v1/README.md:57-75`):

- **Every source held its nominal rate in every phase.** No run failed.
- **Inference is not the bottleneck:** the single worker is busy 42–48 %.
- **Latency is dominated by ARKit delivery.**
  - Frames arrive about 60–65 ms after capture; with almost no work, LiDAR alone gives a 59 ms median.
  - Capture → result medians are 75–105 ms. Model 1 runs last on the serial worker, so it has the highest latency.
- **Thermal is the limit (measured while charging).**
  - Combined load reaches `serious` in about 70 s.
  - At `serious`, worst-case latency rises to 140–210 ms; the medians are unchanged.
  - 3A creeps from 11.9 to 13.0 ms over the 10 minutes.
- **Networks run faster together than alone** (3A 17.8 → 12.2 ms; Model 2 12.5 → 6.4 ms). The source explains this as
  the Neural Engine and CPU staying at higher clocks under load, "not investigated further" (**A**).
- **Memory.** About 565 MB median and 641 MB peak; at least 2.7 GB stayed available.

**Invalid first run, kept for the record** (`summary_run1_invalid.json`; `README.md:79-82`). It is not a baseline:

- the phone stood too low for the LiDAR ground check;
- Model 1 read a crosswalk in the floor pattern, so the "normal" phase ran in crossing mode;
- the camera stopped delivering frames 18 s into one phase, for a reason not recorded.

**Not measured here:** detection quality on the device, unplugged runs, outdoors, sunlight, and walking.

**Comparison with the earlier two-network benchmark.** The earlier 3A + 3B benchmark (below) gave 3A 20.5 ms median
sustained, against 12.2 ms here with all networks running. The builds, the phase design and the phone placement
differ, and the speed-up under load is explained only by an assumption. Do not combine the two into one figure.

### 12.2 iPhone 14 Pro: functional validation only (M, Func)

"A functional check, not a benchmark" ([ios2] `results/ios/device_validation_iphone14pro_v1/README.md:3-9`).

**Conditions:**

- one 54 s window, in normal mode (crossing mode entered for 11 % of it);
- indoors, hand-placed, plugged in, thermal `nominal`;
- a build bundling 4 models (`75f123d`, the code of `8cce2ce`).

The numbers are **not comparable** with §12.1: different device, duration, mode, scene and bundle.

| source | rate (actual / nominal) | inference median / p95 / max |
|---|---|---|
| 3A | 14.88 / 15 Hz | 10.2 / 12.6 / 21.9 ms |
| 3B | 4.97 / 5 Hz | 4.4 / 5.8 / 7.9 ms |
| Model 1 | 3.2 / 3 Hz (part of the time in crossing mode) | 3.9 / 5.3 / 18.7 ms |
| Model 2 | 1.73 / 1 Hz (same) | 6.7 / 7.9 / 8.2 ms |
| LiDAR | 29.7 / 30 Hz (681 ran, 933 skipped: no ground reference) | 0.27 / 1.7 / 10.4 ms |

**Other checks** (`README.md:26-40`):

- No failed runs; camera 30.0 Hz; 0 ARKit misses; 1 of 1,605 frames skipped by the worker.
- The app's memory footprint was 323 MB median.
- A 23 s test recording passed the sync check: 691 / 691 frames, 0 dropped, image ↔ gyroscope offset 0 ms.
- The app installed and ran twice: from the build, and from the IPA.

**What this does and does not establish.**

- It **establishes** that the integrated app runs on a second LiDAR iPhone.
- It **does not establish** sustained or thermal performance on the iPhone 14 Pro, detection quality, or operation on
  a phone without LiDAR. RGB-only operation is untested; it is expected from the code only (**A**).

### 12.3 iPhone 16 Pro: earlier single-model and two-network benchmark (measured, plugged in, indoors, static)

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

### 12.4 Desktop (RTX 5080 / CPU)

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

LiDAR v1–v4 on the desktop (one thread, interleaved, every 6th frame): v1 9.13 / 10.02 ms (day / night). v4 costs
+1.1 / +1.8 % more (`results/hazards/model3_depth_v4/README.md:58-62`).

**⟨PENDING:** further iPhone measurements ([ios2] `results/ios/pipeline_benchmark_v1/README.md:70-74`, `:88`):

- an unplugged run (no charging heat);
- outdoor and sunlit walking runs;
- detection quality on the device.⟩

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
| LiDAR v2 iterations 1 and 2 | fail S1 / S1 + D2 | §8.2.1 |
| LiDAR v3 (gradient-relative falls) | 11 of 15: fails S2, S4, D1, N2; development stairs 0.26–0.30 s later; **misses the held-out stair** | §8.2.2–8.2.4; `results/hazards/model3_depth_v3/acceptance.json` |
| LiDAR v4 (v3 + reference-anchored gradient + shadow-only gaps) | 13 of 15: fails D1, N2. Correction A never reaches stair tops; **misses the held-out stair**; brings no measurable benefit on the held-out walks | §8.2; `results/hazards/model3_heldout_v1/README.md:94-105` |
| Hybrid H (v3 gap test + v2 steep window) | brings back the 30 % slope and crest false drops; still delays the night stair | `results/hazards/model3_depth_v4/acceptance.json` |
| Separating stair tops from steep slopes in one 0.1 m depth frame | not achieved by any version; judged not possible at this resolution without the user's own surface gradient (A) | `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:97-111` |
| Strict Core ML parity, Models 1 / 2 | FAIL for both; integrated on application-level limits chosen after measurement | §10; [ios2] `results/ios/models12_parity_v1/README.md:48-61` |
| First integrated iPhone benchmark run | invalid: LiDAR ground check failed, Model 1 read the floor as a crosswalk, the camera stalled 18 s into one phase | [ios2] `results/ios/pipeline_benchmark_v1/README.md:79-82` |
| Model 2 false positive (observation) | a WALK signal reported indoors, confirmed by the tracker, held crossing mode for 16 s; nothing spoken | [ios2] `results/ios/pipeline_benchmark_v1/README.md:85-87` |
| Model 2 masked loss under mosaic | only the first mosaic tile's source mask is applied to all 4 tiles: unlabelled classes are trained as background and some positives get no class gradient. Affects v1, v2 and every sweep run, including the deployed checkpoint | `docs/decisions/2026-11-29-masked-loss-note-for-model2.md:23-38` |
| Model 2 v3 retrain: corrected mask with mosaic off | not better overall. Pushbuttons −0.09 mAP50 (close-up and pole); Roboflow stop 0.793 → 0.668; PTL 96.8 % → 96.4 %. Gains only on countdown (+0.03) and vehicle red. Not adopted. The loss and the augmentation changed together, so neither effect is isolated | §6.3; [sig3] `results/signals/yolov8s_640_anchor_v2/README.md:16-35` |
| Core ML parity tolerances | not met (§10) | [ios] `results/ios/parity_nms_v1/README.md:63-66` |
| iPhone cpuAndGPU and unlimited rates | camera stalls (26–28 fps; ≈ 1 fps when saturated) | [ios] `results/ios/device_benchmark_v1/README.md:41-52`, `:78-83` |

## 14. Known limitations

- **No ground truth on real walks.** Walk results are event counts and lead times, not accuracy. Thresholds for
  LiDAR v1 were set on a single walk.
- **Held-out real-world evidence is thin.** One 12.8 min route; one descending stair; no hill steep enough to test the
  slope failure. The event judgements were made by the developer with boxes visible.
- **Short warning distance.**
  - Development walks: about 1.8 s, with the edge at 0.9 m.
  - Held-out walk: 2.5 s, with the edge at 1.6–1.8 m.
  - Stairs are not found from 3 m, and nothing is claimed below about 6 cm.
  - One flight gives 2–3 events (`results/hazards/model3_depth_v1/README.md:157-166`).
- **Downhill false drops** (LiDAR v1, about 20 % and steeper). Kept in the deployed baseline because every correction
  tried cost stair warnings (§8.2). The drop phrase is disabled on the phone.
- **iPhone performance was measured plugged in and charging, indoors, static, upside down.** Thermal reaches
  `serious` in about 70 s under the combined load. Unplugged and outdoor behaviour are not measured.
- **The adaptive scheduler is validated for rates only.** On the device it was triggered by indoor false evidence. Its
  behaviour at real crossings is not measured.
- **Stairs from RGB are weak:** E7 stairs AP50 0.329 on test; 1 of 450 frames on the real flight.
- **Dog** is worse than COCO; **two_wheeler** regresses on test vs 3A v1.
- **3B boxes over-cover damage** by 2.2–2.4×. There is no verified-negative test set, and 3B adoption is still
  conditional (ADR 0005).
- **The deployed Model 2 keeps a known training error.**
  - The corrected-mask retrain was not better, so the masked-loss-flawed checkpoint stays.
  - The fix that would keep mosaic, a same-source mosaic sampler, is untried.
  - TLoNY-size signals are unsolved.
  - It produced an indoor WALK false positive on the device.
  - Signal speech is withheld on the phone.
  - The on-phone Models 1 / 2 interpretation is still the scaffold.
- **Single training seed** per configuration. Bootstrap intervals cover test sampling only.
- **Desktop vs device.** Desktop latencies do not transfer. The iPhone numbers are indoor, plugged in, ≤ 10 min.
- **Privacy.** Walk imagery is private, and faces and plates are not blurred (`results/hazards/model3_depth_v1/README.md:7`;
  [ios] `results/ios/recordings_v1/annotations.json:30-38`). Check this before showing any walk frame in the presentation.
- **Licences.** WalkScapes and GuideCaneOD are non-commercial; FPV is undocumented
  (`docs/datasets/DATASET_REPORT.md` §12).

## 15. Pending experiments (placeholders)

Completed since the morning version of this report, and so no longer pending:

- the LiDAR v3 / v4 iterations and the held-out comparison (§8.2);
- the four-network + LiDAR iPhone benchmark, including the Models 1 / 2 on-device cost (§12.1).

| item | status | where the result will go |
|---|---|---|
| Model 2 same-source mosaic sampler (corrected mask with mosaic on) | ⟨PENDING: proposed only; would separate the loss effect from the mosaic effect⟩ | `results/signals/` |
| Further LiDAR development | **closed** by decision; every experimental version rejected for deployment; any later iteration needs new held-out data | `docs/decisions/2026-12-01-lidar-final-freeze.md` |
| Integration validation of the 3 s crossing-mode exit | ⟨PENDING: approved as an interface decision⟩ | [ios2] `results/ios/` |
| Evening return walk of 1 December | ⟨PENDING: unused; reserved as a separate independent session⟩ | — |
| Unplugged, outdoor and walking iPhone runs | ⟨PENDING⟩ | [ios2] `results/ios/` |
| RGB-only operation on a phone without LiDAR | ⟨PENDING: untested⟩ | [ios2] `results/ios/` |
| Crossing-mode behaviour at real crossings | ⟨PENDING: not measured⟩ | [ios2] `results/ios/` |
| Port of the Models 1 / 2 interpretation to Swift, and its integration results | ⟨PENDING: architecture approved in principle; PR #7's revised implementation awaits code review; the scaffold is still used⟩ | [ios2] `docs/decisions/2026-12-01-pr7-swift-integration-plan.md`; PR #7 |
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
| live demo (current) | panel button "Demo: Models 1, 2, 3A, 3B + LiDAR" | build `ios-2026-12-01-panel` (`ea8c291`), on both phones; profile valid until **8 Dec 2026, 16:43 UTC** ([ios2] `deployment/ios/DEMO.md:11-37`) |
| live demo (earlier, stable Model 3 only) | "Demo 3A 15 Hz + 3B 5 Hz"; tag `ios-demo-2026-11-30` | `artifacts/builds/ios-demo-2026-11-30/`; profile valid until 7 Dec 2026 ([ios2] `deployment/ios/DEMO.md:21-24`) |

**Presentation clips from the development walks** ([viz] `models/hazards/viz/clips.json`; tool [viz]
`models/hazards/viz/walk_viewer.py clips`).

- **Where they are.** All eight are rendered, under the data root's git-ignored
  `derived/iphone_spatial/presentation_clips_v1/`. They were listed by file name only, and **not viewed** for this
  report.
- **What they draw.** Cached Phase 6C results on the original video: no network was run to make them. The corridor and
  horizon are recomputed geometry ([viz] `models/hazards/viz/README.md:7-17`).
- **Privacy.** Anonymisation is on by default, but it is "best effort only and **does not guarantee privacy**". It
  pixelates the heads of detected people and the lower part of detected vehicles; anything 3A missed stays visible.
  **Every clip must be reviewed by eye before it is shown** ([viz] `README.md:47-49`).

| file | walk, range | caption (from `clips.json`) | backs |
|---|---|---|---|
| `01_stairs_descent_day.mp4` | day (Dev), 322–336 s | LiDAR drop eligible 1.8 s before the descent | §8.1 |
| `02_stairs_ascent_night_long.mp4` | night, 236–248 s | ascending stairs: LiDAR rises and 3A `stairs` | §8.1 |
| `03_stairs_ascent_night_short.mp4` | night, 140–156 s | two short flights | §8.1 |
| `04_kerbs_day.mp4` | day, 709–724 s | kerb drop 713 s and kerb rise 721 s, LiDAR v1 | §8.1 |
| `05_kerbs_day_v1_vs_v2.mp4` | day, 709–724 s, side by side | the kerb v2 loses (criterion D2) | §8.2.1 |
| `06_damaged_pavement_night.mp4` | night, 354–368 s | 3B surface damage, then a kerb rise | §6.4 (no labels on the walk) |
| `07_damaged_pavement_day.mp4` | day, 740–748 s | 3B on damaged brick paving | same |
| `08_downhill_v1_vs_v2_night.mp4` | night, 381–398 s, side by side | v1 false drops on the 17–21 % downhill; v2 removes them | §8.2 |

**Notes on the clips.**

- **Night clips** are brightened for display only (`--gamma 1.6`).
- **Clip 08 shows v2, which was rejected.** It loses the kerb in clip 05, and v3 / v4 lose the held-out stair. Caption
  it as "an experimental fix that was not adopted".
- **What has no clip.**
  - The held-out morning walks: the tool must not open them before their evaluation, and no clip was made of them
    after it.
  - v3 / v4.
- **Status.** [viz] is not pushed to `origin`.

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
| iOS README status | still says "foundation, not run on a real iPhone"; Model 2 IoU 0.7 (now 0.45). **Unchanged at [ios2]** | [ios] `deployment/ios/README.md:3-18`, `:106`; [ios2] `deployment/ios/README.md:3-18` |
| "Held-out" night walk in the demo runbook | `DEMO.md` calls it "the held-out night walk" without qualification; it is development data for v2–v4 | [ios2] `deployment/ios/DEMO.md:102`; `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md:3-5` |
| v1 stair warning distance | the freeze record lists "0.6–1 m" (development stairs); the held-out stair edge was 1.6–1.8 m. Both hold for their own case: quote them per case, not as one range | `docs/decisions/2026-12-01-lidar-final-freeze.md:26`; `results/hazards/model3_heldout_v1/README.md:40` |
| v3 and the held-out walks | the v3 README says v3 was "not run on the held-out morning walks". The later amendment ran it once. The README is correct for its own commit (`217c927`) | `results/hazards/model3_depth_v3/README.md:18-20`; `docs/decisions/2026-12-01-heldout-comparative-amendment.md` |
| Model 2 retrain, in the iOS branch | the benchmark README writes "For Lola's retrained Model 2", the integration plan says "masked-loss retrain pending", and the iOS README gives "the masked-loss retrain" as an example of replacing Model 2. The retrain exists and was **not adopted** | [ios2] `results/ios/pipeline_benchmark_v1/README.md:85-87`; [ios2] `docs/decisions/2026-12-01-pr7-swift-integration-plan.md:84`; [ios2] `deployment/ios/README.md:210` |
| Model 2 decision status, in the signals branch | the README says "**Decision (Lola, pending)**", and `weights.yaml` says "stays the Model 2 checkpoint for now". The team decision of 1 December is final for the presentation | [sig3] `results/signals/yolov8s_640_anchor_v2/README.md:32`; [sig3] `weights.yaml:7` |
| What the Model 2 retrain changed | the commit message and the README say mosaic, MixUp and copy-paste were turned off. In the v2 run's `args.yaml`, MixUp, CutMix and copy-paste were already 0, so only mosaic actually changed | [sig3] `b903823` message; `README.md:10-11`; both `args.yaml` files |
| Roboflow ped-light mAP50 of the kept Model 2 | 0.793 (sweep README) vs 0.792 (v3 README); the evaluation file gives 0.7925 | `results/sweeps/2026-11-30_size_capacity/README.md:12-25`; [sig3] `README.md:20` |
| Model 2 retrain run records | the committed `args.yaml` and `run_signals_v3.bat` contain absolute machine paths, and the script runs without `scripts/resource_monitor.py` (reason given: a 32 GB desktop). CLAUDE.md asks for neither machine paths nor unmonitored runs. No resource peaks are recorded | [sig3] `scripts/windows/run_signals_v3.bat`; `results/signals/yolov8s_640_anchor_v2/args.yaml:4` |
| Rates and hysteresis status | `CrossingScheduler.swift` calls the rates "provisional … subject to Lola's confirmation" and the hysteresis values "proposals". The iOS scheduler decision lists the hysteresis "for team review", and `ARCHITECTURE.md` §5 lists scheduling as Open. The rates are now approved and the 3 s exit is approved as an interface | [ios2] `CrossingScheduler.swift:3-8`; [ios2] `docs/decisions/2026-11-30-ios-alerts-and-scheduler.md:35-39`; `ARCHITECTURE.md:97-105` |
| Crossing-mode entry conditions | Swift enters on Model 1 fraction ≥ 0.005 or a confirmed Model 2 signal or pushbutton track. Lola's reference enters on one Model 1 run with a crosswalk present, a signal head in a decided state, or a pushbutton ≥ 0.40. Both leave after 3 s | [ios2] `CrossingScheduler.swift:6-7`, `:18-24`; [interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md:22-24` |
| LiDAR status wording | the freeze record says "not approved" for v2–v4; its status table does not list the hybrid H (it appears only among the preserved records). The team decision is "rejected for deployment", covering every experimental alternative | `docs/decisions/2026-12-01-lidar-final-freeze.md:15-17` |
| Team decisions not recorded | none of the six decisions in §0 is in `docs/decisions/` on any branch | — |
| `CrossingScheduler` comment | "8 Hz during a crossing"; every 4th frame is 7.5 Hz, which the comment itself explains | [ios2] `CrossingScheduler.swift:3-5` |
| 3A on-device latency | 20.5 ms (earlier two-network benchmark) vs 12.2 ms (integrated benchmark): different builds and set-ups; the speed-up is not investigated | [ios] `results/ios/device_benchmark_v1/README.md:56-65`; [ios2] `results/ios/pipeline_benchmark_v1/README.md:62-66` |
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
| LiDAR v3 / v4 / hybrid | `results/hazards/model3_depth_v3/`, `model3_depth_v4/` (`acceptance.json`, `diagnosis.json`, `hybrid_*`, `frozen_candidate.json`); `docs/decisions/2026-12-01-lidar-v3-registration.md`, `2026-12-01-lidar-v4-registration.md` |
| LiDAR summary and decision | `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md`; `docs/decisions/2026-12-01-lidar-final-freeze.md` |
| Held-out morning walks | `results/hazards/model3_heldout_v1/` (`README.md`, `*_comparison.json`, `event_judgements.json`, `stair_top_trace.txt`, `segments_*.json`, `grade_*.json`); `docs/decisions/2026-12-01-heldout-comparative-amendment.md` |
| Integrated iPhone benchmark | [ios2] `results/ios/pipeline_benchmark_v1/` (`README.md`, `summary.json`, `summary_run1_invalid.json`) |
| iPhone 14 Pro | [ios2] `results/ios/device_validation_iphone14pro_v1/` |
| Current app | [ios2] `deployment/ios/README.md`, `DEMO.md`, `PedAssist/Alerts/CrossingScheduler.swift`, `PedAssist/App/AppModel.swift`; [ios2] `results/ios/models12_parity_v1/` |
| Clips | [viz] `models/hazards/viz/README.md`, `clips.json` |
| Day / night | `results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md`, `results/hazards/model3_night_v1/README.md`, `results/hazards/model3_rgb_v1/README.md` |
| Model 1 | `results/context/lraspp_mbv3_all_384{,_v2}/` |
| Model 2 | `results/signals/yolov8n_640_masked{,_v2}/`; `docs/decisions/2026-11-29-masked-loss-note-for-model2.md` |
| Model 2 retrain (v3) | [sig3] `results/signals/yolov8s_640_anchor_v2/` (`README.md`, `eval_metrics.json`, `args.yaml`, `weights.yaml`, `results.csv`); [sig3] `models/signals/train.py` (`--loss anchor`, `2e0b05e`); `results/sweeps/2026-11-30_size_capacity/signals_yolov8s_640_masked_v2_{args.yaml,eval.json}` |
| Sweep | `results/sweeps/2026-11-30_size_capacity/` |
| Datasets | `docs/datasets/DATASET_REPORT.md`, `results/hazards/dataset_audit_v1/`, `results/hazards/ground_audit_v1/` |
| iPhone | [ios] `results/ios/{device_benchmark_v1,input_shape_v1,parity_nms_v1,models12_parity_v1,coreml_fixture_check_v1,lidar_v1,pose_filter_v1,recordings_v1}/`; [ios] `deployment/ios/README.md`, `DEMO.md` |
| Interpretation | [interp] `docs/decisions/2026-11-30-models-1-2-interpretation.md`, `tests/models/test_interpretation.py` |

## 19. Claims the available evidence does not support

Do not put these on a slide as results. Each one is either untested, or contradicted or only partly supported by the
sources above.

| claim to avoid | why it is not supported | what can be said instead |
|---|---|---|
| "Fixing the loss hurt pushbuttons" or "turning mosaic off caused the drop" | the loss and mosaic changed together; neither effect is isolated (§6.3) | "the corrected mask with mosaic off was not better overall; the two changes are confounded" |
| "The original Model 2 is correct" or "the masked-loss flaw doesn't matter" | the kept checkpoint still has the training error; the comparison only shows the tried alternative was not better | "we kept the original checkpoint because the one corrected alternative we trained was not better" |
| Model 2 v2 vs v3 differences as significant | one seed each, no intervals, small pushbuttons sets (29 pole images) | report the differences, without a significance claim |
| Any accuracy, precision, recall or miss rate on the iPhone walks | no ground truth; event judgements are the developer's, not blind | event counts, lead times and judged events, labelled as such |
| "The slope correction generalises to independent data" | the held-out hill (≤ −16 %) produced no false drop in any version, v1 included | "v4 removed every synthetic and development-night slope false drop; the held-out walks did not test it" |
| "LiDAR v1 has no false drops on held-out data" (as evidence on slopes) | same: the hill was not steep enough; there was also one object-base event judged "none" | "0 continuous-slope false drops on a hill of at most −16 %" |
| "LiDAR reliably warns of stairs" | one held-out descending stair, plus one on each development walk; n is too small for a rate | "at 30 Hz, v1 warned 1.7–2.5 s before each of the three descending stairs observed (two of them development data)" |
| "A single depth frame cannot separate stairs from steep slopes" stated as proven | the source's interpretation from two datasets at 0.1 m cells (A) | "at 0.1 m cells, none of our four formulations managed both" |
| On-device detection quality | the benchmark phone was upside down and the source says its detections "are not meaningful"; no labelled iPhone frames | conversion accuracy on labelled val data (§10) and on-device cost and rates (§12.1) |
| Unplugged, outdoor or long-walk performance | every device run was plugged in, indoors and static; the longest was 10 min | "measured while charging, indoors; thermal `serious` after about 70 s" |
| iPhone 14 Pro performance, or a 14 Pro vs 16 Pro comparison | one 54 s functional check, explicitly "not comparable" | "the app installs and runs on a second LiDAR iPhone" |
| Operation on iPhones without LiDAR | untested; expected from the code only | ⟨PENDING⟩ |
| "Core ML conversion is equivalent to PyTorch" | strict parity failed for every export; the Models 1 / 2 acceptance limits were set after measurement | AP and decision-level agreement figures (§10), each with its limit and when it was set |
| "The scheduler adapts correctly at crossings", or "the 3 s hysteresis is validated" | crossing mode was only forced, or triggered by false evidence indoors; the 3 s exit is approved as an interface, pending integration validation | "the approved two-mode rates are implemented and held on device; their effect at real crossings is not yet measured" |
| Signal reading or pushbutton guidance on the phone | signal speech is disabled; the interpretation on the phone is the scaffold (the approved architecture is not yet merged); Model 2 gave an indoor WALK false positive | Model 2 image-level results on PTL (§6.3), as data-set results |
| Results of the approved interpretation architecture on the phone | PR #7's revised implementation is awaiting code review; no integration results exist | ⟨PENDING⟩ |
| User benefit, safety or "ready for visually impaired users" | no integrated system evaluation, no user study; the app's own text says it gives no guidance | "a developer demonstration of the perception pipeline" |
| Fully independent test results | no dataset reaches Ind-V (§0) | "held-out test partitions with partially verified independence" |
| "The clips are anonymised" | best effort only, explicitly no privacy guarantee | review each clip by eye before showing it |
| 3B false-detection rate on test | no verified-negative test frames | the validation-only $f$, labelled Dev (§6.4) |
| Model 1 / Model 2 accuracy on real crossings | parity frames from the development walks only; no labels | the public test-split results (§6.2, §6.3) |
| "The warning time is enough to stop safely" | no requirement or user analysis exists; v1 lead times at 30 Hz are 1.7–2.5 s (0.73 s at 5 Hz on the night walk), with the edge 0.9–1.8 m ahead | the measured lead times and edge distances, without a sufficiency claim |
