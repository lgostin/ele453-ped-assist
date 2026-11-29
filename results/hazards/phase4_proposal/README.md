# Model 3 Phase 4: expanded data, leakage-reduced v2 views, masked unified training (proposal)

2026-11-29, branch `feat/hazards-foundation` (Phase 3 milestone `5ebb12f`, pushed). **Status: prepared and
smoke-tested; no full training run, no test split evaluated. Stops at the approval checkpoint (section 12).**
All v1 checkpoints, results and prepared sets are unchanged.

## 1. What was done

| step | where | result |
|---|---|---|
| Review the independent investigation (`<data root>/reports/phase4_investigation/`, finished 13:05, nothing running) | sections 2–3 | its RDD2022 findings reproduced exactly |
| Copy the official RDD2022 XML into a new read-only dataset folder | `datasets/RDD2022_official_xml/` | 38,385 files, `SHA256SUMS` (sha256 of that list `225d046d…`), byte-identical to the investigation's copy |
| Global duplicate / scene groups across all 12 audited datasets | `data/audit/global_groups.py` | 107,230 images, 84,913 groups, 6,384 PTL scene edges (`global_groups_summary.json`) |
| Verify pedestrian-view 3B negatives by eye | `models/hazards/ground/review_negatives.py`, `review_3b_negatives.csv` | 209 train + 143 val WalkScapes frames verified, 59 rejected |
| Build v2 views | `data/preparation/prepare_hazards_v2.py` | 3 views, 22,707 images, 109,235 boxes, **0 problems** on re-reading every label |
| Class-loss masking | `models/hazards/masked_loss.py`, `tests/models/test_masked_loss.py` | 6 gradient tests pass; 55 / 55 repository tests pass |
| 3B metrics against inflated boxes | `models/hazards/ground/eval_3b.py` | area precision, box-size ratio, false alarms on verified sidewalks |
| Smoke test + data-loading benchmark | `models/hazards/obstacles/train_3a.py --masked --mosaic 0` | 2 + 3×3 epochs, all within budget |
| External dataset facts (web, CPU only, no image download) | section 9 | SANPO, Vistas, Beihang, ExoNet, SideGuide, NYU, COCO, ROD licences |

## 2. Independent investigation: summary and verification

| finding | verified here? |
|---|---|
| The RDD2022 HF mirror's `pothole` class is D44 lane-blur 5,053, D50 manholes 3,579, Repair 1,046, D43 793 … and **2** real potholes; 6,538 of 6,544 official D40 potholes are missing; 1,231 pothole images are labelled empty | **yes**: every mirror image pairs with its official XML by name, 0 filename or size mismatches over 38,385; same counts |
| After dropping China_Drone (top-down) and Norway (58 % of potholes < 8 px at 640): **3,354 images, 5,997 D40 boxes** | **yes**, exactly (long side ≥ 8 px at 640) |
| ROD is single-class collections (96 % one class); an "include" tier of 4,497 images / 2,901 photos of street furniture is usable with masking | tier table used as is; licences re-checked (section 8) |
| No open pedestrian-view boxes for bollards, trip hazards, fallen objects; SANPO, Vistas, Beihang, SideGuide are the candidates | sizes and licences pinned down (section 9); **Vistas' licence forbids derived labels** |
| Proposed 18-class unified ontology, about 20k images, about 2 h at 640 | compared with the 13-class design in section 8 |

## 3. Leakage control (ADR 0007, still proposed)

**Global groups** (`data/audit/global_groups.py`): union–find over (1) each audit's leak groups, (2) byte-identical
cross-dataset pairs and pHash distance ≤ 6 pairs for the four dataset pairs confirmed by eye (GuideCaneOD + PTL,
ROD + RDD2022 / Roboflow lights / TLoNY). PTL shots of one photographer series within 2 frames are kept as
**one-hop scene edges**, not joined: joining them transitively chained whole series into groups of 400–570 photos
spanning all PTL splits (first attempt, discarded).

**Rule for every v2 training view:** a training image is excluded when its global group, or a group one scene edge
away, contains an evaluation image: an official val/test image of PTL, CeyMo, WalkScapes, Roboflow lights or TLoNY,
or a val/test image of the v2 pool itself. The Models 1/2 partition is *not* finalised here; this only keeps
Model 3 training away from their evaluation images.

| effect | count |
|---|---|
| GuideCaneOD train images excluded | **642 of 10,684 (6.0 %)**: 630 are within 2 shots of a PTL val/test photo (PTL's own split is not by scene, so almost every PTL-derived GuideCaneOD photo neighbours a PTL eval shot) |
| training boxes lost | person −2,698, pole −3,303, vehicle −2,229, fire_hydrant −165, dog −11 (Shanghai crossings) |
| v1 evaluation partitions | **unchanged** (GuideCaneOD official val/test; IndianFootpath and HRP4K v1 splits) so v1 and v2 compare on the same images |

Residual: pHash is not flip-aware; per-audit groups still carry Phase 2's look-alike road links (over-grouping,
harmless); GuideCaneOD's non-PTL sources have no names that reveal scenes.

## 4. v2 prepared views (`<data root>/prepared/`, `prepared_v2_stats.json`, snapshot `data/manifests/prepared/hazards_v2/`)

All images are hard links to the originals; v1 labels reused for GuideCaneOD / IndianFootpath / HRP4K.

| view | train | val (selection) | test (held out) | classes |
|---|---|---|---|---|
| `hazards_3a/yolo_v2` | 10,042 GuideCaneOD | 2,259 GuideCaneOD (= v1 val) | 2,294 | 12 |
| `hazards_3b/yolo_v2` `data_v2a.yaml` | v1 3B (IndianFootpath 394 ×3, HRP4K 2,158) + WalkScapes 209 ×3 = 3,967 listings | IndianFootpath 81 + WalkScapes 143 | IF 86, HRP4K 836, RDD 336 | 1 |
| `hazards_3b/yolo_v2` `data_v2b.yaml` | v2a + RDD2022 2,682 = 6,649 listings | same | same | 1 |
| `environment/yolo_v1` | all of the above, 16,691 listings | GuideCaneOD 2,259 (`val_3b.txt` separately) | | 13 |

Train boxes (unified view, unique images): person 11,969 · vehicle 13,806 · pole 11,619 · tree 7,741 · surface_damage
7,617 · cone_barrel 4,318 · two_wheeler 3,975 · bollard 3,555 · barrier 2,912 · trash_bin 1,464 · fire_hydrant 787 ·
dog 704 · stairs 600. Annotation availability (`configs/datasets/ontology.yaml`, `environment_v1`, proposed):
GuideCaneOD exhaustive for the 12 3A classes; IndianFootpath, HRP4K, RDD2022, WalkScapes exhaustive for
`surface_damage` only. Everything else is masked.

## 5. RDD2022 and cracks

- **Recovered:** D40 only, 5 countries, 2 EXIF-rotated India images excluded, positives only (3,354 images). Split
  80/10/10 by global group (the mirror's split leaks; 1 group holds 1,168 look-alike images). RDD is
  supplementary: never a headline, its test split stays closed.
- **Do cracks supervise `surface_damage`?** Hit rate of 3B v1 (conf 0.25) on 600 random RDD images, region hit =
  ≥ 30 % of the box covered by predictions; chance = mean image share covered by predictions = 0.030
  (`rdd2022_code_response_3b_v1.json`):

  | D40 pothole | D50 manhole | D20 alligator | D10 transverse | D00 longitudinal |
  |---|---|---|---|---|
  | 0.287 (9.7×) | 0.119 (4.0×) | 0.048 (1.6×) | 0.036 | 0.031 |

  Under the current labels (IndianFootpath + HRP4K) cracks are not damage, so they stay background. Making them
  positive would redefine the class towards non-trip hazards. Manholes are a known false-alarm source, so keeping
  them as background helps. D20 appears in 44 % of pothole images: a D20-as-positive ablation is possible but not
  recommended.

## 6. 3B: verified negatives and metrics that cannot be inflated

**Negatives.** Candidates: WalkScapes frames whose lower half is ≥ 40 % `sidewalk` (train: fixed random 240 of 805
not linked to WalkScapes eval; val: all 171). Each sheet showed the lower 60 % of 12 frames with 3B v1 detections;
rejected: any visible broken / missing / sunken paver, hole, pothole, broken edge, excavation, unpaved ground,
blur, or anything ambiguous. Verdicts and reasons: `review_3b_negatives.csv`. 31 / 240 train and 28 / 171 val
rejected. Many rejections are exactly where v1 fired, i.e. real unlabelled damage: **59 frames are candidates
for new pedestrian-view damage labels.** One reviewer at about 400 px per tile: hairline cracks were accepted, and
small damage can be missed.

**New metrics** (`eval_3b.py`): $P$ = union of predicted boxes, $D$ = union of labelled damage, $I$ = the image.

$$\text{predicted area share} = \frac{|P|}{|I|}, \qquad \text{area precision} = \frac{\sum |P \cap D|}{\sum |P|}, \qquad \text{damage area share} = \frac{|D|}{|I|}.$$

If area precision is no larger than the damage area share, boxes are as good as randomly placed. Also: the best
IoU between one predicted box and each found region's bounding box, the median area ratio of that box to the
region's box, and the share of undamaged images with any detection.

**3B v1 on the fixed v2 validation partition** (`eval_3b_v1_on_v2_val.json`; reproduces v1's IndianFootpath and HRP4K numbers):

| source | region recall | predicted area share | damage area share | area precision | best IoU | size ratio | false alarms |
|---|---|---|---|---|---|---|---|
| IndianFootpath (81) | 0.679 | **0.347** | 0.136 | **0.307** | 0.525 | 1.17 | 0.75 / damaged image |
| HRP4K (851) | 0.387 | 0.003 | 0.003 | 0.367 | 0.662 | 0.90 | 0.14 / undamaged image |
| RDD2022 (336) | 0.225 | 0.041 | 0.027 | 0.084 | 0.390 | 0.90 | 0.34 / damaged image |
| **WalkScapes verified sidewalks (143)** | | | | | | | **0.259 / image; 21.0 % of images** |

Reading: v1's 0.68 IndianFootpath region recall is partly bought with area: its boxes cover 35 % of a damaged image
while damage covers 14 %, and only 31 % of the predicted area is on damage (2.3× chance). The best box per found
region is about region-sized (ratio 1.17), so the excess is extra boxes rather than one huge box. On ordinary
sidewalks v1 fires on 1 frame in 5 (leaf litter, manholes, cobbles, stains, kerb edges). These are the numbers 3B v2 must beat.

## 7. Partial annotation: masked training

For anchor $a$ in image $i$ and class $c$, with $p_{ac}$ the predicted probability, $t_{ac}$ the task-aligned
target, $E(i)$ the classes exhaustively labelled by the source of image $i$, and $\text{pos}(a, c) = 1$ when the
assigner gives anchor $a$ a labelled box of class $c$:

$$L_{\text{cls}} = \frac{1}{\sum_{a,c} t_{ac}} \sum_{a}\sum_{c} w_{ac}\,\mathrm{BCE}(p_{ac}, t_{ac}), \qquad
w_{ac} = \max\big(\mathbb{1}[c \in E(i)],\ \text{pos}(a, c)\big).$$

- Exhaustive classes train as usual (absence = background). Unknown classes get no gradient either way. A labelled
  box always trains its own class on its positive anchors, even when its source is not exhaustive for that class
  (a ROD cone), while the rest of that image stays unknown for cones (ROD leaves other cones unlabelled).
- **Difference from Model 2's `masked.py` (Lola, `origin/models-1-2/v1`):** that version masks by source only
  ($w_{ac} = \mathbb{1}[c \in E(i)]$) and trains with mosaic on. Ultralytics' mosaic reports only the first tile's
  `im_file` (`ultralytics/data/augment.py:770`), so 3 of 4 tiles get another source's mask: unlabelled classes of
  those tiles are trained as background, and their labelled boxes can lose their classification gradient. The test
  `test_source_level_mask_would_drop_positive_gradient` reproduces that.
- **Mixing:** `check_no_mixing` refuses mosaic, MixUp, CutMix and copy-paste whenever sources have different masks.
  Same-source mosaic is a later option (a custom tile sampler), not built.
- **Compatibility with Ultralytics 8.4.220:** the mask is applied through the loss's own `class_weights` hook right
  after assignment; the criterion is attached to the live model in `on_train_start`, and checkpoints are saved from
  the EMA copy with the criterion stripped (`trainer.py:811`), so **weights load as a plain `DetectionModel`**
  (verified). The trainer resets the criterion only for distillation and for resumed one-to-one heads (not YOLOv8).
  `train_3a.py --resume … --masked` re-attaches the masks (callbacks are not saved); a guard asserts the masked loss
  at every epoch end. The resume path is reviewed but was not exercised in a run.
- **Tests** (`tests/models/test_masked_loss.py`, real YOLOv8n, CPU, about 2 s): unknown classes get exactly zero
  gradient; positive anchors of a partially labelled box keep a non-zero gradient; an exhaustive image supervises every
  class on its background anchors; with all classes exhaustive the gradient equals Ultralytics' plain loss; mixing
  is refused for different masks.
- **Limit:** masking cannot repair a missing box of a class that *is* exhaustive for its source (IndianFootpath's
  unlabelled damage, GuideCaneOD's 11 % unlabelled people): that stays label noise.

**Smoke test** (unified view, 1,600 random training entries from all 5 sources, 400 val, `--masked --mosaic 0`,
batch 16, 4 workers, no cache, 2 epochs): runs end to end, val mAP50 0.171 → 0.256, peaks 3.7 GB GPU memory,
24 % RAM, job 12.4 GB, no leftover processes (`smoke_env_masked_results.csv`, `resources_smoke_env_masked.json`).

**Loading benchmark** (3,200 unique training images + 400 val, same settings, 3 epochs; epoch 1 includes caching):

| cache | s / epoch (steady) | images / s incl. val | peak job RAM | extra disk |
|---|---|---|---|---|
| **none** | 10.7 | 300 | 13.3 GB | 0 |
| disk | 9.6 | 334 | 12.6 GB | 22 GB for 3,600 images (Ultralytics stores full-resolution arrays: 4K HRP4K, 6K IndianFootpath) |
| ram | 9.1 | 351 | 21.1 GB (+8 GB for 3,600 images: every Windows worker holds a copy) | 0 |

**Recommendation: no cache.** It is only 15 % slower; RAM caching the full view would exceed the RAM budget, and the disk
cache would need over 100 GB. The benchmark's disk cache was deleted.

## 8. Ontology: 13 classes vs the investigation's 18

Extra classes in the 18-class proposal: bench, bicycle_rack, utility_cabinet, planter (ROD only), and `pothole`
split from `surface_damage`. Distinct photos (one per Roboflow source photo) in the ROD include tier, by licence:

| class | established (MIT field photos / CC BY) | unknown or restricted | other sources | pedestrian-view evaluation data |
|---|---|---|---|---|
| bench | 279 photos, 305 boxes | 0 | COCO bench (exhaustive) | none (GuideCaneOD does not label benches) |
| bicycle_rack | 0 | 176 (source unidentified) | SANPO bike rack | none |
| utility_cabinet | 0 confirmed | 180 (probably in-house) | none usable | none |
| planter | 0 confirmed | 121 (probably in-house) | none | none |
| pothole vs surface_damage | | | | IndianFootpath does not separate potholes from broken paving |

**Recommendation: keep 13 classes for Phase 4.** Each new class would have under 300 close-up photos, at most one
object per image, 170–400 px median box (not walking-distance scale), and no independent test data, so its accuracy
could only be measured on ~40 held-out ROD photos. Splitting `pothole` creates a boundary the pedestrian-view labels
cannot support. Bench is the strongest candidate for a later 14th class, if the COCO subset is approved.

ROD for the existing classes (established licence only): fire_hydrant 255 photos, trash_bin 144, cone_barrel 197,
stairs 159 (+179 probably in-house); excluded: 507 stock cone photos (iStock/Getty), 550 unlicensed `dataadd` stairs,
barrels (unknown source). Licence rule (research pass, from the ROD repository's committed Roboflow READMEs and
the paper's tables): original stem `IMG_####` = the authors' field photos (MIT); CC BY sources named by stem.
**Not yet in a prepared view**: waits for approval (section 12).

## 9. Additional datasets (no download started)

| dataset | usable subset | download | licence | fit | priority |
|---|---|---|---|---|---|
| **COCO 2017 dog + fire hydrant** | 6,307 images (train 4,385 dog / 1,711 hydrant; val 177 / 86) | 1.02 GB (per image) | annotations CC BY 4.0; images Flickr: 4,367 non-commercial, 1,954 no-derivatives | exhaustive for person, vehicle, two_wheeler, dog, hydrant (and bench); masks the rest | **1: the direct fix for dog / hydrant** |
| **SideGuide** (Testworks form) | 350k sidewalk images with boxes, 29 classes incl. **bollard**, pole, barricade, hydrant, tree trunk | not stated | non-commercial, no redistribution; non-Korean academics can apply (AI-Hub itself: Korean nationals only) | the only open pedestrian-view bollard boxes | **2: request now** (needs a person to fill the form) |
| **SANPO-Real** | 18,787 human-annotated frames, 237 sessions (chest 11,964) | 64.6 GB all; 41.4 GB chest; 21.8 GB every 3rd human frame | CC BY 4.0 | pedestrian / rider / stairs / pole / bike rack / tree / vehicle instances; curb semantic only; no bollard, cone, bin, hydrant (inside `obstacle`, so masked) | 3: pilot with the 21.8 GB subset after 640 results |
| Beihang RGB-D stair (+ stair-line) | 2,276 + 556 images, edge lines + riser/tread masks | 0.23 GB (+0.17 GB) | CC BY 4.0 | step edges: segmentation / geometry, not boxes | 4: for a later curb / step head |
| ExoNet | `Labels.csv` only (stair transitions, image-level) | 20 MB, login | CC BY 4.0 | evaluation index only | low |
| Mapillary Vistas v2 | | 29.3 GB | CC BY-NC-SA + Research Use License that **forbids derived labels** | boxes from its masks are not licensed | **do not use** |
| NYU curb | 2,133 chest-height photos | not released | | email the authors | request only |

Curbs and step edges stay out of the detector (long, thin, perspective-dependent; a box is ill-posed). They belong
to a segmentation or geometry output, which is a shared-contract decision (ADR 0006).

## 10. Proposed training campaign (one variable per step; YOLOv8n, 640 px, batch 16, 4 workers, no cache)

Time estimates use the measured 300–350 images/s (masked, mosaic off) and v1's 29.5 s/epoch for 10.7k GuideCaneOD
images; HRP4K's 4K JPEG decoding makes 3B epochs slower per image (range given). Peak: about 4 GB GPU memory,
13 GB job RAM, ≤ 25 % system RAM at 640 (measured); 960: about 8 GB GPU memory estimated (batch 8 if needed).

| # | experiment | unique train images (listings / epoch) | change vs reference | est. time (100 ep.) | success criterion |
|---|---|---|---|---|---|
| E1 | 3A v2 clean | 10,042 (10,042) | v1 data minus 642 leak-linked images; mosaic on | 1.0 h | honest new baseline; v1 val numbers are slightly optimistic |
| E2 | 3A v2, mosaic off | 10,042 | E1 with `--mosaic 0` | 1.0 h | measures the price of the masking constraint; > 0.02 mAP50-95 loss justifies same-source mosaic |
| E3 | 3B v2a | 2,761 (3,967) | v1 + verified negatives | 0.4–0.8 h | WalkScapes images with a detection 21 % → ≤ 10 %; IndianFootpath region recall within −0.05; area precision ≥ 0.31 |
| E4 | 3B v2b | 5,443 (6,649) | E3 + RDD2022 potholes | 0.6–1.0 h | high-severity region recall up, WalkScapes false alarms not worse |
| E5 | **unified 13 masked** | 15,485 (16,691) | 3A v2 + best 3B data, one network, mosaic off | 1.5–2.2 h | per 3A class ΔAP50-95 ≥ −0.01 vs E2 on GuideCaneOD val; surface_damage region recall within −0.05 and false alarms not worse than E3/E4; one pass instead of two |
| E6 | 3A + ROD (established) + COCO dog / hydrant, masked | ≈ 10,042 + 755 + ≈ 6,000 | E2 + new sources | 1.6–2.0 h | dog AP50 ≥ COCO model (0.701), hydrant ≥ 0.625, person / vehicle / two-wheeler within −0.01 |
| E7 | conditional: 960 px of the best 640 configuration | same | input size only | ×2.25 (≈ 2.3–5 h) | only if small classes (bollard, pole, cone) gain ≥ 0.03 AP50; deployment cost 19.7 vs 8.8 GFLOPs |

Core sequence E1–E5 ≈ 4.5–6 GPU hours, one job at a time under `resource_monitor.py --suspend`. E6 needs the
ROD / COCO approvals; E7 needs E1–E6 results. Model selection: Ultralytics picks `best.pt` from GuideCaneOD val
only, so for E5 every 5th epoch is kept and the epoch is chosen afterwards by a combined criterion (mean of the 3A
fitness on GuideCaneOD val and the 3B fitness on IndianFootpath + WalkScapes val); decision needed.

**Deployment effect:** Model 3 today needs two passes (3A + 3B: 17.6 GFLOPs at 640, CPU ≈ 22 ms). The unified model is
one pass (8.8 GFLOPs, CPU ≈ 11 ms) with the same 3.1 M parameters plus one output class. 960 px would cost 19.7 GFLOPs.

## 11. Independent Syracuse evaluation set (plan; never used for training or thresholds)

- **Capture:** 2 people, phone at chest height (≈ 1.3 m, portrait, 30 fps video + stills), about 30 walks of 5–10 min
  around campus, downtown and residential streets; morning / noon / dusk / night, dry / wet / snow, sun / overcast.
  Record route, date and weather per walk; blur faces and plates before any sharing.
- **Content quotas (frames sampled at 1 per 2 s, then balanced):** ordinary sidewalks without damage (hard negatives:
  manholes, leaves, cobbles, stains, shadows, tactile paving) 30 %; crossings and curb ramps 15 %; obstacles
  (poles, bollards, bins, hydrants, cones, barriers, parked bikes / scooters, sandwich boards, fallen objects) 25 %;
  stairs and kerb drops 10 %; pavement damage (cracks, heaves, missing pavers, potholes) 20 %.
- **Annotation:** about 1,500 frames; boxes for the 13 classes (all instances: exhaustive), damage boxes with severity
  (trip edge ≥ 2 cm / broken / cosmetic), kerb-drop and step-edge polylines for a later geometry head; two annotators
  on a 10 % overlap to measure agreement.
- **Protocol:** whole walks are the evaluation unit (no frame of a walk elsewhere); metrics per class, region recall
  per severity, false alarms per minute on the damage-free walks, and end-to-end alert timing on the videos.

## 12. Decisions requiring approval

1. **Dataset composition (section 4)** and the leakage rule that removes 642 GuideCaneOD training images.
2. **Masking strategy (section 7)**: per-image exhaustive classes + positive-anchor rule, mosaic / MixUp off for mixed
   sources; same-source mosaic only after E2.
3. **Experiment sequence E1–E5 (section 10)** and the unified model-selection rule.
4. **13 classes now** (bench later), not the 18-class proposal.
5. **ROD**: use only the established-licence photos (hydrant 255, bins 144, field cones 197, stairs 159, +179
   probable) for internal coursework training, no figures or redistribution; ask the ROD authors about the rest.
6. **COCO dog / hydrant download (1.02 GB)**, including whether no-derivatives / non-commercial Flickr images are
   acceptable for coursework training (or filter to the permissive subset).
7. **SideGuide access request** (a team member must submit the form) and the SANPO pilot (21.8 GB).
8. ADR 0007 is still proposed. Note: Lola's branch `models-1-2/v1` also adds an ADR numbered 0007; one must be renumbered at merge.

Files here: `global_groups_summary.json`, `prepared_v2_stats.json`, `review_3b_negatives.csv`,
`rdd2022_code_response_3b_v1.json`, `eval_3b_v1_on_v2_val.json`, `smoke_env_masked_results.csv`,
`bench_cache_*_results.csv`, `resources_*.json` (peaks of every GPU / inference job in this phase).
