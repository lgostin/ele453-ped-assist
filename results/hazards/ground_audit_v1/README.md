# Model 3B ground-hazard datasets: audit and architecture recommendation (Phase 2B)

Audited 2026-11-29 on CPU while Model 3A trained. Datasets: RDD2022, IndianFootpath, ProjectSidewalk (new) and
HRP4K (from Phase 2A, re-included for duplicate checks). Figures are in `<data root>/reports/figures/contact_sheets_ground/`,
not in git: they show third-party images (Street View crops cannot be redistributed; RDD2022 is share-alike).

```powershell
python data/download/verify_downloads.py --hf <datasets>/RDD2022 <datasets>/ProjectSidewalk --out <file>
python data/audit/audit_datasets.py --datasets rdd2022 indian_footpath project_sidewalk hrp4k --workers 6 --out "$env:PED_ASSIST_DATA_ROOT/reports/audit_ground"
python data/audit/make_contact_sheets.py --audit-dir <that folder> --out <data root>/reports/figures/contact_sheets_ground --crop-datasets rdd2022 hrp4k
python data/audit/cross_dataset_duplicates.py --audit-dirs <data root>/reports/audit <data root>/reports/audit_hazards <data root>/reports/audit_ground --out <data root>/reports/audit_cross
```

## 1. Inventory and integrity

| | RDD2022 | IndianFootpath | ProjectSidewalk |
|---|---|---|---|
| Source | HF mirror of the public RDD2022 train release, 4-class export, commit `e26867b9` | Zenodo record 15414238 | HF mirror, `Validated/SurfaceProblem.zip`, commit `6e3a116a` |
| Download check | 76,787 / 76,787 files match HF hashes | 4 / 4 files match Zenodo MD5 | 2 / 2 files match HF hashes (28.3 GB zip) |
| Shipped as | sharded YOLO folders + per-shard `metadata.jsonl` | one 4.5 GB zip, extracted next to it | one zip, extracted next to it |
| Images (train / val / test) | 38,385 (26,869 / 5,758 / 5,758) | 583 (411 / 85 / 87) | 9,092 (7,282 / 0 / 1,810) |
| Labels | 59,167 boxes, 4 classes; 12,955 images (34 %) without boxes | one binary damage mask per image + image-level severity (low 130 / medium 262 / high 191) | one point (normalised x, y) per crop + 13 multi-label surface tags |
| Viewpoint | car dashcam / phone (Japan, India, Czech, Norway, US), motorbike and drone (China) | **pedestrian, close range, footpaths in India** | Google Street View from the road; sidewalk at 5–20 m |
| Resolution | 512–720 px squares; Norway 4040×2035 | 6000×4000 (73 %), 1500×1000, 1800×1200 | 1440×960 |
| Licence | CC BY-SA 4.0 | CC BY 4.0 | MIT notice on the mirror; the pixels are Google Street View imagery under Google's terms |

All 52,146 images (with HRP4K) decode. Label-to-image pairing is complete (no missing or orphan labels or masks, no crop missing
from the CSVs). Every RDD2022 YOLO file agrees with its `metadata.jsonl`. Details: `audit/issues_by_code.csv`.

- **IndianFootpath:** 432 of 583 files are MPO (multi-picture JPEG from the camera; they decode as JPEG). 9 images carry
  an EXIF rotation; their masks match the displayed (rotated) orientation, so apply EXIF before pairing. 47 masks are not strictly 0/255
  (values 1–9 and 247–254 at polygon edges, from resampling): threshold at 128. Damage covers a median 8.5 % of the
  image (quartiles 3 % / 22 %). Masks are generous polygons, sometimes a rectangle around several broken pavers.
- **RDD2022:** 2 EXIF-rotated images, 16 duplicate boxes, 3 boxes under 2 px. Median box short side 51 px at 640.
- **ProjectSidewalk:** 37 crops have no tag. Tags: grass 4,025, cracks 3,524, bumpy 1,763, height-difference 1,694,
  uneven-slanted 1,672, narrow-sidewalk 611, brick-cobblestone 461, very-broken 400, sand-gravel 252, others < 75.

## 2. Annotation problems

**The RDD2022 mirror's `pothole` class is mostly not potholes.** Crops of class 3 (`crops_rdd2022_pothole_*.jpg`):

| country | class-3 boxes | what the 36 sampled crops show |
|---|---|---|
| Japan | 8,284 (77 % of the class) | manhole covers, worn lane lines, faded crosswalks, arrows; almost no potholes |
| India | 1,372 | mostly faded lane markings; a few dark patches |
| China_MotorBike | 277 | asphalt repair patches and manholes |
| Czech, Norway, US | 0 | |

These look like RDD's D43 (crosswalk blur), D44 (white-line blur) and D50 (manhole) codes. The mirror says it dropped
"class 4 (other)" from an earlier third-party YOLO conversion, so that conversion probably folded them into class 3.
`metadata.jsonl` repeats the same labels, so the error is upstream of the mirror. The crack classes are mostly
cracks; `alligator_crack` also contains plain or marked surfaces. **Do not use this export's class 3. To use RDD2022
potholes, map D40 directly from the official per-country Pascal VOC XML release** (github.com/sekilab/RoadDamageDetector).

**ProjectSidewalk labels are one point per row, not per image.** 967 crops form 446 groups of byte-identical
images. Every group has different points (several problems labelled on the same Street View view), and 215 groups
share their tags. A row's point marks one problem; other problems in the same image are labelled only in sibling
rows or not at all, so negatives cannot be inferred. Tags describe the sidewalk area near the point, not an object.

**IndianFootpath extents are ambiguous.** 9 photos appear twice under two names (10xx and 40xx), each copy with its
own mask. The mask IoU of the two copies ranges from 0.15 to 0.79 (median 0.55). This is effectively an
inter-annotator agreement measure: a pixel-IoU score near 0.5 is the ceiling this data supports.

## 3. Duplicates and leakage

pHash distance ≤ 6, plus file-number neighbours within distance 16, joined into leak groups (Phase 2A method).
"Eval images linked to train" = val / test images whose leak group contains a train image.

| dataset | groups spanning splits | eval images linked to train | what the pairs are |
|---|---|---|---|
| RDD2022 | 813 (4,016 images) | valid 756 / 5,758 (13 %), test 709 / 5,758 (12 %) | frames of the same drive: Japan_000889 (train) and Japan_004347 (test) show the same intersection. 1,597 of the cross-split pairs are Norway; the mirror's 70/15/15 re-split was not grouped |
| IndianFootpath | 30 (60 images) | val 14 / 85, test 9 / 87 | the 9 re-annotated photos, plus consecutive shots of the same spot |
| ProjectSidewalk | 153 (362 images) | test 163 / 1,810 (9 %) | byte-identical crops of one Street View view in both splits |
| HRP4K | 11 (48 images) | valid 15 / 900, test 3 / 900 | look-alike roads (Phase 2A) |

None of these three datasets can be used with its official split for a leak-free evaluation. Regroup by leak group
(as for ROD) before any training, keeping each official test split where possible and removing linked train images.

Cross-dataset (all 12 audited datasets): see section 6.

## 4. Suitability for pedestrian ground-hazard perception

| | RDD2022 | HRP4K | IndianFootpath | ProjectSidewalk |
|---|---|---|---|---|
| Hazard relevance | potholes yes (once relabelled from XML); line cracks are not trip hazards | potholes | broken / missing pavers, holes, open edges: **exactly the target** | height-difference, uneven-slanted, very-broken tags; weak |
| Viewpoint gap | large (road from a car or drone) | large (road, distant: median pothole 6 px at 640) | none | large (from the road), mid-range |
| Label type | boxes | boxes | masks | points + tags |
| Completeness | exhaustive for its codes, but class 3 corrupted | exhaustive (Phase 2A) | one mask per image, extents ambiguous | not exhaustive |
| Size | 38k images (potholes from Japan and India only) | 4k | 583 | 9k (8.6k distinct) |

## 5. Model 3B recommendation

**Recommended: a lightweight single-class detector, YOLOv8n `surface_damage` at 640 px**, trained with the same
script as 3A, using the data roles below. Segmentation stays as the alternative to test if the detector fails on
IndianFootpath.

| | detection (YOLOv8n) | semantic segmentation (e.g. LRASPP-MobileNetV3, Model 1's planned family) |
|---|---|---|
| Fits the runtime | yes: the shared detection contract, IoU tracker, corridor test (box bottom edge) and distance proxy $h/H$ all take boxes | needs a mask contract and corridor-overlap logic: a shared-interface change the team must agree first |
| Training data | boxes from HRP4K (+ RDD2022 D40 after relabelling); IndianFootpath masks convert to boxes by connected components (`component_boxes` in `prepare_crossing_context.py`) | only IndianFootpath has masks (411 train images); boxes cannot become masks |
| Label noise | box extent matters less; region-level hits tolerate the 0.55 annotator agreement | pixel loss is trained on extents that two annotators drew with median IoU 0.55 |
| Tooling | same Ultralytics training, export and Edge TPU path as 3A; could later merge into 3A as a 13th class | new training loop, metrics and export path |
| Output quality | a box around an amorphous region; long cracks give large thin boxes | pixel extent, natural corridor overlap; better for wide damaged areas |

Evaluate at **region level, not pixel IoU**: a damaged region counts as found when a detection overlaps it (for
example $|B \cap M| / |M| \ge 0.3$, where $B$ is the box and $M$ the region's mask pixels); report recall per
severity and false alarms per image on undamaged frames. The 0.55 annotator agreement makes box IoU ≥ 0.5 an unfair bar.

Dataset roles:

| dataset | role | condition |
|---|---|---|
| IndianFootpath | **primary**: fine-tuning (train), model selection (val), headline pedestrian-view test (test) | regroup splits by leak group; the 9 doubled photos go to one split; masks → boxes with a minimum area |
| HRP4K | **supplementary** pre-training for potholes | large potholes only matter; drop boxes under about 8 px at 640 or train at higher resolution |
| RDD2022 | **supplementary**, only after re-deriving D40 from the official XML; crack classes not used | regroup by leak group; drop `China_Drone` (top-down) |
| ProjectSidewalk | **external evaluation only**: point-hit recall per tag (height-difference, uneven-slanted, very-broken) | no precision possible (labels not exhaustive); deduplicate by image hash; images never published |
| WalkScapes `obstacle` / `ground` | optional negatives (pedestrian-view undamaged ground) | audited for Model 1; CC BY-NC 4.0 |

Not recommended: Canny proposals (concluded, `results/hazards/proposals_hrp4k_v1/`); a crop classifier on
ProjectSidewalk points (weak labels, Street View terms); using the RDD2022 mirror's class 3.

## 6. Cross-dataset duplicates

`data/audit/cross_dataset_duplicates.py` joins the three audits (Models 1/2, Phase 2A hazards, this one): 107,230
images from 12 datasets, every pair from different datasets with pHash distance ≤ 10 (`cross_dataset_summary.json`).
This closes the Phase 2A gap (WalkScapes and the Models 1/2 sets were never compared with the Model 3 sets).
Not flip-aware. Pairs at distance 8–10 between road datasets are look-alike roads (Phase 2A sheets); the findings
below use distance ≤ 6.

| datasets | pairs at d ≤ 6 | what they are |
|---|---|---|
| **GuideCaneOD + PTL** | 1,397 (1,103 byte-identical) | **GuideCaneOD contains 1,078 PTL photos** (Shanghai crossings, PTL photographer series `sam_`, `john_`, `heon_`): 745 in GuideCaneOD train, 62 val, 271 test |
| ROD + RDD2022 | 12 (9 byte-identical) | RDD2022 road photos inside ROD (11 ROD images, train / valid) |
| ROD + Roboflow pedestrian lights | 7 | the same Roboflow photos in both (4 ROD images) |
| ROD + TLoNY | 1 | one shared image |
| all other pairs of datasets | 0–8 each at d = 6, none confirmed | look-alike roads and crossings |

Consequences:

- **GuideCaneOD's split is not scene-independent.** PTL file names give the photographer and shot order. Of the
  PTL-derived GuideCaneOD eval images, 28 / 62 val and 73 / 271 test have a train image by the same photographer
  within 2 shots (same crossing, seconds apart). That is 1.2 % of val and 3.2 % of test overall. The 3A run keeps
  the official split; `results/hazards/3a_guidecane_v1/guidecane_ptl_overlap.csv` lists these images
  (`train_shot_within_2`) so final scores can also be reported without them. The same must be assumed for
  GuideCaneOD's other sources, where no file names reveal it.
- **Model 2 (PTL) must not train on these GuideCaneOD photos** if it ever uses GuideCaneOD's light boxes:
  GuideCaneOD train holds 85 PTL-test and 132 PTL-validation photos (distinct images). Evaluating 3A on PTL is contaminated likewise.
- ROD (not used now) must drop its 11 RDD2022 and 4 Roboflow-light images before any combination with those sets.

## 7. Open items

- Re-download RDD2022 from the official release (XML) before using its potholes; the current export stays as is.
- Ask the team to decide whether 3B outputs boxes (current contracts) or masks (contract change).
- The ProjectSidewalk crops are Street View imagery: keep them local, never in figures or the repo.
- Raised edges and kerbs still have no direct box or mask label (ProjectSidewalk `height-difference` is a weak tag).

Attribution: RDD2022, Arya et al., arXiv 2209.08538 (CC BY-SA 4.0). Indian Footpath Damage Segmentation Dataset,
Chakurkar 2025, doi:10.5281/zenodo.15414238 (CC BY 4.0). HRP4K, Chen et al., Scientific Data 13, 961 (2026) (CC BY 4.0).
Project Sidewalk, University of Washington Makeability Lab.
