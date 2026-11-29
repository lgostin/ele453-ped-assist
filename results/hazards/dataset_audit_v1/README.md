# Model 3 dataset audit v1: ROD, GuideCaneOD, HRP4K (Phase 2A)

Run 2026-11-28 on the development desktop. Nothing was prepared or trained. The Model 3A ontology
below is a **proposal awaiting approval** (`configs/datasets/ontology.yaml`, section `hazards_3a`, `status: proposed`).
Indian Footpath, RDD2022 and Project Sidewalk were still downloading and were not touched.

```powershell
$env:PED_ASSIST_DATA_ROOT = "<data root>"; $A = "$env:PED_ASSIST_DATA_ROOT/reports/audit_hazards"
python data/download/verify_downloads.py --hf <datasets>/ROD <datasets>/HRP4K --sha256 <datasets>/GuideCaneOD/SHA256SUMS --out results/hazards/dataset_audit_v1/download_verification.json
python data/download/verify_downloads.py --sha256 <datasets>/GuideCaneOD/meta/checksums.sha256 --root <datasets>/GuideCaneOD --out results/hazards/dataset_audit_v1/download_verification_guidecane_files.json
python data/audit/audit_datasets.py --datasets rod guidecane hrp4k --out $A
python data/audit/make_contact_sheets.py --audit-dir $A --out <data root>/reports/figures/contact_sheets_hazards --crop-datasets rod guidecane hrp4k
python models/hazards/experiments/rod_leakage.py --audit-dir $A --out results/hazards/dataset_audit_v1/leakage
python models/hazards/experiments/label_completeness.py --audit-dir $A --out results/hazards/dataset_audit_v1/label_completeness
python data/preparation/plan_hazards_3a.py --audit-dir $A --out results/hazards/dataset_audit_v1/plan_3a [--include-candidates]
```

Defaults throughout: pHash group threshold 6, seed 453. Label completeness uses COCO yolov8n
(sha256 `f59b3d83…c83b36`, `results/hazards/obstacles_pretrained_v0/weights.yaml`) on CPU, conf 0.5, 640 px.
Figures that show ROD or GuideCaneOD images are **not tracked** (ROD's 26 source licences are unknown;
GuideCaneOD images are outside its CC licence). They are in `<data root>/reports/figures/contact_sheets_hazards/`
(stratified samples, 48 crops per class, duplicate pairs) and `<data root>/reports/figures/hazards_audit/`.

## 1. Verified inventory

| Dataset | Version | Verification | Images (train / val / test) | Boxes | Classes |
|---|---|---|---|---|---|
| ROD | HF commit `103b38cc` | 48,661 / 48,661 files match the Hugging Face etag (SHA-256 or git SHA-1) | 24,326 (19,186 / 3,511 / 1,629) | 40,195 | 25 |
| GuideCaneOD | GitHub release v1.0 | 6 / 6 archives match `SHA256SUMS`; after extraction 30,479 / 30,479 shipped files match `meta/checksums.sha256` | 15,237 (10,684 / 2,259 / 2,294) | 136,723 | 17 |
| HRP4K | HF mirror commit `c3ef82f0` | 8,179 / 8,179 files match the etag; `metadata.jsonl` agrees with every YOLO file | 4,086 (2,286 / 900 / 900) | 4,748 | 1 |

All counts equal the published ones. GuideCaneOD was extracted next to its archives (archives kept; the three train
parts streamed through one `tar` as the README's concatenation, so no 4.3 GB intermediate). Its checksum list names
45 `meta/` files (`group_manifest.csv`, `split_manifest.csv`, …) that **the release does not contain**, so the
8,790 split groups cannot be checked directly. ROD's cache holds 4 stale `*.incomplete` files from rate-limited
retries; every final file verified. Disk: 766 GB free before extraction, about 6.3 GB used by it.

## 2. Integrity (`audit/issues_by_code.csv`, `audit/summary.json`)

| Check | ROD | GuideCaneOD | HRP4K |
|---|---|---|---|
| Unreadable / truncated images | 0 | 0 (9 PNGs named `.jpg`) | 0 |
| Images without label / labels without image | 0 / 0 | 0 / 0 | 0 / 0 |
| Empty label files | 99 | 150 | 1,389 (34 %: pothole-free road) |
| Invalid boxes (outside image, degenerate) | 0 | 0 | 0 |
| **Polygon lines in YOLO files** | **5,138 in 4,580 images**; 33 files mix polygons and boxes | 0 | 0 |
| Same-class duplicate boxes (IoU > 0.9) | 14 | 31 | 0 |
| Resolutions | 526 distinct, 72 % 640×640 (Roboflow resize) | 1,125 distinct, video frames 640–1920 px | 3840×2160 (1 EXIF-rotated: `valid/20103`) |
| Median box short side at 640 px | 218 px | 22 px | 6 px |

**Polygons.** Manhole (2,383 of 2,501), Guard rail (977), Building (645) and others are stored as polygons.
Ultralytics converts a file to boxes only when *every* line is a polygon, so the 33 mixed files would get wrong
boxes. The YOLO adapter now converts polygons to their enclosing box when the registry says `polygons: to_box`
(set for ROD only), and logs each one (`polygon_to_box`). With that, ROD has exactly the documented 40,195 boxes.

**Small objects.** GuideCaneOD bollards have a median short side of 8 px at 640 px input (47 % under 8 px),
poles 14 px (20 % under 8 px). At the baseline's 320 px these halve. HRP4K potholes: median 6 px at 640.

## 3. Duplicates and leakage

The audit links two images when their 64-bit pHashes differ in at most $d$ bits (Hamming distance $d \le 6$),
when their bytes are identical, or when they share a metadata hint (ROD: Roboflow source stem). A *leak group*
is a connected set of linked images; it must not span splits.

**ROD (official split leaks).** Phase 1 counted 541 cross-split source stems (3,037 images) from names alone.
Re-checked (`leakage/rod_leakage_summary.json`): 590 stems span splits, but many stems are generic (`1`, `images`)
and collide across unrelated collections. For each such group, the smallest pHash distance between members of
different splits was taken over all 8 flips / 90° rotations (Roboflow augmentations mirror and rotate):

| | groups | images |
|---|---|---|
| cross-split stem groups | 590 | 3,236 |
| pixel-confirmed ($d \le 10$; 255 of them $d = 0$) | **357** | 2,315 |
| name collisions only ($d = 18$–34; unrelated photos sit near 32) | 233 | |

The distances are bimodal (only 8 groups between 12 and 16), so the threshold choice hardly matters.
Pixel evidence also finds **707 cross-split pairs with different stems**: the same photo in two collections,
and consecutive frames of one video split across valid and test. White-background product photos give a few
false links. Combining both kinds of evidence, 817 leak groups span ROD's splits. Valid and test also contain
157 and 59 photos with several augmented copies (390 and 132 images), which weight those photos repeatedly in metrics.

**GuideCaneOD.** No pixel duplicate crosses its splits, consistent with its documented group split.
Within-split near-duplicates (adjacent video views) are common: test has 2,294 images in 1,879 leak groups.

**HRP4K and cross-dataset.** The 19 HRP4K cross-split and 3 GuideCaneOD–HRP4K links at $d = 6$ are all
**false positives** on inspection: different roads with the same layout (sky, asphalt, vanishing point).
pHash is too coarse for dash-cam road scenes. No ROD–GuideCaneOD link was found.

**Remediation (implemented in the dry run, `data/preparation/plan_hazards_3a.py`).**
1. Leak group = pixel duplicates ∪ Roboflow source stem. Over-grouping only costs training images.
2. ROD: keep the official test split; regroup train + valid by leak group (15 % val); remove every train image
   sharing a group with a test image (340 images). No augmentation of one photo can then sit in two partitions.
3. GuideCaneOD: keep the frozen official split (its README asks for it).
4. Report evaluation on all test images and on `eval_unique` (one image per leak group).
Residual risk: flipped copies under *different* stems are not detected (pHash is not flip-invariant across the
whole set), and WalkScapes was not included in this cross-dataset check.

## 4. Label completeness (`label_completeness/summary.json`)

COCO yolov8n acted as an independent annotator on 1,500 random images per dataset. A confident detection
($\text{conf} \ge 0.5$, short side $\ge 24$ px at 640) "matches" a label when IoU $\ge 0.3$, where
$\text{IoU}(A,B) = |A \cap B| / |A \cup B|$ for boxes $A$, $B$.

| | person detections unmatched | car detections unmatched | images with ≥ 1 unmatched |
|---|---|---|---|
| ROD | 103 / 370 (28 %) | 97 / 297 (33 %) | 144 / 1,500 |
| GuideCaneOD | 87 / 801 (11 %) | 91 / 854 (11 %) | 177 / 1,500 |

Spot checks of the 48 most confident unmatched detections show about 45 / 48 genuine missing labels in ROD
(people and cars in images from other collections; other cones next to a labelled cone). In GuideCaneOD most are
also genuine (often riders), but labelled riders do get their own `person` box (42 of 709), so this is ordinary
label noise, not a convention. Conclusions: **GuideCaneOD is near-exhaustive** (absence ≈ background for its
classes); **ROD labels only each source collection's classes** (`present_only`): absence of a class in a ROD image
is unknown, never background. Class-definition conflicts seen: GuideCaneOD `bike_moto` includes cargo tricycles
(COCO calls them trucks); ROD has some buses boxed as `Car`.

## 5. Class compatibility and proposed Model 3A ontology

Images / boxes are over all splits (`class_distribution.csv`). Relevance = directly relevant to a pedestrian's path.
Evidence: crop sheets `crops_<dataset>_<class>.jpg`.

| Unified class | GuideCaneOD class (images / boxes) | ROD class (images / boxes) | Relevant | Definition conflict | Missing-label risk |
|---|---|---|---|---|---|
| person | person (6,489 / 20,978) | Person (2,812 / 8,962) | yes | none | ROD 28 % unlabelled |
| two_wheeler | bike_moto (3,330 / 8,184) | Bike (436 / 467) + Motorcycle (689 / 1,007) | yes | ROD `Bike` mixes bicycles and motorbikes, so no finer split is possible | ROD partial |
| vehicle | vehicle (7,596 / 22,987) | Car (3,303 / 5,578) + Truck (708 / 823) + Bus (656 / 1,214) | yes | GuideCaneOD has one vehicle class | ROD 33 % unlabelled |
| dog | dog (775 / 1,010) | Dog (691 / 728) | yes | none | low |
| pole | pole (7,707 / 21,265) | Electrical Pole (582 / 618) | yes | ROD: utility / lamp poles only; GuideCaneOD: all poles | ROD sign poles unlabelled |
| bollard | short_post (1,329 / 5,727) | none | yes | a few sign stands / U-rails inside | unknown in ROD |
| cone_barrel | roadblock (2,442 / 8,614) | Traffic Cone (721 / 941) + Teraffic Barrel (365 / 576) | yes | GuideCaneOD includes flexible delineator posts (bollard-like) | ROD labels one cone of several |
| barrier | barrier (1,724 / 4,153) | **not merged**: Guard rail (1,242 / 1,585) | yes | ROD = highway crash barriers seen from a car, plus mislabelled lane paint | unknown in ROD |
| stairs | stairs (704 / 801) | Stairs (1,132 / 1,687) | yes (drop-offs) | box granularity: whole flight vs a band of steps; ROD mostly indoor | low |
| trash_bin | trash_bin (2,247 / 2,836) | Dustbin (1,093 / 1,549) | yes | ROD mostly indoor wastebaskets from product listings: ablate | low |
| fire_hydrant | hydrant (1,274 / 1,351) | Fire hydrant (255 / 255) | yes | none | low |
| tree | tree (5,329 / 14,269) | Tree (1,414 / 2,075) | low (trunks only) | ROD whole-tree landscape photos | low |
| *candidates* | none | Bench 700/774, Chair 1,515/2,344, Plant Pot 474/631, Electrical Box 432/513, Bicycle Rack 177/244 | yes | ROD-only stock photos; no pedestrian-view test data | unknown in GuideCaneOD |
| *not 3A* | blind_road, crosswalk, red_light, green_light, sign | Manhole, Building, Road, Pedestrian crosswalk, Traffic sign, Guard rail | | surfaces / Models 1–2 / flush manhole covers | |

Not covered by any source: curbs, raised edges, holes in the sidewalk, fallen objects (e.g. the fallen sign in
Phase 1), construction pits. Absence of these detections is never evidence of a clear path.

## 6. Recommended initial training set (dry run, `plan_3a/`)

12 classes above, no candidates. Sizes after leakage removal:

| | train | val | test (`eval_unique`) |
|---|---|---|---|
| GuideCaneOD | 10,684 (305 negatives) | 2,259 | 2,294 (1,879) |
| ROD | 10,930 | 1,929 | 812 (791) |
| total | **21,614** | **4,188** | **3,106** |

10,315 ROD images contain only non-target classes and are left out (under `present_only` they supervise nothing).
Train boxes: GuideCaneOD 77,147, ROD 20,686. Imbalance (train boxes): vehicle 22,209, person 21,485, pole 15,402 …
dog 1,305, fire_hydrant 1,145, a ratio of 19.4. Bollard and barrier come only from GuideCaneOD.
With the 5 candidates (`plan_3a_candidates/`): 24,051 / 4,618 / 3,339 images, ratio 135 (bicycle_rack 164 boxes).

Recommended order and parameters:
1. **Stage 1, GuideCaneOD only** (clean, exhaustive labels; no custom code): yolov8n from COCO weights,
   `imgsz=640` (bollards and poles are under 8 px at 320), `epochs=100`, `patience=20`, `batch=32`, SGD `lr0=0.01`,
   default mosaic with `close_mosaic=10`, `fliplr=0.5`, no vertical flip, `seed=453`, `deterministic=True`.
   Select on GuideCaneOD val only; test once.
2. **Stage 2, + ROD with loss masking**: per image, classes that are not `exhaustive` for the source and not present
   in the image get no classification loss. This needs a small custom Ultralytics loss (as `annotated_classes_by_source`
   does for Model 2, but per image). Without it, ROD would teach that unlabelled people and cars are background.
3. Evaluate on GuideCaneOD test (headline, pedestrian view), ROD test `eval_unique` (secondary, web imagery),
   and compare person / vehicle AP with the frozen COCO yolov8n on GuideCaneOD test to check that fine-tuning does
   not degrade them. Then measure latency at 416–640 px on the target device.

## 7. Licensing

| Dataset | Labels | Images | Consequence |
|---|---|---|---|
| ROD | MIT (release) | 26 Roboflow collections keep their own, unlisted licences; many are watermarked stock photos | do not publish ROD images or figures until the sources are checked (paper arXiv 2611.00681) |
| GuideCaneOD | CC BY-NC 4.0 | not covered: WOTR (MIT), VIDVIP (redistributed with author permission) | non-commercial; no redistribution of images; trained model non-commercial |
| HRP4K | CC BY 4.0 | CC BY 4.0 | attribute: Chen, Tu, Zhao, Ye, Scientific Data 13, 961 (2026) |

## 8. Open items

- Approve or change the ontology (§5) and the stage-1 / stage-2 plan (§6), including the 5 candidate classes and the ROD `Dustbin` ablation.
- Stage 2 needs per-image class-loss masking in the trainer (shared decision if it lands in shared code).
- ROD per-source licences; GuideCaneOD group manifest missing from the release (ask the authors, or rely on the pixel check above).
- Remaining downloads (Indian Footpath, RDD2022, Project Sidewalk) must finish and verify before they are audited.
- Note for Model 2: ROD `Electrical Pole` crops include pedestrian pushbuttons; GuideCaneOD has 3,525 red / green light boxes.
