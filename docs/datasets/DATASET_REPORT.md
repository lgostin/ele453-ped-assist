# ELE 453/653 Final Project — Dataset Audit & Preparation Report (Models 1 & 2)

*Generated 2026-11-28. Phase 1–3 complete; **no model training has been started.** Handoff for architectural review.*

> **Location note (added 2026-11-28 during the repository refactor).** This report was
> written in the separate `IMGVID_Final` workspace and is preserved here unchanged except
> for paths. The code now lives in this repository and the data stay outside it:
>
> | In this report | Now |
> |---|---|
> | `scripts/imgvid/`, `scripts/*.py` | `data/adapters/`, `data/audit/`, `data/preparation/` |
> | `configs/datasets.yaml`, `configs/ontology.yaml` | `configs/datasets/sources.yaml`, `configs/datasets/ontology.yaml` |
> | `datasets/`, `prepared/`, `reports/audit/`, `reports/figures/` | under the data root `$PED_ASSIST_DATA_ROOT` |
> | `figures/*.png` | `docs/datasets/figures/` (tracked copies) |
> | `figures/contact_sheets/`, `figures/prepared/` | `<data root>/reports/figures/...` (not tracked; ~3.5 MB of JPGs) |
>
> Small summaries (`summary.json`, leakage tables, `stats.json`, `verify_prepared.json`) are
> tracked in `data/manifests/`. "Model 1" and "Model 2" here match ARCHITECTURE.md
> (crossing context; signals and infrastructure).

**Evidence tags used throughout**

- **[V] Verified**: measured programmatically over the full dataset, or confirmed on contact or crop sheets.
- **[A] Assumption**: inferred and not proven. It needs a re-check before you rely on it.
- **[R] Recommendation**: a proposal for the architecture review to accept or reject.

All numbers come from `reports/audit/*.csv|json`, `prepared/*/stats.json` and `reports/verify_prepared.json`. Re-running `data/audit/audit_datasets.py` regenerates them (see the [appendix](#appendix-a--reproducing-everything)).

> **Safety note.** `ped_go` means a pedestrian signal *displays* a go indication. It is never evidence that crossing is safe: turning vehicles, red-light runners, signal faults and blocked crossings all remain. No label, mapping or metric in this report should be read otherwise.

---

## 1. Executive summary

**Integrity [V]**

- I fully decoded all 15,521 photographs and 4,803 masks across six usable datasets.
- I found:
  - zero corrupt or unreadable images;
  - zero missing or orphaned label files;
  - zero mask/image size mismatches;
  - zero EXIF-rotated images.
- There is one tiny box (Roboflow) and one PTL endpoint anomaly that is already documented upstream.
- File-level integrity is therefore good. The problems are **semantic**: what the labels mean and what is missing, plus **leakage**.

**The biggest finding is leakage in the official splits [V]**

Near-duplicates and burst shots cross the official train/eval boundaries:

| Official eval split | Images linked to a train image |
|---|---|
| Roboflow test | **63%** (73/122 by pixel evidence alone) |
| CeyMo valid | 97% (the redistributor's random frame-level split) |
| CeyMo test | 38% (same drives as train) |
| PTL test | 31% |
| WalkScapes | under 1%: clean |

Published numbers on the PTL or Roboflow official test sets would be optimistic. I preserved the official test sets and removed the leaking images from the training side. I also flagged a **clean-eval subset** for each official eval split.

**Model 2 (signals) data are thin, inconsistent, and partially annotated [V]**

- **TLoNY is the only source with vehicle signals and US-style pedestrian signals.** It has 151 images, only 49 white-walking-figure boxes, 15 yellow boxes, and a median box size of **6 px at a 640 px input**.
- **The Roboflow export merges at least three incompatible labelling schemes:**
  - housing boxes with no state;
  - lit-lamp boxes;
  - a train-only sub-collection of augmented copies (1,222 images) with displaced boxes, which I quarantined. This is despite the export claiming no augmentation.
- **Countdown displays and vehicle signals appear unlabelled in Roboflow images.** No source labels `ped_countdown` boxes.
- **PTL is image-level only.** I generated no boxes from it.

**Model 1 (crossing context) has adequate positives but narrow negatives [V]**

- Crosswalk *positives* are plentiful: PTL 4.4k, FPV 3.3k, WalkScapes 581, CeyMo 652.
- Pedestrian-view *negatives* come from one source only: WalkScapes, about 910 images from Poland. CeyMo adds vehicle-view negatives.
- An image-level classifier trained on this mix risks learning *which dataset an image came from* rather than *whether there is a crosswalk*.

**Prepared data, all verified end-to-end with zero errors [V]**

- **Model 2, `prepared/traffic_signals/yolo_v1`:** an 8-class YOLO set.
  - 980 train / 150 val / 119 test images; 2,847 boxes.
  - Plus a PTL image-level manifest.
- **Model 1, `prepared/crossing_context`:**
  - a presence manifest (1/0/unknown) over 11.5k images;
  - a binary segmentation set (WalkScapes + FPV);
  - a crosswalk detection set;
  - a PTL centerline manifest.
- Images are NTFS hard links, so they use no extra disk space. Originals are untouched.

**Recommendations [R]**

- **Model 1:** run a cheap image classifier (MobileNetV3-Small class) against a low-resolution segmentation baseline that yields presence plus direction from one output. Detection is the weakest fit for crosswalks.
- **Model 2:** a small detector at high input resolution or on tiles, probably followed by a crop-level state classifier. Training must mask the loss for classes a source does not annotate.
- **The most valuable next data actions:**
  - human box annotation of signals in PTL;
  - a small US/Syracuse pedestrian-view capture;
  - approval to download the Ampel-Pilot images.

---

## 2. Dataset inventory and statistics

![inventory](figures/inventory_splits.png)

| Dataset | Task type | Photos (annotated) | Official splits | Resolution | Annotation format | Licence (as documented) |
|---|---|---|---|---|---|---|
| **CeyMo** (HF redistribution) | Object detection (road markings) | 2,887 | 1,784 / 315 / 788 (train/valid/test) | 1920×1080 (all) | YOLO txt + COCO-style `metadata.jsonl` (consistent, [V]) | MIT |
| **FPVCrosswalk2025** | Semantic segmentation (binary crosswalk) | 3,300 + 150 unlabelled "seed" images | none | 640×360 (all) | Grayscale **JPEG** masks (0/255 plus compression noise) | **Undocumented**: no README/LICENSE in the local copy |
| **PTL Crossing Check** | Image classification + coordinate regression | 5,059 | 3,456 / 864 / 739 (original LytNet split) | 876×657 (all) | `metadata.csv`: 5 signal classes, zebra-midline endpoints (in 4032×3024 coordinates), `blocked` flag | MIT (ImVisible) |
| **TLoNY** | Object detection (vehicle + pedestrian signals) | 151 | 128 / 23 via `train.txt`/`val.txt` (all images in `images/train/`) | 99 distinct sizes, mostly 4000–6000 px wide | YOLO txt | MIT; images from Unsplash |
| **Roboflow ped-light v1** | Object detection (pedestrian signals) | 2,471 files, **1,190 unique source stems** (824 / 246 / 120) | 2,095 / 254 / 122 | 512×512 (stretch-resized) | YOLO txt | CC BY 4.0 (many images carry stock watermarks, see §5) |
| **WalkScapes** | Semantic segmentation (14 classes + void) | 1,503 | 1,057 / 224 / 222 | 15 sizes, 864×1920 to 3213×5712; JPEG 1,031 / PNG 472 | 8-bit index PNG masks (0–13, 255 = void) | **CC BY-NC 4.0 + Terms of Use** |
| *Ampel-Pilot* | *Detection (excluded)* | *0 photos present* | — | — | SQL dump: 3,696 image rows, 4,311 object rows (Red/Green) | MIT |

**Photo counts [V]**

- Counts exclude masks and documentation images: WalkScapes `docs_img/`, the CeyMo banner, and the Ampel previews.
- Every dataset decoded fully, including the 472 WalkScapes PNGs.
- Aspect ratios: CeyMo and FPV 16:9; PTL 4:3; Roboflow 1:1 (stretched, so the native aspect is lost); WalkScapes portrait (median 0.56); TLoNY mixed (0.56–2.33).

**Lighting proxy [V]**

Lighting is measured as mean luma (figure below).

- CeyMo has the most dark images: 362, all night drives.
- FPV has explicit weather and night folder tags.
- PTL and WalkScapes are almost entirely daytime.
- Night pedestrian-view data are scarce.

![lighting](figures/lighting_bins.png)

**Ampel-Pilot is excluded [V]**

- Only the repository is present: the SQL dump, YOLOv2-tiny weights, and 5 preview JPEGs.
- The photos (about 3.7 GB, 4 parts) were not downloaded, because downloads need approval.

---

## 3. Class distributions

![classes](figures/class_distributions.png)

**TLoNY [V]**

| Class | Boxes |
|---|---|
| unknown | 414 |
| red | 271 |
| pedunknown | 191 |
| green | 175 |
| pedred | 162 |
| pedgreen | 49 |
| yellow | 16 |
| redyellow | 1 |

- 8.5 boxes per image on average, up to 50.

**Roboflow [V]**

| Class | Boxes |
|---|---|
| green_pedestrian_light | 1,282 |
| green | 769 |
| pedestrian Traffic Light | 761 |
| go | 511 |
| not-go | 286 |
| red | 176 |
| red_pedestrian_light | 12 |
| signal-light | 2 |

- Classes `green_pedestrian_light`, `red_pedestrian_light` and `signal-light` occur **only in train**. That alone shows the splits mix different sub-collections.

**PTL [V]**

| Class | Images |
|---|---|
| red | 1,477 |
| green | 1,303 |
| countdown_green | 963 |
| countdown_blank | 904 |
| none | 412 |

- 1,078 images are marked `blocked`.
- Photographer prefixes: john 1,862, sam 1,638, heon 1,087, unprefixed 472.

**CeyMo [V]**

- `pedestrian_crossing` has 839 boxes (18% of all boxes). The dominant classes are `straight_arrow` (1,440) and `diamond` (1,047).

**WalkScapes [V]**

- Zebra appears in 581 of 1,503 images (at least 0.05% of the image area) and covers 7.2% of all pixels.
- Sidewalk covers 35% of pixels.
- `animal` (16 images) and `water` (5 images) are negligible.

**FPV [V]**

- Every mask is non-empty. The foreground fraction runs from 3.6% to 72.4%, with a median of 31.6%.

**Imbalance that matters downstream [V]**

- Vehicle yellow has 15 usable boxes; red+yellow has 1.
- US white walking figures have 49 boxes; US hands have 158.
- `ped_countdown` has 0 boxes.
- Crosswalk *negatives* from a pedestrian viewpoint: about 910, all WalkScapes.

---

## 4. Annotation compatibility

The datasets are **not** interchangeable. Each is used only through a mapping that respects its annotation type.

| Source | What a label *is* | Box granularity | Exhaustive for its classes? | Usable for |
|---|---|---|---|---|
| TLoNY | box + state | whole signal head (housing) [V] | appears dense; `unknown`/`pedunknown` cover side/back views [V] | M2 detection, all 7 non-countdown classes |
| Roboflow | box + state, or housing with no state | **mixed**: lamp-only, whole head, and nested housing+lamp pairs with the same class [V] | **no**: vehicle signals and countdown displays visible but unlabelled [V] | M2 detection, pedestrian classes only, with loss masking |
| PTL | one image-level signal class + one zebra midline | none | n/a | M2 image-level benchmark; M1 presence (positives only) and centerline regression |
| CeyMo | road-marking boxes | very wide boxes on perspective-flattened crossings | [A] assumed exhaustive for its 11 classes | M1 crosswalk detection or presence (vehicle viewpoint) |
| WalkScapes | dense per-pixel class | n/a | yes (dense; 3.2% void) | M1 segmentation, presence 1/0, derived boxes |
| FPV | binary mask of **the approached crosswalk only** [V] | trapezoid polygons | **no**: other visible crosswalks stay background (at least 2 of 16 sampled images) [V] | M1 segmentation of the target crossing; presence positives |

**Key incompatibilities**

1. **Detection vs classification vs segmentation.** PTL signal labels are image-level, so **no boxes were made from them**. Segmentation masks can produce crosswalk boxes deterministically (connected components). I implemented that for Model 1 and labelled it "derived".
2. **Granularity.** TLoNY boxes are signal heads; Roboflow boxes are mostly lit lamps; 32% of included Roboflow images (348/1,099) contain a same-class nested pair.
   - Which granularity to adopt is a design decision.
   - `prepare_traffic_signals.py --nested-policy {keep,outer,inner}` implements all three; the default `keep` leaves the source labels as they are.
3. **Signal style.** International red/green figures and US orange-hand/white-figure signals are preserved as a per-box `style` attribute: `intl_figure`, `us_hand_figure`, or `mixed_unknown`.
   - Roboflow's generic `green`/`red` classes mix both styles, plus "WALK" text and at least one bicycle signal, so their style is `mixed_unknown`.
4. **Partial annotation.** Each prepared detection image records `annotated_classes`:
   - TLoNY: all classes except countdown;
   - Roboflow: `ped_go` and `ped_stop` only.
   - A missing box for a non-annotated class means *unknown*, not background.

---

## 5. Data-quality issues

### 5.1 Automated checks over every file [V]

| Check | Result |
|---|---|
| Unreadable or corrupt images (full decode) | 0 / 15,521 |
| Masks unreadable, wrong size, or invalid values | 0 / 4,803. WalkScapes values ⊆ {0..13, 255}; FPV masks are binary after thresholding at 128, with 0 ambiguous pixels |
| Missing / orphan labels or masks | 0 |
| Invalid boxes (degenerate, centre outside, malformed lines, bad class IDs) | 0 |
| Tiny boxes (< 2 px at native resolution) | 1 (Roboflow `go`, 1.5×2.5 px) |
| Boxes exceeding the frame | 0 beyond rounding; export clips to [0, 1] |
| Same-class duplicate boxes (IoU > 0.9) | 0 |
| CeyMo YOLO txt vs `metadata.jsonl` | consistent for all 2,887 images |
| PTL metadata | all 5,059 rows match a file. `signal_id` ↔ `signal` consistent; recomputed `heading_deg` matches; 1 image (`sam_IMG_1004`) has the near endpoint above the far one, matching the README's "5058 of 5059" |
| EXIF orientation ≠ 1 | 0, so the annotation frame is unambiguous |

### 5.2 Duplicates and leakage [V]

**Method**

Groups are built by union-find over three kinds of evidence:

1. byte-identical files (SHA-256);
2. 64-bit pHash on the EXIF-oriented grayscale image, Hamming distance ≤ 6. pHash resizes to 32×32, so it is invariant to Roboflow's stretch-resize;
3. **sequence adjacency**: frame numbers within 2 *and* pHash ≤ 16, plus metadata groups (FPV video id, CeyMo clip number such as `940`/`940e`, Roboflow source stem).

**Choosing the thresholds**

- I inspected sample pairs at every distance (`contact_sheets/pairs_dist*.jpg`, `pairs_sequence_*.jpg`).
- At distance ≤ 6, every sampled pair was a true duplicate or burst shot.
- At distance 10, many pairs were unrelated scenes with a similar layout, and every cross-dataset candidate at 8–10 was a false match.
- Adjacent PTL frames show a clear excess at distance 8–16 compared with unrelated pairs (which sit near 32); the sampled sequence pairs at 12–16 were the same drive or scene seconds apart.
- The one cross-dataset group at d=6 (FPV synthetic vs PTL) is a **false positive** I inspected visually. It is harmless because grouping only ever removes training data.

**Totals:** 3,003 pixel-duplicate pairs at d ≤ 6 (11 byte-identical), 1,609 cross-split sequence links, and 1,683 pairs at d 8–10 recorded for inspection but not grouped.

![leakage](figures/official_split_leakage.png)

| Official eval split | Linked to train (all evidence) | Pixel evidence only | Clean subset kept |
|---|---|---|---|
| CeyMo valid | 306 / 315 | 147 | (regenerated, see §8) |
| CeyMo test | 302 / 788 | 32 | 486 |
| PTL validation | 265 / 864 | 142 | 599 |
| PTL test | 228 / 739 | 117 | 511 |
| Roboflow valid | 170 / 254 | 165 | (regenerated) |
| Roboflow test | 77 / 122 | 73 | 45 |
| WalkScapes val / test | 1 / 224, 2 / 222 | 0 | 223 / 220 |
| TLoNY val | 0 / 23 | 0 | 23 |

- **The PTL official split is image-level random.** Consecutive shots of the same crossing straddle train and test, e.g. `john_IMG_0937` (test) and `john_IMG_0938` (train) are pixel-identical.
- **The CeyMo test set shares drives with train.** `940.jpg` (test) and `940e.jpg` (train) are frames from the same clip.
- **Roboflow reuses the same photo under different source names** (e.g. `24_jpeg` and `49719094-_jpg`). Source-stem grouping alone would miss those.
- **Cross-dataset:** no true duplicates found between datasets.

### 5.3 Semantic and label-quality issues (verified on crop sheets)

- **Roboflow, augmented sub-collection quarantined.**
  - `green_pedestrian_light` and `red_pedestrian_light` are train-only.
  - They are rotated, sheared, noisy and blurred copies, despite the export README saying "no augmentation".
  - About 11 of 48 sampled boxes miss the signal, and most of the 12 `red_pedestrian_light` boxes cover nothing. All 1,222 images were excluded.
- **Roboflow `pedestrian Traffic Light`** is a stateless housing box.
  - It is dropped, and its state comes from the nested lamp box.
  - 39 images where the housing contains no state box were excluded, so the signal would not become an unlabelled positive.
- **Roboflow `go`/`not-go`** (Korean sub-collection): one `not-go` box on a green figure was observed, and housing+lamp double boxes are common.
- **Roboflow upstream provenance:** the images are mostly close-up web and stock photos (iStock, 123RF, dreamstime, GoGraph watermarks), not pedestrian-viewpoint captures.
- **TLoNY `pedred`:** a few boxes enclose orange countdown digits. `pedgreen` has a few unlit or ambiguous boxes. `unknown` and `pedunknown` are mostly heads seen from the side or back.
- **TLoNY imagery** is artistic Unsplash photography and not all of it is clearly NYC (e.g. one palm-tree street). The `us_hand_figure` style is **[V] on crops** and **[A] per image**.
- **FPV:** only the approached crosswalk is masked, and masks are coarse trapezoids. The 150 "Fine-tuning seed images" have no annotations and were excluded.
- **WalkScapes:** small, distant crosswalks are labelled. 10 images have zebra below the presence threshold and are marked `unknown`.

---

## 6. Proposed dataset assignments per model

| Dataset | Model 1 — crossing context | Model 2 — traffic signals |
|---|---|---|
| **WalkScapes** | **Primary**: segmentation (zebra → 1, void → ignore), presence 1/0, derived boxes. Licence: non-commercial only | Not used (signals are merged into the "obstacle" class) |
| **FPV** | Segmentation of the target crosswalk; presence positives. Background **not** a reliable negative; real-world frames used for evaluation | Not used |
| **PTL** | Presence positives; **centerline/direction regression** (only source) | **Image-level benchmark only** (go/stop). No boxes may be derived |
| **CeyMo** | Crosswalk boxes and presence 1/0 from a **vehicle** viewpoint (auxiliary or pretraining) | Not used |
| **TLoNY** | Not used (crosswalks unlabelled → unknown) | **Primary for vehicle and US-style pedestrian classes**; very small objects |
| **Roboflow** | Not used (crosswalks unlabelled → unknown) | Pedestrian go/stop (international, mixed); pedestrian classes only |
| Ampel-Pilot | — | Candidate (German pedestrian signals, red/green) once photos are downloaded with approval |

---

## 7. Unified class mappings

The authoritative file is `configs/datasets/ontology.yaml`. A unit test fails if any source class lacks a mapping.

### 7.1 Model 2 detection ontology (v1)

| ID | Target | Meaning |
|---|---|---|
| 0 | `ped_go` | lit go indication: green walking figure (international) **or** white walking figure (US) |
| 1 | `ped_stop` | lit stop indication: red standing figure **or** orange hand, steady or flashing |
| 2 | `ped_countdown` | numeric countdown display. **Reserved; no source boxes** |
| 3 | `ped_unknown` | pedestrian head visible, state not determinable |
| 4 | `veh_red` | vehicle signal, red |
| 5 | `veh_yellow` | vehicle signal, yellow |
| 6 | `veh_green` | vehicle signal, green |
| 7 | `veh_unknown` | vehicle head visible, state not determinable |

Per-box attribute `style` ∈ {`intl_figure`, `us_hand_figure`, `mixed_unknown`} keeps the international/US distinction. A finer export (for example `ped_go_us` vs `ped_go_intl`) is possible for TLoNY and Roboflow `go`/`not-go`, but not for Roboflow `green`/`red`.

| Source → class | Target | Action | Basis |
|---|---|---|---|
| TLoNY `red` / `green` / `yellow` | `veh_red` / `veh_green` / `veh_yellow` | keep | V |
| TLoNY `unknown` | `veh_unknown` | keep | V |
| TLoNY `redyellow` | — | **exclude image** (1). There is no unified class, and inventing one would be fabrication | documented |
| TLoNY `pedred` / `pedgreen` / `pedunknown` | `ped_stop` / `ped_go` / `ped_unknown`, style `us_hand_figure` | keep | V (crops) |
| Roboflow `go` / `not-go` | `ped_go` / `ped_stop`, style `intl_figure` | keep | V |
| Roboflow `green` / `red` | `ped_go` / `ped_stop`, style `mixed_unknown` | keep | V |
| Roboflow `pedestrian Traffic Light` | — | **drop box**; exclude the image if it has no contained state box | V |
| Roboflow `green_pedestrian_light`, `red_pedestrian_light` | — | **exclude image** (quarantined augmented subset) | V |
| Roboflow `signal-light` | — | **exclude image** (2; undefined semantics) | V |
| PTL `red` / `green` / `countdown_green` (image-level) | `ped_stop` / `ped_go` / `ped_go` + countdown flag | image-level only | documented |
| PTL `countdown_blank`, `none` | **UNMAPPED** | not used as negatives | **ambiguous**: phase of a blank countdown, and absent vs unreadable, are undefined locally |

### 7.2 Model 1 ontology

**Presence (1 / 0 / unknown)**

| Source | Rule |
|---|---|
| FPV | 1 |
| WalkScapes | 1 if zebra ≥ 0.05% of the image; 0 if zebra = 0 px *and* void < 10%; otherwise unknown |
| PTL | 1 |
| CeyMo | 1 if it has a `pedestrian_crossing` box, else 0 **[A: exhaustive CeyMo labels]** |
| TLoNY, Roboflow | unknown (not used) |

**Other targets**

- **Segmentation:** 0 background, 1 crosswalk, 255 ignore (WalkScapes void).
- **Centerline:** PTL `x1n, y1n, x2n, y2n, heading_deg`, where `(x2, y2)` is the near end.
- **Detection:** class `crosswalk`.
  - CeyMo `pedestrian_crossing` boxes as-is.
  - WalkScapes and FPV: boxes derived from mask connected components (closing ≈ 1% of the short side, minimum area 0.05%).

---

## 8. Dataset preparation status

All outputs were checked by `data/audit/verify_prepared.py`, which re-reads only the exported files:

- every label parses;
- class IDs are in range;
- mask values are ⊆ {0, 1, 255} and sizes match the images;
- all 13,201 prepared images (1,249 signal, 7,154 crosswalk-detection, 4,798 segmentation) are the original files, verified with `samefile`;
- **zero leak groups span splits**;
- 0 errors in total.

There are 19 unit tests, all passing.

### 8.1 Split policy (both models) [V]

| Dataset | Policy |
|---|---|
| WalkScapes, PTL, TLoNY | official splits kept |
| CeyMo, Roboflow | **official test kept**; train+valid regrouped by leak group (seeded, 15% val) |
| FPV | no official split. Real-world frames are split **by video** 40/30/30, stratified by weather (62/51/50 videos); synthetic → train only |

Any image sharing a leak group with a higher-priority split (test > val > train) is excluded (`excluded_leak`). The evaluation image is never moved. `clean_eval` marks official eval images with no train-side relatives.

### 8.2 Model 2 — `prepared/traffic_signals/`

![prepared signals](figures/prepared_traffic_signals.png)

| | Train | Val | Test |
|---|---|---|---|
| Images (Roboflow / TLoNY) | 853 / 127 | 127 / 23 | 119 / 0 |
| `ped_go` / `ped_stop` / `ped_unknown` | 923 / 471 / 154 | 154 / 71 / 36 | 124 / 55 / 0 |
| `veh_red` / `veh_yellow` / `veh_green` / `veh_unknown` | 235 / 15 / 144 / 329 | 33 / 0 / 23 / 80 | 0 |

**Exclusions**

| Source | Excluded | Reason |
|---|---|---|
| Roboflow | 1,222 | quarantined augmented subset |
| Roboflow | 39 | housing box with no state box |
| Roboflow | 2 | `signal-light` |
| Roboflow | 109 | leak with official test |
| TLoNY | 1 | `redyellow` |

**Files**

- `yolo_v1/data.yaml`: absolute forward-slash paths, so it works on Windows. It also records `annotated_classes_by_source`.
- `yolo_v1/lists/{split}_{source}.txt`: per-source evaluation lists.
- Manifests:
  - `manifest_detection.csv`: one row per source image, including excluded ones and the reason;
  - `manifest_boxes.csv`: every prepared box with its source class and line number;
  - `manifest_ptl_image_level.csv`.

**Not done (ambiguous, documented):**

- adopting one box granularity (option available);
- generating countdown labels;
- a test split for TLoNY (only 23 val images exist).

### 8.3 Model 1 — `prepared/crossing_context/`

![prepared presence](figures/prepared_crossing_presence.png)

**Presence labels (included images)**

| Split | 1 | 0 | Unknown |
|---|---|---|---|
| Train | 6,782 | 1,577 | 5 |
| Val | 1,015 | 316 | 2 |
| Test | 1,118 | 719 | 3 |

Excluded for leakage: PTL 676, CeyMo 531, WalkScapes 5.

**Segmentation, `seg_v1`**

| Split | Strict (WalkScapes) | Partial (FPV) |
|---|---|---|
| Train | 1,054 | 3,118 |
| Val | 222 | 91 |
| Test | 222 | 91 |

- **strict** lists contain only sources whose background is exhaustively labelled.
- **all** lists add FPV, whose background may contain unlabelled crosswalks.
- Masks are binary PNGs (51 MB total).

**Detection, `det_v1`:** train 2,385 strict + 3,118 partial; val 459 + 91; test 1,010 + 91. `data_strict.yaml` and `data_all.yaml` are provided.

**Centerline:** `manifest_centerline.csv`, PTL 2,861 / 783 / 739.

Every manifest records:

- original image and annotation;
- official vs assigned split, with the reason;
- status;
- leak group;
- evidence for the transformed label.

**Visual check of the prepared outputs:** `figures/prepared/*.jpg`.

---

## 9. Remaining training-data gaps

1. **`ped_countdown`: zero boxes**, although countdowns are visible and unlabelled in Roboflow (Korean) and TLoNY (US) images. Do not train class 2 until annotated, or drop it from the v1 head.
2. **US-style pedestrian signals:** 49 white-figure and 158 hand boxes, all from 151 artistic NYC photos. If the system will be used in the US (e.g. Syracuse), this is the critical gap.
3. **Vehicle signals:** TLoNY only. 15 yellow boxes; no test split; no international vehicle signals.
4. **Pedestrian-viewpoint signal boxes:** Roboflow images are close-ups (median box short side 162 px at 640), and TLoNY objects are tiny. **PTL's 5,059 pedestrian-view photos contain signals but no boxes.** Human box annotation of PTL signals is the highest-value annotation job.
5. **Crosswalk negatives from a pedestrian viewpoint:** about 910 images, one country (Poland). There are none from the US.
6. **Crossing direction:** PTL only (Shanghai, positives only). FPV masks could yield an axis, but that would be a derived label and was not produced.
7. **Night, rain and glare** pedestrian-view data are limited outside FPV (synthetic-heavy) and CeyMo (vehicle view).
8. **Unknown/inactive pedestrian signals** come only from TLoNY (190 boxes, all US).
9. **Licensing:**
   - WalkScapes is non-commercial; its Terms of Use classify commercial *model training* as commercial use.
   - The FPV licence is undocumented. Resolve it before any redistribution or publication.
   - Roboflow's upstream stock imagery has unclear rights.

**Candidates — none downloaded; each needs approval**

- **Ampel-Pilot** photos: 3.7 GB, German pedestrian signals, smartphone viewpoint.
- **Mapillary Vistas**: includes pedestrian traffic-light and crosswalk classes; non-commercial licence.
- **DriveU DTLD / Bosch / LISA**: vehicle signals, vehicle viewpoint.
- **A small own capture at local intersections**: recommended for US-style signals, negatives, and a truly independent test set.

---

## 10. Recommended baseline architectures [R]

These are proposals for review. No architecture is committed.

### Model 1 — crossing context (high recall, very low cost)

| Option | Data it can use now | Pros | Cons |
|---|---|---|---|
| **Image classifier** (MobileNetV3-Small / EfficientNet-Lite0, 224–256 px) | Presence manifest: all 4 sources | Cheapest (~0.06–0.4 GFLOPs); trivially Edge TPU-compatible (int8, supported ops); threshold tunable for recall | **Dataset-identity confound**: negatives come only from WalkScapes and CeyMo, positives mostly from PTL and FPV. No location or direction |
| **Low-res segmentation** (LR-ASPP-MobileNetV3 or tiny U-Net, ~256×448) | WalkScapes (strict) ± FPV | Pixel supervision is less confounded. **Presence (mask area) and direction (mask principal axis) from one output.** WalkScapes has both classes in one domain | 2–5× classifier cost; fewer images (1.5k strict); some decoder ops need Edge TPU-friendly variants |
| Crosswalk detection | CeyMo + derived boxes | Localization | Crosswalk boxes are ill-posed (very wide perspective trapezoids); CeyMo is vehicle-view; derived boxes. **Weakest fit** |

**Recommendation:** train both

- A: a classifier with source-balanced sampling and a PTL centerline auxiliary head;
- B: low-res segmentation;

then compare **presence recall at equal latency** on per-source *clean* test sets (WalkScapes test, FPV real test by video, PTL clean test, CeyMo clean test). Report each source separately, since pooled metrics hide the domain confound.

### Model 2 — traffic signal detection

- **Baseline:** a small single-stage detector (YOLO-n class, SSD-MobileNetV2 or EfficientDet-Lite0/1) on the 8-class `yolo_v1` set.
  - **Per-source loss masking** is required, so unannotated classes count as *ignore*. Ultralytics does not do this out of the box; it needs a custom loss or a two-source schedule.
  - Drop `ped_countdown` from the head until it has labels.
- **Resolution:** at a 640 px letterbox, 60% of TLoNY boxes are under 8 px.
  - Evaluate 1280 px, or **tiling / crops** of the 24 MP originals.
  - Edge TPU inputs are typically ≤ 512 px, so a **two-stage design** (signal-head detector at moderate resolution, then a tiny state classifier on high-resolution crops) is the most promising route.
  - It also absorbs the head-vs-lamp granularity mismatch and the style differences.
- **Evaluation:** per source (`lists/val_tlony.txt`, `val_roboflow_pedlight.txt`, `test_roboflow_pedlight.txt`). Also measure image-level go/stop accuracy on the **PTL clean test** (511 images), where a detector's highest-confidence pedestrian box is reduced to an image label. Report unsafe-GO rate (GO predicted on red or none) as a primary metric.

---

## 11. Estimated training resource requirements [R]

These are estimates, not measurements. Hardware: RTX 5080 16 GB, Ryzen 9 9950X3D, 96 GB RAM.

| Job | Approx. size | Estimated time | VRAM |
|---|---|---|---|
| M1 classifier, 224 px, ~8.4k train images, 30 epochs | ~0.25M image-passes | 10–20 min | < 4 GB |
| M1 segmentation, 256×448, ~4.2k train images, 80 epochs | ~0.34M | 30–60 min | 4–8 GB |
| M2 detector, 640 px, ~1k images, 150 epochs | ~0.15M | 20–40 min | 4–8 GB (batch 32) |
| M2 detector, 1280 px or tiled | ~4× compute | 1.5–3 h | 10–14 GB (batch 8–16) |
| Edge TPU export (full int8 PTQ / QAT + `edgetpu_compiler`) | per model | minutes; QAT adds one fine-tune run | — |

- **Bottleneck:** JPEG decoding of the TLoNY (24 MP) and WalkScapes (up to 18 MP) originals.
  - Pre-resize to a cached copy (long side ~2048) under `prepared/`, or use tiles.
  - 16 CPU cores are sufficient.
- **Disk:**
  - originals: 9.8 GB (WalkScapes 6.0 GB);
  - prepared data adds about 60 MB (masks and labels; images are hard links);
  - checkpoints should go to `models/` (git-ignored).

---

## 12. Recommended next steps

1. **Architecture review decisions:**
   - (a) Model 1: classifier vs segmentation baseline.
   - (b) Model 2: single- vs two-stage, input resolution, and box granularity (`--nested-policy`).
   - (c) Whether to drop `ped_countdown` from v1.
   - (d) Whether to accept the CeyMo exhaustive-label assumption.
2. **Approve or decline data acquisition:** Ampel-Pilot photos (3.7 GB), and a small local capture session (US-style signals, crosswalk negatives, night). The capture doubles as the only fully independent test set.
3. **Human annotation:**
   - signal boxes on PTL (image-level labels make pre-sorting trivial);
   - countdown boxes on existing Roboflow and TLoNY images;
   - define the semantics of PTL `countdown_blank` and `none` from the original LytNet paper or the authors before mapping them.
4. **Implement per-source class-loss masking** in the Model 2 training loop, using the `annotated_classes` field.
5. **Add a dataloader-side resize cache** for TLoNY and WalkScapes before training.
6. **Resolve licences:** FPV (contact the authors); WalkScapes non-commercial scope; Roboflow upstream rights. Do this before any publication or commercial use.
7. **Keep `clean_eval` subsets as the headline metrics.** Report official-split numbers only for comparison with the literature, and flag their leakage.

---

## Appendix A — Reproducing everything

```
cd <repository root>
$env:PED_ASSIST_DATA_ROOT = "G:/Projects/IMGVID_Final"   # your data root
python data/audit/audit_datasets.py            # ~1 min first run (full decode, all cores but two), seconds when cached
python data/audit/make_contact_sheets.py       # stratified sample, crop and duplicate-pair sheets
python data/preparation/prepare_traffic_signals.py   # [--nested-policy keep|outer|inner] [--link-mode hardlink|copy]
python data/preparation/prepare_crossing_context.py
python data/audit/verify_prepared.py
python data/audit/make_figures.py
python -m unittest discover -s tests/data -t . -v
```

**Structure**

- `configs/datasets/sources.yaml`: registry, paths, licences.
- `configs/datasets/ontology.yaml`: all mappings.
- `data/adapters/` (parsers), `data/audit/` (scan, validate, dedup, viz), `data/preparation/` (splits, ontology, export).
- `reports/audit/`: `samples.csv`, `objects.csv`, `masks.csv`, `issues.csv`, `dup_pairs.csv`, `leakage_summary.csv`, `summary.json`.
- `prepared/`: training views and manifests.

**Originals untouched [V]**

- No script writes under `datasets/`.
- Repeated audit runs re-used the cache for all 15,521 files. The cache key is size + mtime, so a modified file would have been re-scanned.

**Hard-link caveat:** a prepared image *is* the original file. Never edit prepared images in place; use `--link-mode copy` if a pipeline must modify images.

## Appendix B — Contact sheets inspected

All sheets are in `figures/contact_sheets/`. Seed 453 is used throughout; each dataset has two independent 16-tile sheets stratified by split × class × lighting.

**Sample sheets**

- `samples_{ceymo,fpv,ptl,tlony,roboflow_pedlight,walkscapes}_{1,2}.jpg`
- `samples_fpv_seed.jpg`

**Per-class crops** (up to 48 per class, cropped from the full-resolution originals)

- `crops_tlony_*.jpg`
- `crops_roboflow_pedlight_*.jpg`
- `crops_ceymo_pedestrian_crossing.jpg`

**Duplicate and leakage pairs**

- `pairs_dist{00..10}.jpg`
- `pairs_sequence_d07-11.jpg`, `pairs_sequence_d12-16.jpg`
- `pairs_cross_dataset.jpg`

**Prepared outputs** (in `figures/prepared/`)

- `traffic_signals_yolo_v1.jpg`
- `crossing_det_v1.jpg`
- `crossing_seg_v1.jpg`

| Sample sheet (PTL) | Crops (Roboflow `pedestrian Traffic Light`) |
|---|---|
| `<data root>/reports/figures/contact_sheets/samples_ptl_1.jpg` | `<data root>/reports/figures/contact_sheets/crops_roboflow_pedlight_pedestrian_Traffic_Light.jpg` |
| **FPV — only the approached crosswalk is masked** | **TLoNY `pedunknown` = side/back views** |
| `<data root>/reports/figures/contact_sheets/samples_fpv_1.jpg` | `<data root>/reports/figures/contact_sheets/crops_tlony_pedunknown.jpg` |
| **Roboflow quarantined subset** | **Burst shots across PTL train/test (d ≤ 6)** |
| `<data root>/reports/figures/contact_sheets/crops_roboflow_pedlight_green_pedestrian_light.jpg` | `<data root>/reports/figures/contact_sheets/pairs_dist06.jpg` |
| **Prepared Model 2 labels** | **Prepared Model 1 masks** |
| `<data root>/reports/figures/prepared/traffic_signals_yolo_v1.jpg` | `<data root>/reports/figures/prepared/crossing_seg_v1.jpg` |

![box sizes](figures/box_size_ecdf_640.png)
