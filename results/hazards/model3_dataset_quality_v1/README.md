# Model 3A training-data quality: oversized `dog` and `trash_bin` boxes (2026-12-01)

**Question:** E7 announces frame-filling false `dog` and `trash_bin` boxes on iPhone walks. In the training set
(`hazards_3a/yolo_v2`, GuideCaneOD only), 198 of 704 `dog` boxes (28 %) and 299 of 1,464 `trash_bin` boxes (20 %)
cover more than 30 % of the image. Are these annotations wrong, and would correcting or excluding them help more than
adding hard negatives?

**Scope:** no training, and nothing in the frozen datasets or checkpoints was changed. Every computation ran under
`scripts/guarded_run.py`. The review sheets are private, in `artifacts/hazards/model3_dataset_quality/`.

## 1. Visual audit of 50 oversized training boxes (`judgements_sample50.jsonl`)

**Sample:** 25 `dog` and 25 `trash_bin` boxes, drawn at random (seed 453) from the oversized training boxes. I viewed
every image, with all its labels drawn.

| | dog (25) | trash_bin (25) |
|---|---|---|
| real object of that class | 25 | 25 |
| box correct (tight, right object) | 25 | 25 |
| class error | 0 | 0 |
| other objects in the image left unlabelled | 2 minor (a partial person's leg; the car a dog sits in) | 0 seen |
| scene | 23 pet photographs (sofas, beds, carpets, lawns); 2 street photographs taken standing | close-up phone photos of Chinese waste-sorting bins; 3 top-down shots of a lid filling the frame (T02, T05, T17); 3 catalogue-style product photos (T12, T15, T23) |

**What the sample shows:**
- **None of the 50 boxes is a box or class error.**
- **Upper bound on the error rate:** with 0 errors in $n$ independent draws, the "rule of three" gives an approximate
  95 % upper bound of $3/n$ on the true error rate: 12 % per class ($n = 25$) and 6 % pooled ($n = 50$). The
  derivation: $(1-p)^n \ge 0.05$ gives $p \le -\ln(0.05)/n \approx 3/n$.
- **What they really are:** these are **legitimate close-ups, from photo collections that are not walking views.**

## 2. Where they come from (`dog_coco_match.json`, `source_family.json`, `oversize_inventory.json`)

**No source manifest:** GuideCaneOD ships no per-image source list (its images are credited to WOTR, VIDVIP and PTL).
Attribution therefore uses two independent signals.

**`dog`: COCO 2017.** Each GuideCaneOD dog image was matched against the local COCO 2017 annotations (all train and
val dog boxes). A match needs the same image width and height, and a `dog` box with IoU > 0.9.
- **What IoU means:** the area where the two boxes overlap, divided by the area they cover together; 1 means
  identical boxes.
- **Training images:** **577 of 605 training dog images (95 %) are COCO images.** That includes **all 198 oversized
  dog boxes.**
- **Walking views:** only 16 training `dog` boxes come from walking-video frames (1280 × 720, 1920 × 1080 and other
  16:9 sizes) or PTL photos.
- **Test contamination:** 65 of 75 test images with dogs are also COCO images. yolov8n was pre-trained on COCO
  train2017, so dog test scores are partly optimistic (this extends the COCO note in `phase4_final/README.md`).

**`trash_bin`: a set of small portrait close-up photos.**

| source family (by image size) | train `trash_bin` boxes | oversized |
|---|---|---|
| walking video or PTL | 349 | **1 (0.3 %)** |
| small portrait photos (≤ 500 px, mostly 300 × 400, 225 × 400) | 384 | **230 (60 %)** |
| other photos | 731 | 68 (9 %) |

- **Val and test:** they hold only 2 and 4 boxes of the small-portrait family. That is why val shows only 1 %
  oversized bins against 20 % in train: **GuideCaneOD val cannot measure what this subset teaches.**
- **COCO:** it has no bin class, so this family comes from another collection that the release does not name.

## 3. Link to the iPhone false positives (hypothesis, consistent with the evidence)

**Training:**
- dogs are learned almost only from pet photographs: a large animal filling the frame over carpet, grass or sand;
- bins are learned largely from close-ups in which a single object fills the frame, some dark or black, some lids
  seen from above.

**iPhone:** the false boxes appear exactly where an iPhone at walking height sees a large uniform region: empty
pavement at night, the walker's shadow, a close parked car. The candidates prepared below include frame-filling
`trash_bin` boxes over a close blue car and over empty night pavement.

**Caveat:** the mechanism is not proven. A controlled comparison (§4) would test it.

## 4. Correct, exclude, or add hard negatives?

| option | cost | expected effect |
|---|---|---|
| **correct** the oversized boxes | none possible | the audited labels are correct; there is nothing to correct |
| **exclude** the oversized boxes (or their images) | no annotation | removes 193 of 605 dog images (32 %) and about 20 % of bin boxes, all with correct labels. It may reduce frame-filling outputs, but it also removes real close-ups, and dog is already the weakest class (test AP50 0.50). The remaining 412 dog images are still COCO pet photos, so the domain gap stays. GuideCaneOD val cannot show the loss (it has 8 oversized dogs and 6 bins) |
| **add hard negatives** from iPhone walks | about 2–2.5 h of annotation (183 prepared frames) | adds what the training set lacks: walking-view frames where a frame-filling region is not a dog or bin, and close cars labelled `vehicle`. The original data stays untouched |

**Recommendation:**
- **Primary experiment:** **hard negatives (3A-N), keeping the original data.**
- **Exclusion as a zero-annotation ablation arm:**
  - **runs:** "3A-X" (exclusion only) and "3A-NX" (both), with the same parameters as 3A-N, about 25 min of GPU each;
  - **evaluation:** on the same annotated selection set, with the registered selection rule;
  - **adoption:** only if it lowers false frame-filling boxes without lowering dog and bin recall on the selection
    set.
- **What all arms need:** the selection set annotated (99 frames, about 2.5–3 h). Final evaluation is on the
  2 December recordings, reserved for that.

## 5. Annotation tool and prepared candidates (not training data yet)

**Tool:** labelme 5.5.0 in its own venv, `artifacts/tools/labelme-5.5.0/` (git-ignored; `requirements.lock.txt`).
- **Pins:** onnxruntime 1.19.2 and numpy 1.26.4. The newest onnxruntime (1.32.0, pulled in unpinned) crashed on
  import with an access violation.
- **Launcher:** `scripts/labelme_isolated.py` redirects `~/.labelmerc` and gdown's cache to `<tool>/home`, and Qt
  settings to an ini file. **Checked:** no `~/.labelmerc` in the real profile, no `HKCU\Software\labelme`.
- **Network:** nothing is uploaded. Only the optional AI polygon modes download model files.

**Candidates** (`artifacts/hazards/model3_annotation_3a_n/`; `model3_label_candidates.py prepare`):

| folder | frames | source | purpose |
|---|---|---|---|
| `train` | 183 | `20261130-151440` (69) and `-185958` (114): one frame per 2-s window with a frame-filling short-class E7 box | hard negatives and corrections |
| `selection` | 99 | `20261201-171451`: 39 frame-filling frames plus 60 random frames (seed 453) | checkpoint selection (false frame-filling boxes and recall of the other classes) |

**Proposal handling:**
- every E7 box is a `?<class>` proposal, and a person must accept, correct or delete each one;
- `export` refuses any image that still has a `?` label or is not flagged `verified_all_classes`;
- the definition and workflow are in `docs/datasets/MODEL3_FINETUNE_ANNOTATION.md` (which includes jersey
  barriers as `barrier`).

**Held-out data:** the evening held-out sessions and the 2 December recordings were not touched.
