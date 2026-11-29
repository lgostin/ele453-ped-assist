# Dataset inventory

Two groups of public datasets are in use (Model 3 datasets are still downloading: see
[`HAZARDS_DATA_PLAN.md`](HAZARDS_DATA_PLAN.md)). No Syracuse data were collected; Lola may record
unlabeled phone video for the demo. Code and commands: [`data/README.md`](../../data/README.md).

## 1. Datasets for the new subsystems (Models 1 and 2)

Registered in `configs/datasets/sources.yaml`, mapped by `configs/datasets/ontology.yaml`, and
audited in full in [`DATASET_REPORT.md`](DATASET_REPORT.md). Sample counts were re-checked
read-only on 2026-11-28 during the refactor and match the report (15,521 photographs in total).

| Key | Dataset | Task | Samples | Used for | Licence | Provenance |
|---|---|---|---|---|---|---|
| `ceymo` | CeyMo road markings (HF YOLO redistribution) | detection | 2,887 | Model 1 (crosswalk boxes) | MIT | Sri Lanka, dashcam |
| `fpv` | FPVCrosswalk2025 | segmentation | 3,450 | Model 1 (crosswalk masks) | **undocumented** | smartphone video + synthetic |
| `ptl` | PTL / ImVisible (LytNet) | image-level class + centre line | 5,059 | Model 1 presence; Model 2 image-level **evaluation** | MIT | Shanghai, pedestrian view |
| `tlony` | Traffic Lights of New York | detection | 151 | Model 2 (US ped + vehicle signals) | MIT | New York City |
| `roboflow_pedlight` | Roboflow "pedestrian traffic light" v1 | detection | 2,471 | Model 2 (ped signals) | CC BY 4.0 | mixed, unknown |
| `walkscapes` | WalkScapes | segmentation | 1,503 | Model 1 (zebra masks, negatives) | **CC BY-NC 4.0** | 10 Polish cities, smartphone |
| `ampel_pilot` | Ampel-Pilot | detection | 0 (images absent) | excluded | MIT | Germany |

Prepared outputs (counts in `data/manifests/prepared/*/stats.json`):

- **Model 2:** `prepared/traffic_signals/yolo_v1`. 8 classes: `ped_go, ped_stop, ped_countdown, ped_unknown, veh_red, veh_yellow, veh_green, veh_unknown`.
- **Model 1:** `prepared/crossing_context/seg_v1` (binary crosswalk masks: 0 background, 1 crosswalk, 255 ignore) and `det_v1` (1-class crosswalk YOLO, `all` and `strict` variants).

## 2. Datasets of the two-model baseline

Configured in `configs/datasets/baseline_sources.yaml`, downloaded with
`data/download/download.py` and merged into one 4-class YOLO set with
`data/preparation/merge_baseline.py`. Classes: `aps_button, ped_walk, ped_dont_walk, crosswalk`.

| Source | Status | Notes |
|---|---|---|
| Roboflow `garbage-y0auo/ped-push-button` | used | Actually a ~200-class US street-asset set from a car camera; only `PED_PUSHBUTTON` → `aps_button` is kept. No val split, so 15% of photos were carved out, grouped by original photo (each has 3 augmented copies `<orig>.rf.<hash>`). Buttons are cropped at a random 3–5× zoom (see below). |
| Roboflow `detection-abvhl/crosswalk_traffic_lights` (Korea) | used | G/R pedestrian signal + zebra crossing; checked visually. |
| Roboflow `uci-senior-project/pedestrian-signals` (US) | used | US walking person / orange hand. Many images are fisheye photos of a laptop screen. |
| Roboflow `it-xeoi4/crosswalk-tl4e7` | disabled | Boxes don't line up with crosswalks. |
| Roboflow `ai-robot/push-buttons` | disabled | Not verified to be street buttons. |
| Ampel-Pilot (Germany) | disabled | Image download returns 404. |
| PTL / ImVisible | **test only** | Unseen-city evaluation (`evaluation/benchmarks/ptl_signal_eval.py`); never used for training. |

Merged set as built on 2026-11-28 (used to train the baseline weights):

| split | images | aps_button | ped_walk | ped_dont_walk | crosswalk |
|---|---|---|---|---|---|
| train | 4270 | 1907 | 1196 | 1100 | 809 |
| val | 633 | 306 | 116 | 152 | 246 |
| test | 273 | 111 | 63 | 76 | 122 |

**Pushbutton zoom crop.** In the source photos the median button spans 1.5% of the frame,
about $0.015 \times 320 \approx 4.7$ px at a 320 px input, which is too small to detect.
`zoom_crop()` crops a window $1/z$ of the image size around a button, with $z$ drawn
uniformly from $[3, 5]$, so the button becomes $z$ times larger relative to the frame.
After cropping, the longest side $\max(w, h) \times 320$ of the 1,907 training buttons is
p10 = 11.5 px, median = 18.8 px, p90 = 31.0 px.

## 3. Annotation limitations to carry into every result

Baseline:

- **Partial labels.** Each source labels only some classes. Pedestrian signals visible but
  unlabeled in pushbutton photos count as background during training, which costs precision.
- **Domain gap.** Signal training data are Korean and US, and one US source is largely fisheye photos of a screen.
- **Split independence.** Only the pushbutton validation split is grouped (by original photo).
  The other sources use their publishers' splits, which were not checked for intersection-level separation.

New subsystems (details and evidence in `DATASET_REPORT.md`):

- **Leakage in official splits.** Near-duplicates cross the official train/eval boundaries
  (Roboflow test 63%, CeyMo valid 97%, CeyMo test 38%, PTL test 31%). Official test sets are kept;
  leaking images are removed from the training side; `clean_eval` flags the clean eval subset.
  Report `clean_eval` metrics as headline numbers.
- **Model 2 data are thin.** TLoNY has 151 images and a median box of about 6 px at 640 input. No source has `ped_countdown` boxes.
  Roboflow mixes housing boxes, lamp boxes and a quarantined augmented sub-collection.
- **Partial labels across sources** for Model 2: use per-source class-loss masking (`annotated_classes_by_source` in the prepared `data.yaml`).
- **Model 1 negatives are narrow.** Pedestrian-view negatives come only from WalkScapes (Poland),
  so an image classifier could learn which dataset an image came from instead of whether a crosswalk is present.
- **Licences.** FPV is undocumented; WalkScapes is non-commercial only. Resolve both before any publication.

**Safety.** `ped_go` / `ped_walk` mean a signal *displays* a go indication. That is never
evidence that crossing is safe.
