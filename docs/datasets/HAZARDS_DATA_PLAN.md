# Model 3 incoming datasets: preparation plan (2026-11-28)

Status (updated 2026-11-29, Phase 2B): **all six datasets are verified, registered and audited.** The 3A ontology
(`hazards_3a` v1) is approved and GuideCaneOD is prepared (`prepared/hazards_3a/`, `results/hazards/3a_guidecane_v1/`).
RDD2022, IndianFootpath and ProjectSidewalk: `results/hazards/ground_audit_v1/README.md`, which corrects this plan:
the RDD2022 mirror's `pothole` class is mostly manholes and road markings (use the official XML release), all three
official splits leak, and ProjectSidewalk's `SurfaceProblem.zip` exists (9,092 Street View crops with point labels).

Earlier status (2026-11-28, Phase 2A): **ROD, GuideCaneOD and HRP4K are verified, registered and audited**
(`results/hazards/dataset_audit_v1/README.md`); a Model 3A ontology is *proposed* (`ontology.yaml`, `hazards_3a`)
and nothing is prepared. Indian Footpath, RDD2022 and Project Sidewalk are still downloading; the rest of this plan
applies to them. Corrections from the audit: ROD's 541 name-based cross-split groups are 357 pixel-confirmed groups
plus 233 generic-name collisions, and pixel evidence adds 707 cross-split pairs under different names; ROD stores
5,138 boxes as polygons; GuideCaneOD's release ships no `labels/*.cache` files and no group manifest.

Evidence labels used below (same as `configs/datasets/ontology.yaml`):
**verified** = checked on the local files; **documented** = stated on the dataset's page or README (read
2026-11-28); **assumption** = inferred, to be re-checked.

## 1. Summary

| Key (proposed) | Dataset | Download state | Task, format | Classes | Licence | Use |
|---|---|---|---|---|---|---|
| `rod` | ROD-Dataset (HF `Abtinzandi/Obstacle-Detection-Dataset-YOLO`) | **in progress** (~37 % of 48,661 files) | detection, YOLO txt (verified: `data.yaml`) | 25 (below) | MIT, but "integrated Roboflow Universe sources retain their original licenses" (documented) | 3A |
| `guidecane` | GuideCaneOD (GitHub release v1.0) | not started | detection, YOLO txt + COCO JSON (documented) | 17 (below) | labels CC BY-NC 4.0; **images not covered**, from WOTR (MIT) and VIDVIP (redistributed with author permission) (documented) | 3A |
| `hrp4k` | HRP4K (HF mirror `dronefreak/HRP4K`) | not started | detection, YOLO txt + `metadata.jsonl` (documented) | `pothole` | CC BY 4.0 (documented) | 3B |
| `rdd2022` | RDD2022 (HF mirror `dronefreak/RDD2022`) | not started | detection, YOLO txt + COCO JSON; the original is Pascal VOC (documented) | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole | **CC BY-SA 4.0** (share-alike) (documented) | 3B |
| `footpath_in` | Indian Footpath Damage Segmentation (Zenodo 17154852 v2) | not started | semantic segmentation masks + severity CSV (documented); mask encoding **not stated** | **not stated** | CC BY 4.0 (documented) | 3B |
| `sidewalk_sp` | Project Sidewalk "SurfaceProblem" (HF `projectsidewalk/sidewalk-tagger-ai-validated`) | not started | image classification / tags, imagefolder (documented); README empty | **not stated** | MIT (documented) | 3B (crop classifier) |
| `walkscapes` | WalkScapes (already registered) | complete | semantic segmentation | includes `obstacle` (3) and `ground` (4) | CC BY-NC 4.0 | 3A/3B negatives, ground ROI, figures |

ROD classes (verified, `data.yaml`; note the typo `Teraffic Barrel`): Bike, Building, Car, Person, Stairs,
Traffic sign, Electrical Pole, Road, Motorcycle, Dustbin, Dog, Manhole, Tree, Guard rail, Pedestrian crosswalk,
Truck, Bus, Bench, Traffic Cone, Fire hydrant, Teraffic Barrel, Plant Pot, Electrical Box, Chair, Bicycle Rack.

GuideCaneOD classes (documented): person, dog, bike_moto, vehicle, blind_road, crosswalk, red_light,
green_light, pole, roadblock, short_post, hydrant, barrier, tree, trash_bin, stairs, sign.

## 2. Facts per dataset that change the plan

- **ROD**, verified on the complete metadata files (`rename_map.csv`, `images_manifest.csv`,
  `class_distribution.csv`), not on images:
  - Splits are train 19,186 / valid 3,511 / test 1,629, with 40,195 boxes.
  - All 24,326 images were renamed from Roboflow names `<source>.rf.<hash>`. They come from 16,466 source
    photos, and 3,347 of those have more than one augmented copy.
  - **541 source photos have copies in more than one official split (3,037 images): the official split leaks.**
  - The data are long-tailed: Person 8,962 boxes against Bicycle Rack 244.
  - Documented: an aggregate of 26 Roboflow collections plus in-house images from Canadian and Iranian cities.
    The page does not mention WalkSentry; whether ROD is the WalkSentry data is **unconfirmed**.
- **GuideCaneOD** (documented): 15,237 images and 136,723 boxes; train 10,684 / val 2,259 / test 2,294,
  described as a "group-based, leakage-safe split". The release contains Ultralytics `labels/*.cache` files.
  Ultralytics also writes caches next to labels, so **never train from the original folder**; train
  from a hard-linked prepared view (`data/README.md`). Empty label files mean no annotated object.
- **HRP4K** (documented): the mirror has 4,086 images (train 2,286 / valid 900 / test 900). The official train split
  is incomplete: 1,917 annotated images are missing from the Zenodo zip, and the mirror drops them.
  Images are up to about 3.8k px wide. Viewpoint and capture vehicle are not stated.
- **RDD2022** (documented): 38,385 images, a 70/15/15 re-split by the mirror. The official challenge test labels are not public.
  About one third of the images have no damage label. Mostly vehicle-mounted cameras and drones in six countries,
  so the viewpoint is a **road from a car, not a sidewalk from a pedestrian**.
- **Indian Footpath** (documented): 583 images, real footpaths in India, segmentation masks. Class or
  severity names, mask encoding and splits are not stated: read the README and CSV after download.
- **Project Sidewalk** (documented): the page shows one `default` subset (`train`, about 24,806 rows, 71 GB),
  not a `SurfaceProblem` subset. **The download script requests `Validated/SurfaceProblem.zip`; whether that path
  exists is unverified.** The script runs `set -euo pipefail`, so a missing path would stop it at that last step.

## 3. Required adapter extensions (after download, not before)

Reuse `data/adapters/parsers.py`, `data/audit/` and `data/preparation/`; register each dataset in
`configs/datasets/sources.yaml`; map classes in `configs/datasets/ontology.yaml` with a `basis`.

| Dataset | Adapter | Work needed |
|---|---|---|
| ROD | `yolo_det` (existing) | Registry entry only (`{split}/images`, `{split}/labels`, splits `train, valid, test`). Group hint: `roboflow_source_stem()` applied to `old_stem` from `rename_map.csv` (a small lookup in the adapter). |
| GuideCaneOD | `yolo_det` (existing) | Registry entry; confirm the folder layout after extracting the tar parts. Extraction must write next to the archives, not into another dataset. |
| HRP4K | `yolo_det` (existing) | Registry entry; check `metadata.jsonl` boxes against the YOLO txt on a sample. |
| RDD2022 | `yolo_det` (existing) | Registry entry; record country per image (from file names, if present) for per-country evaluation and grouping. |
| Indian Footpath | new `*_seg` adapter, modelled on `parse_walkscapes` | Only once the mask encoding and class list are known. |
| Project Sidewalk | new image-label adapter | Only once the archive's structure is known. Labels are image-level, so it fits approach 3 (crop classification), not detection. |

## 4. Partial annotation

Every source labels a different subset of the obstacles that appear in its images. Examples: ROD labels Manhole but
not curb; HRP4K labels only potholes; RDD2022 labels cracks and potholes but no obstacles; GuideCaneOD has no
pothole. An unlabelled pothole in ROD would teach a merged detector that potholes are background. Use the same remedy
as Model 2: per-source class-loss masking via `annotated_classes_by_source` in the prepared `data.yaml`
(see `prepare_traffic_signals.py`), or train 3A and 3B as separate networks so sources never mix.
Empty label files are "no labelled object of the annotated classes", never "no hazard".

## 5. Duplicate and leakage checks

Run `data/audit/audit_datasets.py` on each registered dataset. It builds leak groups from SHA-256, pHash
and metadata hints, then keeps official test sets and removes leaking images from the training side (`data/preparation/splits.py`).

- ROD: group by Roboflow source stem first (541 cross-split groups are already known), then pHash.
- ROD and GuideCaneOD both aggregate public collections; check **cross-dataset** pHash matches. The same holds for HRP4K and RDD2022 (both contain road potholes).
- RDD2022 and HRP4K mirrors re-split the data; treat their test splits as official, but check leakage the same way.
- WalkScapes is used for figures and negatives; keep its test images out of any training set.

## 6. Licensing

| Constraint | Datasets | Consequence |
|---|---|---|
| Non-commercial | WalkScapes (CC BY-NC 4.0, "training for commercial products is commercial use"), GuideCaneOD labels (CC BY-NC 4.0) | Fine for this course; any model trained on them is non-commercial. Attribute in the report and figures. |
| Share-alike | RDD2022 (CC BY-SA 4.0) | Redistributed derivatives of the dataset (prepared sets, figures) must stay CC BY-SA. We do not redistribute data. |
| Per-source licences | ROD (26 Roboflow collections keep their own licences) | Not listed on the page; look them up in the ROD paper (arXiv 2611.00681) before publishing anything. |
| Image rights separate from labels | GuideCaneOD | Commercial use of the images needs the source authors' permission. |
| Attribution | all | Cite every dataset in the final report; keep the attribution notes in `results/hazards/*/README.md`. |

## 7. Intended use

| Need | Candidate data | Notes |
|---|---|---|
| 3A: obstacles COCO lacks (pole, bollard / short post, barrier, roadblock, cone, stairs, bench, bin) | GuideCaneOD, ROD | Both are pedestrian-viewpoint (documented). Unify names first (`Electrical Pole`/`pole`, `Traffic Cone`+`Teraffic Barrel`/`roadblock`?, `Dustbin`/`trash_bin`); the ontology decision comes after looking at contact sheets. |
| 3A: people and vehicles | COCO weights already | Keep COCO behaviour; check that fine-tuning does not degrade it. |
| 3B approach 1 (full-frame detection) | HRP4K, RDD2022 (D40 pothole; cracks optional) | Road viewpoint, not sidewalk: expect a domain gap. Evaluate on pedestrian-view images. |
| 3B approach 2 (ground-focused segmentation / detection) | Indian Footpath, WalkScapes `ground`/`obstacle` | The only pedestrian-view damage source is small (583 images). |
| 3B approach 3 (proposals + crop classifier) | Project Sidewalk SurfaceProblem crops, plus crops from HRP4K / RDD2022 / Indian Footpath boxes or masks | `results/hazards/ground_proposals_v0/` shows low recall of edge proposals; score proposals against these labels first. |
| Raised pavement / tripping edges | none confirmed | No source documents a height or trip-edge label. RGB alone does not give height; treat it as an open gap. |

## 8. Order of work once downloads finish

1. Check each download completed (sha256 where provided, file counts against the documented numbers).
2. Register it in `sources.yaml`, run the audit, look at contact sheets, and record classes as verified.
3. Draft the 3A and 3B ontology sections with evidence; agree on them before preparing data.
4. Prepare hard-linked views with leak-aware splits; update `data/manifests/`.
