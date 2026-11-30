# Model 3 annotation protocol for iPhone recordings (v1)

**For:** whoever labels the Model 3 subset of an iPhone walk. **Status:** proposal (2026-11-30, Daniel).
The recordings are private: unblurred faces and number plates. The exported frames stay on the workstation, outside
git and outside `datasets/`, and are never uploaded to a third-party service. Hosted CVAT counts as a third-party
service; use a local CVAT instance.

## Subset (first walk, development data)

`results/hazards/model3_rgb_v1/annotation_subset.json` lists 26 sequences of 3 s from session `20261130-151440`.
Every 6th frame is labelled, 15 frames per sequence, 390 frames in all. The number of sequences per segment type:

| segment type | sequences |
|---|---|
| outdoor sidewalk / path | 10 |
| crossing | 6 |
| indoor | 6 |
| parking lot | 2 |
| stairs | 2 |

How the sequences were chosen:
- The segment types come from manually identified time ranges (`models/hazards/experiments/model3_segments.py`).
- Each type's sequences are placed at random (seed 20261130) inside equal shares of that type's time.
- Neither detector outputs nor poses were read, so the subset cannot favour frames on which the detectors did well.
- Placing by time means 4 of the 6 crossing sequences fall in the long intersection (463–508 s, two crosswalks).

Export: `model3_annotation.py export` writes one folder per sequence. Each folder becomes one CVAT task of type
"video / image sequence", with its frames in name order. `index.csv` maps each task frame back to `frame_id`.

## What to label

- **Classes:** the 13 classes of `environment_v1`, listed in `labels.txt`:
  - person, two_wheeler, vehicle, dog, pole, bollard, cone_barrel, barrier, stairs, trash_bin, fire_hydrant, tree, surface_damage.
  - Definitions: `configs/datasets/ontology.yaml`. Ordinary cracks are not surface damage.
- **Boxes:** label every visible instance, also far, small and partly hidden ones, including those the detector would miss. Boxes are tight, in the canonical (upright) image.
- **Tracks:** label as CVAT tracks, so one physical object keeps one id across the 15 frames of its sequence.
- **Per box:**
  - the `occluded` flag;
  - a `contact` attribute: `visible` (the ground contact point is in view), `occluded` (hidden by another object), or `truncated` (cut off by the image edge).
- **Surface damage:** potholes and broken pavement as boxes; a polygon too if the extent matters.
- **Unsure cases:** mark the box with the attribute `unsure` = true rather than leaving it out.
- **Not labelled:** classes outside the ontology (benches, kerbs, signs, crosswalk markings), even when they matter to a pedestrian. Note any important ones in the task description.

## Export and import

Export each task as "CVAT for video 1.1" and save it as `<sequence>.xml` next to its image folder. Then run
`model3_annotation.py import --subset-dir <folder> --out <folder>/labels.json`. The import maps task frames to
`frame_id` and rejects labels outside the ontology.

## Use of the labels

- **Phase 6C.1 accuracy:** frame-level and track-level recall and precision of E7 / E3 per segment type, with indoor and outdoor reported apart. These are development numbers.
- **Independent evaluation:** uses later sessions, recorded separately by session and location. Those are never annotated with this subset's choices in mind.
