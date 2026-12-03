# Model 3A fine-tuning annotation: definition and workflow (v1, 2026-12-01)

**Applies to:** every frame added to a Model 3A fine-tuning or selection set from the iPhone recordings
(`models/hazards/experiments/model3_label_candidates.py`).

**Privacy:** images stay in `artifacts/` (git-ignored), never in `datasets/`, and are never uploaded.

**Tool:** labelme 5.5.0, local only, started through `scripts/labelme_isolated.py`.

## Classes and box rules

The 12 `hazards_3a` classes, in this order: person, two_wheeler, vehicle, dog, pole, bollard, cone_barrel, barrier,
stairs, trash_bin, fire_hydrant, tree.

- **Label every object of these 12 classes in the image,** not only the one that was the reason for choosing it. A
  real object left unlabelled teaches the model that it is background.
- **The box is the tight rectangle around the visible part.** An object cut by the image edge is boxed to the edge.
  An occluded object is boxed around what is visible.
- **Size floor:** objects whose visible part is under 16 px in both directions (canonical 1440 × 1920 image) may
  be skipped. All larger ones are labelled.
- **Not labelled:** reflections, pictures, signs showing an object, and objects seen through glass that are not on
  the walker's side.
- **Class notes:**
  - **person:** includes partly visible people (an arm, legs) when recognisable.
  - **vehicle:** cars, vans, trucks and buses, parked or moving.
  - **two_wheeler:** bicycles, motorcycles and scooters, with or without a rider (a rider is also `person`).
  - **pole:** lamp posts, sign posts, signal poles, push-button posts.
  - **bollard:** short posts, about 1.2 m or less.
  - **cone_barrel:** traffic cones, drums, barrels.
  - **stairs:** a flight of two or more steps, as one box around the visible steps.
  - **tree:** the trunk and lower canopy beside the path.
- **barrier (changed for these experiments, decision of 2026-12-01):** rigid or temporary structures placed to block
  or channel people or traffic. This includes **jersey barriers** (concrete or water-filled plastic), construction
  barricades and fences, and A-frame barricades. Each continuous run is one box.
  - **Mixed definitions:** GuideCaneOD's `barrier` boxes were not made with this definition. They are mostly small
    and distant, and jersey barriers are rare in them. Any experiment that uses these labels must say so, and must
    report `barrier` separately for the iPhone and GuideCaneOD data.

## Workflow for each image (labelme)

```powershell
artifacts\tools\labelme-5.5.0\venv\Scripts\python.exe scripts\labelme_isolated.py artifacts\hazards\model3_annotation_3a_n\train
```

1. **Review the proposals.** The frozen E7 detections are shown as proposals labelled `?<class>`, with the E7
   confidence in the description. They are not labels. For each one, choose one of:
   - **accept:** relabel it to the class without `?`;
   - **correct:** move or resize it, then relabel it;
   - **delete it:** for false boxes, such as a frame-filling `?trash_bin` over pavement.
2. **Draw every missing object** of the 12 classes as a rectangle.
3. **Tick the image flag `verified_all_classes`** only when every object in the image has been checked. An image
   with no object is a valid negative: tick the flag and leave no box.
4. **Export:** `model3_label_candidates.py export` writes YOLO labels only for flagged images with no `?` label
   left, and lists every image it refused.

**Review:** a second person checks a random 10 % of the flagged images before training, and the disagreements are
recorded. Detector output is never written into a training label without this human step.
