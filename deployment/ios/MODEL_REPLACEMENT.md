# Replacing a deployed model (if F2, or an experimental Model 3 checkpoint, qualifies)

Use this only after the owner has selected and frozen a checkpoint: Lola for Model 2 (F2), the spatial agent for
Model 3. The interpretation and alert code read class **names**, not a checkpoint, so a compatible checkpoint changes
the catalog, the exports and the demo preset, nothing else. Never overwrite a signed build or an existing catalog
entry: a new entry keeps the current model as the rollback. All commands run from the repository root (macOS,
`.venv-coreml`).

## 1. Intake (about 10 min)

From the owner: the checkpoint path, its SHA-256, the training commit, and the selected thresholds (conf, NMS IoU,
max_det, decision thresholds) with their evaluation record.

```bash
shasum -a 256 <checkpoint.pt>
```

It must equal the handoff's value.

**Class compatibility.** The checkpoint's `model.names`, in order, must:

| model | requirement | why |
|---|---|---|
| Model 2 | include `ped_go`, `ped_stop`, `ped_countdown`, `aps_button` exactly | used by `SignalHeads`, `ContextState`, `AlertManager`; other classes are drawn only |
| 3A | equal `SpatialClasses.classes3A`: person, two_wheeler, vehicle, dog, pole, bollard, cone_barrel, barrier, stairs, trash_bin, fire_hydrant, tree | used by the spatial step and the speech class lists (person, vehicle, pole) |
| 3B | equal `["surface_damage"]` | |
| Model 1 | 2-class LR-ASPP (background, crosswalk) with a `logits` output of 1 × 2 × S × S | `CrossingObserver` needs a square S × S map; a different S works, a different output does not |

A renamed or missing class is not a drop-in replacement. It needs a code change and a team decision.

## 2. Catalog entry (about 5 min)

Add a **new** entry to `deployment/ios/PedAssist/Inference/ModelCatalog.json`. Copy the current one (for example
`model2_yolov8s_480x640`) under a new id (for example `model2_f2_480x640`) and set:
- `weights` and `sha256`;
- `imgsz` and `input_wh`;
- `conf`, `iou`, `max_det`;
- `classes` (checkpoint order);
- `status`.

**Preprocessing must stay camera-shaped:** `input_wh` is Ultralytics' rectangular letterbox of the 1440 × 1920 frame:
- imgsz 640 → `[480, 640]`, no padding;
- imgsz 960 → `[736, 960]`, 8 px grey (114) padding per side;
- bilinear resize, RGB / 255.

Model 1: square letterbox, black padding, area-like (Lanczos) resize, ImageNet normalisation inside the graph
(`export_coreml.py` builds it).

## 3. Core ML export (about 5 min per model)

```bash
.venv-coreml/bin/python deployment/ios/export_coreml.py --list
.venv-coreml/bin/python deployment/ios/export_coreml.py <new id>
```

This writes `.mlpackage` and the compiled `.mlmodelc` to `artifacts/exports/coreml/`, with the id, classes, input
shape and source SHA-256 embedded. The app refuses a model whose embedded data disagrees with the catalog.

## 4. Parity (20–30 min)

Use the same frames as the current models, development walks only, never the held-out sessions.

```bash
.venv-coreml/bin/python deployment/ios/verify_coreml.py <new id> --images results/ios/models12_parity_v1/images_model2.txt --out results/ios/<new id>_parity_v1/
```

```bash
cp results/ios/<new id>_parity_v1/verify_<new id>.json artifacts/exports/coreml/
```

- Use `images_model1.txt` for Model 1, and the 283 walk frames of `results/ios/input_shape_v1` for Model 3. Add
  `--max-images 283` there: the default of 200 once cut that set short.
- The Swift test reads `verify_<id>.json` from `artifacts/exports/coreml/`: the script's default output, hence the
  `cp` above.
- Report **strict parity** (the `verify_coreml.py` limits) and **application-level acceptance** separately, as in
  `results/ios/models12_parity_v1/README.md`. Never relabel acceptance as strict parity.
- Then run the Swift Core ML parity tests:

  ```bash
  cd deployment/ios && TEST_RUNNER_PEDASSIST_EXPORTS=$PWD/../../artifacts/exports/coreml xcodebuild test -project PedAssist.xcodeproj -scheme PedAssist -destination 'platform=iOS Simulator,name=iPhone 17 Pro' -only-testing:PedAssistTests/CoreMLParityTests
  ```

  `CoreMLParityTests` reads the catalog ids it checks: add the new id where the current one is named.

## 5. Switch the demo preset (code change, about 10 min)

1. In `AppModel.demo`, replace the old id with the new one. The old entry stays in the catalog and appears under
   "Legacy and alternative" in the panel.
2. Run the full Swift suite with every data folder (`deployment/ios/README.md`, "Tests"; 60 / 60 at `c261866`) and
   `python -m pytest -q`.
3. Commit on a feature branch.

The interpretation fixtures and the walk replay do not depend on the checkpoint and need no regeneration. A new
matched-observation replay is only needed to describe the new model's behaviour on the walks: that is new inference,
the owner's call.

## 6. Signed build (about 15 min)

```bash
xcodebuild build -project deployment/ios/PedAssist.xcodeproj -scheme PedAssist -configuration Release -destination 'generic/platform=iOS' -allowProvisioningUpdates -derivedDataPath <scratch folder outside iCloud>
```

Then:

```bash
mkdir artifacts/builds/<new name> && ditto <scratch>/Build/Products/Release-iphoneos/PedAssist.app artifacts/builds/<new name>/PedAssist.app && git rev-parse --short HEAD > artifacts/builds/<new name>/COMMIT
```

```bash
sh deployment/ios/install_build.sh artifacts/builds/<new name>
```

That last command is a verify-only strict signature check. Also:
- make the IPA from an attribute-free copy (`Payload/PedAssist.app`, `COPYFILE_DISABLE=1 zip`) and write its
  SHA-256 beside it;
- check the bundled models with `ls PedAssist.app/Models`, and that the other models are byte-identical to the previous
  build;
- check the profile with `security cms -D -i PedAssist.app/embedded.mobileprovision`: both phones listed, and the
  expiry. The current profile expires **8 December 2026, 16:43 UTC**. After that, a build renews it, with Xcode signed
  in and the devices registered.

## 7. Install and acceptance (with approval per phone)

`ACCEPTANCE.md` §1–3, then §5 if time allows. Rollback is the previous build folder, reinstalled with
`install_build.sh`.

**Total from a frozen checkpoint to a verified signed build:** about 1.5 h. Add the device acceptance on top.
