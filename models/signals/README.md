# Model 2: signals and infrastructure

**Owner:** Lola Gostin. **Status:** v1 trained (YOLOv8n, 640 px, per-source class-loss masking);
results in [`results/signals/yolov8n_640_masked/`](../../results/signals/yolov8n_640_masked/).

## Responsibility

- Pedestrian WALK / DON'T WALK recognition (`ped_go`, `ped_stop`; `ped_go` means the signal *displays* go,
  never that crossing is safe).
- APS / pedestrian pushbutton localization (`aps_button`).
- Optional: vehicle traffic-signal recognition (`veh_*`).

Runs at a context-dependent frequency (more often near a crossing), with periodic fallback monitoring.

## v1 approach

One YOLOv8n detector (COCO-pretrained) with 9 classes: Daniel's 8-class signal ontology
(`configs/datasets/ontology.yaml`) plus `aps_button` (class 8). Input 640 px, because signal lamps are small.

**Per-source class-loss masking** (`masked.py`). Each source labels only some classes:

| Source | Labels |
|---|---|
| TLoNY (New York) | ped_go, ped_stop, ped_unknown, veh_red, veh_yellow, veh_green, veh_unknown |
| Roboflow pedestrian traffic light v1 | ped_go, ped_stop |
| Baseline pushbutton crops (US street assets) | aps_button |

Without masking, a vehicle light that is visible but unlabelled in a Roboflow photo, or a signal in a
pushbutton photo, would be trained as background. The classification loss of image $b$, class $c$ is
multiplied by $M_{b,c} = 1$ if that image's source labels class $c$, else $0$, so unlabelled classes are
ignored for that image. `ped_countdown` has no boxes in any source, so it is masked everywhere and
never trained; ignore it at inference.

## Data

`$PED_ASSIST_DATA_ROOT/prepared/signals_aps_v1/` (built by `build_dataset.py`): images hard-linked from
`prepared/traffic_signals/yolo_v1` and the baseline merged set, labels rewritten (pushbutton 0 → 8).

| Split | Roboflow | TLoNY | Pushbutton |
|---|---|---|---|
| train | 853 | 127 | 1,748 |
| val | 127 | 23 | 288 |
| test | 119 | 0 | 101 |

## Files

| File | What |
|---|---|
| `build_dataset.py` | build the 9-class view and per-source lists |
| `masked.py` | masked loss, model and trainer; converts saved weights back to a plain `DetectionModel` |
| `train.py` | train (150 epochs, patience 30, `fliplr=0`) |
| `evaluate.py` | per-source box metrics (only classes that source labels) + PTL image-level go/stop with unsafe-GO rate |

```powershell
$env:PED_ASSIST_DATA_ROOT = "C:/ele453project/d"
python models/signals/build_dataset.py
python models/signals/train.py
python models/signals/evaluate.py --weights artifacts/runs/signals/yolov8n_640_masked/weights/best.pt
```

## Open

- Two-stage design (head detector + high-resolution state classifier) for tiny TLoNY signals (`DATASET_REPORT.md` §10).
- Countdown labels; more US pedestrian signals; PTL signal boxes (§9).
- Whether pushbuttons stay in this network or get their own (ARCHITECTURE.md §10).
