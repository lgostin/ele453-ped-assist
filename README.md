# Edge-Accelerated Pedestrian Crossing Assistance

ELE 453/653 final project, Lola Gostin and Daniel Mejia.

A camera pipeline that helps a visually impaired pedestrian at a street crossing.
It finds the APS / pushbutton first, falls back to the pedestrian signal state,
and announces only path-relevant hazards. It runs on a laptop CPU now and on a
Coral Edge TPU by switching the config file.

**Safety rule (enforced in code):** the system reports what it sees and when
it's unsure. It never says "clear", "safe" or "no cars". Every sentence it can
speak is listed in `ped_assist/phrases.py`. Anything else raises an error, and
a test checks this.

```
frame ─► Model A (COCO: people, vehicles) ─┐
      └► Model B (ours: button, signals,   ├─► IoU tracker ─► alert logic ─► speech queue
                  crosswalk)              ─┘   (3-frame confirm)  (APS → signal → hazards)
```

## Quick start (laptop, no Coral)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                     # 13 behaviour tests
python run.py --source my_walk.mp4 --out debug.mp4      # any phone video
```

`run.py` prints each alert as it's spoken, writes `alerts.csv` and prints a
summary (FPS, latency per model, alerts per minute, repeats). These are the
evaluation numbers for the report. Until Model B is trained, it runs with
Model A only.

## Data: public datasets only

| Source | What | Used for |
|---|---|---|
| Roboflow `garbage-y0auo/ped-push-button` | pushbuttons, 781 imgs | train |
| Roboflow `detection-abvhl/crosswalk_traffic_lights` | G/R signal + zebra crossing | train |
| Roboflow `it-xeoi4/crosswalk-tl4e7` | crosswalk, 290 imgs | train |
| Ampel-Pilot (Germany) | 3696 imgs, red/green ped-light boxes | train/val/test |
| PTL / ImVisible (Shanghai) | image-level signal state | **unseen-city test only** |

```bash
pip install roboflow
python data/download.py --roboflow-key YOUR_KEY   # free key: roboflow.com → Settings → API Keys
python data/download.py --ampel                    # ~3.7 GB, needs zip/unzip or 7-Zip
python data/download.py --ptl                      # ~0.8 GB
python data/merge_datasets.py --inspect            # CHECK the class mapping printout
python data/merge_datasets.py                      # → datasets/merged/data.yaml
```

Before training, look at about 20 images from each Roboflow source. Disable
(`enabled: false` in `data/sources.yaml`) any source whose "buttons" are
elevator buttons or whose "signals" are car traffic lights.

## Train, evaluate and export

```bash
python train/train_infra.py                        # GPU or Colab; prints test mAP per class
python eval/ptl_signal_eval.py --weights runs/infra/weights/best.pt \
    --images datasets/raw/ptl/images --csv datasets/raw/ptl/repo/Annotations/testing_file.csv
python train/export_edgetpu.py --weights runs/infra/weights/best.pt --name infra
python train/export_edgetpu.py --weights yolov8n.pt --name yolov8n
```

`ptl_signal_eval.py` reports accuracy, reject rate ("unknown"), and the
**dangerous error rate**: WALK predicted when the truth is DON'T WALK.

## On the Coral (Daniel)

1. Copy `models/*_edgetpu.tflite` from the export step.
2. `pip install tflite-runtime` and the Coral runtime (`libedgetpu1-std`). With
   `pycoral`, use Python 3.9 or older.
3. `python run.py --config configs/pipeline_coral.yaml --source 0 --speech espeak`

`configs/pipeline_coral.yaml` can also run Google's pretrained SSD COCO model
through pycoral (`backend: pycoral`). The pycoral path has **not been tested
yet**, because the Coral wasn't available while it was written.

## Repo map

```
run.py                    main loop + metrics
configs/                  pipeline.yaml (CPU), pipeline_coral.yaml
ped_assist/
  detectors.py            ultralytics (CPU or Edge TPU) + pycoral backends
  tracker.py              IoU tracker, tracks confirmed after 3 hits
  geometry.py             left/ahead/right, distance proxy h/H, walking corridor
  alerts.py               APS-first → signal fallback → hazards, cooldowns, crowd
  phrases.py              the only sentences allowed
  speech.py               priority queue, stale-alert dropping, espeak/pyttsx3
data/                     download, merge (class remap + block split), sources.yaml
train/                    fine-tune Model B, INT8 + Edge TPU export
eval/                     PTL unseen-city signal-state evaluation
tests/                    alert-logic behaviour tests (no model needed)
```

## Known limitations (for the report)

- **Domain gap:** the training signals are German or other non-US. US signals
  use a white "walking person" and an orange "hand", so expect lower accuracy
  on Syracuse footage.
- **Partial labels:** each source labels only some classes, so an unlabeled
  button in a signal image counts as background during training.
- **Distance** comes from box height, not a depth sensor. That is a rough proxy.
- **Vehicles:** a parked car and a moving car produce the same alert. The
  message says "detected", never "approaching".
