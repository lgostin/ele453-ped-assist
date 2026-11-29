# Model 3A v1 vs frozen COCO yolov8n; input size; computational requirements

Trained 3A (`3a_guidecane_v1`, `best.pt` sha256 `a751b7d2…`) against the frozen COCO yolov8n that the runtime
uses today (sha256 `f59b3d83…`), on the **GuideCaneOD val split only** (2,259 images). The test split is
still untouched. The runtime's COCO weights are not replaced (shared runtime: team decision).

```powershell
python scripts/resource_monitor.py --log <log> -- python models/hazards/experiments/compare_coco_3a.py --trained <3a best.pt> --sizes 320 640 960
python scripts/resource_monitor.py --log <log> -- python models/hazards/obstacles/val_3a.py --weights <3a best.pt> --imgsz 960 --out <abs path>
python scripts/resource_monitor.py --log <log> -- python models/hazards/experiments/benchmark.py --source <prepared val images> --weights <w> --sizes 320 640 960 --device 0   # and --device cpu --max-images 30 --warmup 5
```

## 1. Evaluation conditions

- Same images, labels, input size, NMS (IoU 0.7), matching and metric code for both models. Only the classes both
  models know are scored: person, vehicle, two_wheeler, dog, fire_hydrant (8,355 of the 17,386 val boxes).
- COCO → hazards_3a: person → person; car, bus, truck → vehicle; bicycle, motorcycle → two_wheeler (the runtime
  alerts on both as vehicles); dog → dog; fire hydrant → fire_hydrant. NMS is repeated after mapping, so a van
  reported as both car and truck counts once. 3A's other seven classes are ignored.
- **AP50 / AP50-95**: area under the precision–recall curve; a detection is correct when its IoU with an unmatched
  labelled box of its class is at least 0.5 (AP50), averaged over IoU 0.50, 0.55, …, 0.95 (AP50-95). IoU of boxes
  $A$ and $B$ is $|A\cap B| / |A\cup B|$.
- **At the runtime threshold** (conf ≥ 0.35, `configs/runtime/desktop.yaml`): recall = matched labels / labels,
  precision = matched detections / detections, and **localization accuracy = mean IoU of the true positives**.
- Check: the script reproduces `val_3a.py` for 3A at 640 (person AP50 0.673 vs 0.673, vehicle 0.710 vs 0.712).
- Bias to keep in mind: the labels follow GuideCaneOD's conventions (what counts as a vehicle, parked bikes, partly
  hidden people). The trained model learned those conventions; COCO did not. Part of the gap is annotation style.

## 2. Results (val, `compare_val.csv`)

| class (labels) | model | AP50 @640 | AP50-95 @640 | recall @640 | precision @640 | TP IoU @640 | AP50 @960 | recall @960 |
|---|---|---|---|---|---|---|---|---|
| person (3,132) | COCO | 0.600 | 0.362 | 0.558 | 0.708 | 0.819 | 0.656 | 0.668 |
| | **3A** | **0.673** | **0.405** | **0.619** | **0.750** | 0.812 | **0.725** | **0.698** |
| vehicle (3,510) | COCO | 0.659 | 0.417 | 0.593 | 0.730 | 0.836 | 0.706 | 0.677 |
| | **3A** | **0.710** | **0.455** | **0.674** | **0.737** | 0.826 | **0.745** | **0.721** |
| two_wheeler (1,395) | COCO | 0.334 | 0.178 | 0.220 | 0.688 | 0.797 | 0.445 | 0.338 |
| | **3A** | **0.545** | **0.298** | **0.442** | **0.717** | 0.796 | **0.610** | **0.529** |
| dog (116) | **COCO** | **0.701** | **0.511** | **0.552** | **0.941** | 0.881 | **0.725** | **0.595** |
| | 3A | 0.553 | 0.380 | 0.448 | 0.839 | 0.869 | 0.598 | 0.526 |
| fire_hydrant (202) | COCO | 0.543 | **0.434** | **0.520** | 0.665 | 0.897 | 0.601 | 0.535 |
| | 3A | **0.583** | 0.402 | 0.510 | **0.805** | 0.858 | **0.623** | **0.589** |

At the runtime's current 320 px, recall at conf 0.35 is low for both models: person 0.30 (COCO) / 0.39 (3A),
vehicle 0.39 / 0.49, two_wheeler 0.08 / 0.25.

Reading:

- **Fine-tuning helped the classes that matter most for alerts.** People +0.06 recall, vehicles +0.08, two-wheelers +0.22
  (GuideCaneOD's class also covers e-trikes, which COCO has no class for), at equal or better precision.
- **It lost some COCO behaviour on rare classes.** Dogs (715 training boxes) drop 0.15 AP50; hydrant boxes are less
  tight (AP50-95 0.40 vs 0.43). COCO also places boxes slightly tighter overall (TP IoU about 0.01 higher). A 3A v2
  could add COCO images of dogs and hydrants, or distil from the COCO model.
- **Input size matters more than the weights.** 320 → 640 roughly doubles recall for both models. GuideCaneOD
  objects are small (median person 22 px, pole 13 px, bollard 8 px at 640).

## 3. 3A at 960 px without retraining (all 12 classes, `metrics_val_3a_960.json`)

| | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 640 (trained size) | 0.720 | 0.572 | 0.628 | 0.376 |
| **960** | 0.706 | **0.627** | **0.668** | **0.402** |

Small objects gain most: bollard AP50 0.716 → 0.805, cone_barrel 0.687 → 0.783, person 0.673 → 0.727. Barrier is the
only class that drops (0.603 → 0.570): fences fill much of the frame, and at 960 their image scale moves further from
the 640 training scale. Training at 960, or tiling, is the next 3A experiment; it costs 2.25× the compute.

## 4. Latency (`bench_*.csv`)

50 val frames decoded into RAM first; end-to-end = `predict()` from a decoded frame to boxes (letterbox, inference, NMS),
mean (p95). Desktop: RTX 5080, Ryzen 9 9950X3D (16 cores). Batch 1, PyTorch FP32 (GPU: Ultralytics default FP32).

| model | size | GFLOPs | GPU inference ms | GPU end-to-end ms | CPU inference ms | CPU end-to-end ms |
|---|---|---|---|---|---|---|
| COCO yolov8n | 320 | 2.2 | 4.4 | 5.6 (6.1) | 5.0 | 5.8 (9.0) |
| | 640 | 8.9 | 4.1 | 5.3 (6.3) | 9.7 | 10.8 (14.8) |
| | 960 | 19.9 | 4.8 | 6.9 (19.2) | 17.7 | 20.0 (30.7) |
| 3A v1 | 320 | 2.2 | 4.4 | 5.6 (6.2) | 4.7 | 5.5 (8.2) |
| | 640 | 8.8 | 4.1 | 5.4 (6.6) | 9.9 | 11.1 (15.0) |
| | 960 | 19.7 | 4.8 | 6.8 (18.8) | 16.1 | 18.1 (24.8) |
| 3B v1 | 640 | 8.8 | 4.1 | 5.1 (6.0) | | |

- On the GPU, a batch-1 nano model is bound by kernel-launch overhead: latency barely changes with size. Peak
  allocated GPU memory is 25 / 40 / 60 MB at 320 / 640 / 960. On the CPU, latency follows the FLOPs.
- 3A and COCO are the same network apart from the last layer, so their cost is identical; 3B too.
- Peak resources of the evaluation runs (`resources_*.json`): GPU memory ≤ 2.9 GB, system RAM ≤ 19 %.

## 5. Computational requirements and export paths (both environmental networks)

| | 3A v1 | 3B v1 |
|---|---|---|
| network | YOLOv8n, 12 classes | YOLOv8n, 1 class |
| parameters | 3.14 M | 3.14 M |
| GFLOPs at 320 / 640 / 960 | 2.2 / 8.8 / 19.7 | same |
| weights (`best.pt`, FP16 checkpoint) | 6.5 MB | 6.5 MB |
| INT8 weights (expected) | about 3.2 MB | about 3.2 MB |

FLOPs grow with the input area: for input side $s$, $\text{GFLOPs}(s) \approx 8.8\,(s/640)^2$, because every
convolution runs on a feature map whose size is proportional to $s^2$.

**Running both networks on every frame doubles Model 3's cost** (17.6 GFLOPs at 640). Options, cheapest first:
run 3B at a lower rate than 3A (ground damage does not move); or merge `surface_damage` into 3A as a 13th class
(one network, one pass, about 8.8 GFLOPs) once 3B's value is shown. Both need scheduler decisions (team).

Export paths (not implemented; device work waits for team agreement and an owner):

| target | path | notes |
|---|---|---|
| desktop / laptop CPU | ONNX (`yolo export format=onnx`) → ONNX Runtime or OpenVINO | static input size; usually faster than PyTorch on CPU |
| Coral Edge TPU | INT8 TFLite → `edgetpu_compiler` (`deployment/coral/export_edgetpu.py`, written, untested) | full-integer quantization with a calibration set from the training images; fixed input; 320–416 px is realistic; check how many ops map to the TPU |
| iPhone | Core ML (`format=coreml`, FP16 or INT8) | Neural Engine; owner and app not decided |

Accuracy must be re-measured after each export (INT8 usually costs a few mAP points, most on small objects).

## 6. Decisions for the team

- Replace the runtime's COCO weights with 3A? 3A is better on people, vehicles and two-wheelers and adds poles,
  bollards, cones, barriers, stairs, bins and trees. It is worse on dogs. The alert manager uses COCO class names
  (`car`, `bus`, …), so a switch needs a class-name mapping in the shared runtime.
- Raise the runtime input size from 320? On GuideCaneOD, 640 roughly doubles recall and costs about 5 ms more on this CPU.
