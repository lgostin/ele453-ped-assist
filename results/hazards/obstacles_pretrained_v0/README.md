# Model 3A: pretrained COCO yolov8n, input-size benchmark (no training)

Run 2026-11-28 on the development desktop: RTX 5080 (16 GB, compute capability 12.0), Ryzen 9 9950X3D,
Windows 11, Python 3.11.9, torch 2.11.0+cu128, ultralytics 8.4.220, opencv-python 5.1.0.
Weights: `weights.yaml` (official Ultralytics yolov8n.pt, COCO, unmodified).

```powershell
python models/hazards/experiments/benchmark.py --source <walkscapes>/dataset/imgs/test --device 0
python models/hazards/experiments/benchmark.py --source <walkscapes>/dataset/imgs/test --device cpu --sizes 320 640 --max-images 20 --warmup 3
python models/hazards/obstacles/inference.py --source <walkscapes>/dataset/imgs/test --imgsz 640 --device 0
```

Data: WalkScapes official `test` split. The benchmark uses the first 50 files in sorted order
(all 864×1920 portrait phone frames), decoded into RAM before timing. Confidence 0.25, batch 1, FP32.
Method: 10 warm-up calls per size; per-stage times from Ultralytics (it calls `torch.cuda.synchronize()`
at every stage boundary); end-to-end is a `perf_counter` around `predict()` with a synchronize
before and after. Peak memory is `torch.cuda.max_memory_allocated()`, which excludes the CUDA
context, so it is a lower bound.

## GPU (RTX 5080), 50 images

| imgsz | network input (H×W) | preprocess ms | inference ms | postprocess ms | end-to-end ms (mean / p50 / p95) | FPS | peak alloc MB | detections / image |
|---|---|---|---|---|---|---|---|---|
| 320 | 320×160 | 0.43 | 3.67 | 0.56 | 4.80 / 4.53 / 5.02 | 208 | 22.4 | 2.44 |
| 416 | 416×192 | 0.55 | 3.95 | 0.66 | 5.29 / 4.83 / 5.63 | 189 | 28.8 | 2.96 |
| 640 | 640×288 | 0.87 | 3.74 | 0.67 | 5.43 / 5.14 / 5.61 | 184 | 27.9 | 4.48 |
| 960 | 960×448 | 1.63 | 3.87 | 0.71 | 6.35 / 6.25 / 6.73 | 158 | 49.6 | 6.04 |

## CPU (9950X3D), 20 images (reference only)

| imgsz | preprocess ms | inference ms | postprocess ms | end-to-end ms (mean / p50 / p95) | detections / image |
|---|---|---|---|---|---|
| 320 | 0.37 | 4.76 | 0.26 | 5.58 / 4.95 / 9.29 | 2.70 |
| 640 | 0.83 | 7.80 | 0.35 | 9.17 / 8.00 / 15.94 | 5.20 |

## Interpretation

- **GPU inference time is flat (3.7–3.9 ms) from 320 to 960.** At batch 1 a 3 M-parameter network
  does not fill the GPU; the time is kernel-launch and Python overhead, not arithmetic. The desktop
  GPU therefore cannot rank input sizes for edge hardware. Measure on the target device (Coral, phone).
- Letterboxing keeps the aspect ratio and pads only to a multiple of 32, so a portrait frame at
  `imgsz` $s$ is an $s \times \approx 0.45s$ input. The work grows with the pixel count, about $s^2$:
  960 has $(960/320)^2 = 9$ times the pixels of 320.
- **Detections per image rise 2.5× from 320 to 960** (2.44 → 6.04). Judging from the annotated
  images (box sizes were not measured), the extra detections are small, distant objects such as
  parked cars far down the street, which rarely matter for a pedestrian's next steps.
  These are raw counts at confidence 0.25 with no ground truth; they are not accuracy.
- Peak allocated memory stays under 50 MB at every size. Memory is not a constraint for 3A on this GPU.

## Qualitative observations (`examples_640.jpg`, 640 px, conf 0.25, obstacle classes)

All 222 WalkScapes test images: 39 images with no detections at all. Totals by class: car 486, person 153,
truck 26, bicycle 14, bench 13, stop sign 7, fire hydrant 6, bus 5, potted plant 3, others ≤ 1.
Left to right in the figure:

1. `poland_000045`: the nearest bollard, the most relevant obstacle, is **missed**. Distant parked cars
   are found; a red-white post is labelled `fire hydrant 0.30`.
2. `poland_1_000099`: two people found; the **fallen sign base and pole on the sidewalk are missed**.
3. `poland_000478`: a blue round cycle-path sign is labelled `stop sign 0.48`.
4. `poland_1_000055`: **stairs are missed** (no COCO class); only a parked car is found.
5. `poland_000129`: people and cars on a crossing are found.

COCO has no bollard, pole, barrier, curb, stairs, manhole or construction class. Most detections
are vehicles that are far away and outside the walking path. The incoming obstacle datasets
(`docs/datasets/HAZARDS_DATA_PLAN.md`) are needed for the obstacle classes. No detection is ever evidence of a clear path.

## Attribution

Images in `examples_640.jpg` are from the WalkScapes dataset, © 2026 Kacper Chabros et al.,
licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Modified: resized,
detection boxes drawn. Used for non-commercial academic work only.
