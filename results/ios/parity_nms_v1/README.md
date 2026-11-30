# Core ML parity failures: converted network vs NMS (2026-11-30)

**Why.** `verify_coreml.py` compares the deployed Core ML detector (float16 network + Apple's NMS) with PyTorch on the
same input. E7 fails its pre-set limit (max abs Δconf ≤ 0.02, fixed on the tooling fixtures) at 0.36–0.74, and every
export fails on ALL compute units (`results/ios/input_shape_v1/`). The limits are **not** relaxed here; this separates
the causes and measures what they change.

**Method** (`deployment/ios/parity_nms.py`, Mac CPU compute units). The deployed package is a pipeline: network, then
Apple's NMS. Its network stage is run on its own (same float16 weights the app runs) and both raw heads go through the
same Ultralytics NMS (frozen conf, NMS IoU, 300 boxes):
- **T** PyTorch head → Ultralytics NMS (the Python runtime); **C** Core ML network → Ultralytics NMS; **A** Core ML
  network → Apple NMS (the app).
- T vs C = conversion only; C vs A = NMS implementation only; T vs A = both. Raw heads compared anchor by anchor
  (anchors whose best class score is ≥ 0.01 in either).
Data: the 283 walk frames; GuideCaneOD val 3:4 portrait (341, labelled); 3B val IndianFootpath + HRP4K (932, labelled).

## Raw network (float16 conversion)

| export, data | best-class score abs diff: mean / p99 / max | box coordinate abs diff, px: mean / p99 / max |
|---|---|---|
| E7 736 × 960, walk (35,602 anchors) | 0.0032 / 0.0187 / 0.322 | 0.16 / 0.91 / 9.9 |
| E7 960 × 960, walk | 0.0032 / 0.0189 / 0.195 | 0.17 / 0.86 / 9.7 |
| E7 736 × 960, val portrait (90,608 anchors) | 0.0028 / 0.0174 / 0.235 | 0.13 / 0.73 / 8.8 |
| E3 480 × 640, walk | 0.0016 / 0.0132 / 0.037 | 0.19 / 0.77 / 1.1 |
| E3 640 × 640, 3B val (17,475 anchors) | 0.0017 / 0.0125 / 0.084 | 0.19 / 1.59 / 18.1 |

So the network itself differs: about 1 % of live anchors move by more than 0.02 in score, a few by 0.1–0.3. That
alone breaks the pre-set limit; it is float16 arithmetic, not an NMS artefact.

## Detections at the operating point

| export, data | T vs C (conversion): crossings, images differing, mean Δconf | C vs A (NMS): crossings, extra boxes kept by Apple | T vs A |
|---|---|---|---|
| E7 736 × 960, walk | 22, 20 of 283, 0.0053 | 6, +7 of ~1,716 | 24 crossings |
| E7 960 × 960, walk | 28, 25 of 283, 0.0052 | 4, +9 | 30 |
| E7 736 × 960, val portrait | 82, 73 of 341, 0.0052 | 6, +16 of ~4,050 | 85 |
| E7 960 × 960, val portrait | 71, 65 of 341, 0.0053 | 11, +21 | 76 |
| E3 480 × 640, walk | 2, 2 of 283, 0.0058 | 0, identical | 2 |
| E3 640 × 640, 3B val | 9, 9 of 932, 0.0045 (1 box without counterpart) | 0, identical | 9 |

Class agreement ≥ 0.9997 everywhere. The NMS implementations agree to mean Δconf ≤ 0.0006 and IoU 0.999; Apple's
per-class NMS keeps about 0.4–0.5 % more 3A boxes (probably an anchor surviving for a second class; not checked box by
box) and is identical for the one-class 3B. The very large single "Δconf" values (up to 0.56) come from the counterpart rule pairing a box with a
suppressed near-duplicate (see `results/ios/input_shape_v1/README.md`, frame f23784), in both comparisons.

## Downstream significance (labelled data, AP50 and P / R at conf 0.25)

| | T (PyTorch) | C (Core ML network, Ultralytics NMS) | A (Core ML, Apple NMS) |
|---|---|---|---|
| E7 736 × 960, val portrait | 0.6329, 0.699 / 0.615 | 0.6341, 0.698 / 0.616 | 0.6334, 0.696 / 0.616 |
| E7 960 × 960, val portrait | 0.6448, 0.703 / 0.617 | 0.6451, 0.704 / 0.620 | 0.6439, 0.700 / 0.620 |
| E3 640 × 640, IndianFootpath + HRP4K | 0.3278, 0.590 / 0.312 | 0.3301, 0.596 / 0.315 | 0.3298, 0.596 / 0.315 |

All differences ≤ 0.0023 AP50 and ≤ 0.006 in precision or recall, in both directions: the conversion and Apple's NMS
do not measurably change detection quality. On ALL compute units (Neural Engine) the earlier run gave E7 736 × 960
AP50 0.6314 (`input_shape_v1`), 0.002 below CPU: the Neural Engine's float16 path differs slightly from the CPU's.

## Conclusion

- The parity failures are real float16 conversion differences at the tail of the score distribution, plus a small
  NMS-implementation effect for 3A; they are not decoding or geometry bugs (geometry is exact: torch on the explicit
  letterbox equals Ultralytics' own preprocessing).
- They change which boxes cross 0.25 on 8–10 % of 3A walk frames (22 % of the denser labelled portrait images) and on
  about 1 % of 3B frames, and do not change labelled accuracy measurably. The pre-set limit stays failed and recorded. For the runtime this means: do not expect
  frame-by-frame identical reports from Python and the phone; compare them with tolerance (the spatial step's
  3-hit confirmation and tracking already smooth single-frame threshold flips).
- A float32 export would remove the conversion part but would most likely not run on the Neural Engine (untested); not
  pursued without a need.
