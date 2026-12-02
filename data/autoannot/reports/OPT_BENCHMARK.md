# Bounded teacher inference optimisation (2026-12-02)

**Setup**
- Public proxy sets only:
  - proxy-3A: 160 GuideCaneOD val images, 1,094 boxes;
  - signal crops: 377 ground-truth crops (Roboflow / TLoNY).
- One guarded job at a time, no concurrent video decoding.
- Ceiling 15 GB: no other guarded job was alive.
- nvidia-smi sampled every 250 ms.
- Raw numbers: `reports/opt_report.txt`. Scripts: `scripts/chain_opt.sh`, `llmdet_opt.py`, `yoloe_opt.py`,
  `classify_batched.py`, `agreement.py`, `opt_report.py`.
- Shared GPU memory stayed at 82 MB in every job, with no growth.

**Reading the agreement columns:**
- "kept" / "new" compare with the family's reference, over reference boxes with score ≥ 0.2.
- "set-identical" counts images whose boxes are all equal (prompt, box and score to 4 decimals).

## LLMDet-large

The 30-prompt hazard vocabulary is 88 tokens with [CLS]/[SEP]. The limit is max_text_len 256, so one group would not
be truncated.

| Variant | ms/img | Speed-up | GPU util mean/median | Power mean | Peak dedicated | mAP50 | Set-identical | Kept / new | Mean \|Δscore\| |
|---|---|---|---|---|---|---|---|---|---|
| reference: fp32, 4 groups, processor per group | 1,882 | 1.00 | 91 / 99 % | 259 W | 10.0 GB | 0.297 | – | – | – |
| preprocess once | 1,854 | 1.02 | 92 / 99 % | 263 W | 10.0 GB | 0.297 | 160/160 | 1.00 / 0 | 0.0001 |
| + backbone features reused (exact) | 1,594 | 1.18 | 92 / 99 % | 250 W | 10.0 GB | 0.297 | **160/160** | 1.00 / 0 | 0.0001 |
| + TF32 matmul/conv | 1,413 | 1.33 | 91 / 99 % | 224 W | 10.0 GB | 0.296 | 0/160 | 0.991 / 67 | 0.0035 |
| + bf16 autocast | 1,278 | 1.47 | 89 / 98 % | 218 W | 9.9 GB | 0.299 | 0/160 | 0.978 / 166 | 0.0093 |
| 2 groups (+ backbone reuse) | 872 | 2.16 | 90 / 99 % | 251 W | 10.3 GB | **0.270** | 0/160 | 0.721 / 1,328 | 0.062 |
| 1 group (+ backbone reuse) | 505 | 3.73 | 85 / 97 % | 256 W | 10.5 GB | **0.250** | 0/160 | 0.580 / 1,710 | 0.099 |

**Findings**
- **Backbone reuse is exact and free.** The Swin image backbone does not see the text, so its multi-scale features can
  be computed once per image and reused for every prompt group. That gives 15 % less time with identical outputs.
- **Preprocessing once is exact** but saves only about 26 ms per image.
- **Prompt grouping is not equivalent.**
  - With all 30 prompts in one pass, person AP falls from 0.55 to 0.26 (R@P50 from 0.79 to 0) and vehicle AP from
    0.67 to 0.60.
  - Only 58 % of the reference boxes survive, and 1,710 new boxes appear.
  - The text context changes every phrase's scores. Two groups is in between.
  - Not adopted. It would need a per-class re-validation and a re-chosen threshold set.
- **Reduced precision is close, but not identical.**
  - TF32 keeps 99.1 % of the reference boxes; bf16 keeps 97.8 %.
  - Per-class AP is within ±0.03 for both. The largest bf16 change is two_wheeler (n = 17), 0.26 → 0.29; small
    barrier recall goes from 3 of 7 to 2 of 7.
  - Some individual scores move by up to 0.55 (TF32) and 0.70 (bf16), so a few boxes cross the thresholds.
- **Recommended configuration:** fp32 + backbone reuse (exact; 1.18×) now. bf16 + backbone reuse (1.47×) is a
  candidate, to adopt only together with re-checked per-class thresholds.
- **Power** fell from 259 W to 218 W with bf16.
- **Compute-bound throughout.** GPU utilisation stayed at 97–99 % median in every variant.

## YOLOE-26x

| Variant | ms/img | img/s | GPU util mean/median | Power mean | Peak dedicated | mAP50 | Kept / new | Mean \|Δscore\| |
|---|---|---|---|---|---|---|---|---|
| reference: fp32, batch 1, imgsz 1280 | 39.3 | 25.4 | 45 / 66 % | 159 W | 1.7 GB | 0.283 | – | – |
| fp16 | 28.9 | 34.6 | 41 / 50 % | 158 W | 1.2 GB | 0.284 | 0.998 / 1 | 0.0013 |
| batch 8 | 48.9 | 20.5 | 67 / 84 % | 224 W | **10.8 GB** | 0.268 | 0.976 / 39 | 0.043 |
| imgsz 1600 | 47.9 | 20.9 | 58 / 74 % | 198 W | 2.0 GB | 0.276 | 0.917 / 122 | 0.094 |
| imgsz 1920 | 65.4 | 15.3 | 65 / 80 % | 209 W | 2.6 GB | 0.247 | 0.866 / 278 | 0.124 |
| 2×2 tiles + full frame | 161.6 | 6.2 | 70 / 77 % | 210 W | 1.7 GB | 0.250 | 0.993 / 949 | 0.054 |

**Findings**
- **fp16 is effectively equivalent.** All per-class AP are within 0.01, the largest score change is 0.023, and it is
  1.36× faster with less memory. It is a safe adoption.
- **Batching does not help.**
  - It is slower per image. Ultralytics letterboxes the whole batch to one shape, so mixed aspect ratios get extra
    padding.
  - That padding changes predictions: mAP falls from 0.283 to 0.268.
  - Reserved memory rose to 10.5 GB.
  - Not adopted.
- **Higher resolution is mixed, and the proxy is a poor test of it.**
  - Only 4 of the 160 images are larger than 1280 px, so 1600 and 1920 mostly upsample.
  - At 1600: pole AP 0.03 → 0.07, stairs 0.10 → 0.19, small-vehicle recall 0.64 → 0.80, small-person recall
    0.56 → 0.65 and small-cone recall 0.81 → 0.85.
  - Also at 1600: person AP 0.57 → 0.50 and two-wheeler AP 0.43 → 0.33.
  - At 1920 the losses grow (person AP 0.42). Bollard is the only class that gains: AP 0.03, small-object recall
    0.07, against 0 at 1280.
  - Our frames are 1440×1920, so imgsz 1600–1920 would be closer to native resolution there. That benefit can't be
    measured without labelled footage.
- **Tiles add 949 boxes** (mostly low-score duplicates or fragments) and lower mAP to 0.250.
- **Recommended configuration:** fp16, batch 1, imgsz 1280 for bulk 3A. imgsz 1600 is a candidate only for a
  stairs / pole / small-object pass, to be validated on human-reviewed frames.
- **CPU utilisation** for the YOLOE runs is not available: they finish in under 10 s, and the guard samples CPU every
  10 s.

## Qwen3-VL classifier (frozen attribute prompt and mapping, 377 public crops, idle CPU)

| Variant | ms/crop | GPU util mean/median | Power | CPU (% of 1 core) | Peak dedicated | False WALK | DON'T WALK → WALK | Readable acc (committed) | Abstain (readable) | Unreadable abstained | Agreement with batch 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4B, batch 1 (frozen v1) | 199.8 | 41 / 46 % | 125 W | 1,505 | 9.4 GB | 12/223 | 1/71 | 0.963 | 4.0 % | 8/36 | – |
| 4B, batch 8 | **48.6** | 62 / 70 % | 182 W | 724 | 10.2 GB | 13/223 | 1/71 | 0.958 | 4.0 % | 6/36 | 371/377 |
| 2B, batch 1 | 259.5 | 29 / 33 % | 97 W | 1,316 | 4.7 GB | 0/223 | 0/71 | 1.000 | **91 %** | 34/36 | – |
| 2B, batch 8 | 44.7 | 50 / 46 % | 140 W | 563 | 5.6 GB | 0/223 | 0/71 | 1.000 | 92 % | 34/36 | 372/377 |

**Findings**
- **Concurrent decoding caused the earlier slowdown.** With an idle CPU, 4B batch 1 is back to 200 ms per crop
  (206 ms in the first run). The 418 ms measured earlier was CPU contention from the concurrent video decoding.
- **Batch 8 is 4.1× faster for 4B.** It agrees with batch 1 on 371 of 377 crops (one more false WALK: 13 vs 12).
- **Batching is not equivalent** (left padding changes numerics). Batch 1 stays the registered configuration for the
  frozen v1 evaluation. Batch 8 is a throughput option for bulk annotation, where every state is reviewed anyway.
- **Qwen-2B is not usable with the frozen prompt.**
  - It answers `<shape>walking_person</shape>`, which the mapping rejects, so it abstains on 91 % of readable signals.
  - Hence its 0 false WALKs.
  - It is even slower than 4B at batch 1, because it is bound by CPU and kernel launches rather than GPU compute.
- **GPU utilisation is low** at batch 1 (≤ 46 %), so the GPU is underused there.

## Not done (bounded scope)

- **Not tested:**
  - bf16 + 2 groups;
  - LLMDet batching across images;
  - YOLOE bf16 (not offered by the ultralytics predictor);
  - Qwen batch sizes other than 8;
  - torch.compile / TensorRT.
- **Not adopted:** no variant has been adopted in the pipeline yet. The current scripts keep their defaults.
