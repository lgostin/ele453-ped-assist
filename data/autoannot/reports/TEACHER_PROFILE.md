# Teacher resource profile (2026-12-02)

What was run: a bounded profiling pass with each teacher at its current configuration and no tuning. Inputs were public
proxy-3A images and public proxy signal crops, via `scripts/chain_profile_dense.sh`. Everything ran under
guarded_infer, one job at a time. The ceiling was 13 GB, because the light pilot-frame builder was alive throughout; it
also competed for CPU, which affects the CPU-sensitive rows.

How it was measured:
- nvidia-smi was sampled every 250 ms (`runs/profile_dense/smi.csv`), restricted to each job's timed loop by
  `scripts/profile_dense.py`.
- Stage timers come from `teachers.py` / `classify_signals.py` (CUDA-synchronised). YOLOE stages are ultralytics' own
  `speed`.
- Device placement was checked over every parameter and buffer.

| Teacher | Items | ms/item | Decode / pre / forward / post (ms) | Model calls per item | Precision | Batch | Model input | GPU util mean / median | Power mean / max (W) | Job CPU (% of 1 core) | Torch reserved (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yoloe-26s | 160 | 30 | 6.7 / 1.8 / 12.2 / 12.6 | 1 | fp32 | 1 | 736x1280 letterbox (imgsz 1280) | 12 / 19 % | 70 / 94 | n/a (run < 10 s) | 556 |
| yoloe-26l | 160 | 27 | 6.8 / 1.8 / 19.7 / 2.7 | 1 | fp32 | 1 | 736x1280 | 34 / 39 % | 127 / 141 | n/a | 864 |
| yoloe-26x | 160 | 36 | 6.6 / 1.8 / 27.7 / 2.7 | 1 | fp32 | 1 | 736x1280 | 44 / 59 % | 149 / 184 | n/a | 1,370 |
| gdino-tiny | 30 | 725 | 8 / 50 / 460 / 215 | 4 prompt chunks | fp32, TF32 off | 1 | 750x1333 | 45 / 46 % | 155 / 175 | 1,448 | 2,386 |
| llmdet-base | 30 | 706 | 8 / 49 / 554 / 103 | 4 | fp32, TF32 off | 1 | 750x1333 | 59 / 57 % | 192 / 217 | 1,162 | 2,806 |
| **llmdet-large** | 20 | 1,915 | 8 / 52 / **1,782** / 80 | **4** | **fp32, TF32 off** | 1 | 750x1333 | 82 / **99 %** | 238 / 259 | 688 | 9,706 |
| florence2-large | 10 | 1,790 | 10 / 129 / 1,657 / 3 | 12 generate() calls, 3 beams | fp16 | 1 | 768x768 | 31 / 32 % | 124 / 142 | 634 | 1,856 |
| Qwen3-VL-4B (classifier) | 80 crops | 418 | – / 6 / 418 / 0.1 | 1 generate(), ≤ 8 tokens | bf16 | 1 | ~190 tokens | 20 / 30 % | 77 / 143 | 726 | 8,702 |
| Qwen3-VL-2B (classifier) | 80 crops | 482 | – / 6 / 482 / 0.1 | 1 | bf16 | 1 | ~190 tokens | 17 / 25 % | 69 / 110 | 976 | 4,184 |

Shared GPU memory stayed at a constant 82 MB in every job (the CUDA context baseline, no growth). Disk writes were
≤ 0.18 GB per job.

## Device placement

- LLMDet-large: 343.6 M elements, all on cuda:0 (fp32 plus int64 index buffers).
- Florence-2-large: 776.7 M elements, all on cuda:0 (fp16).
- YOLOE-26x: 77.0 M elements, all on cuda:0 (fp32).
- Qwen3-VL: all parameters on cuda:0.

In every model there were zero non-CUDA parameters or buffers, no accelerate offload hooks and no `hf_device_map`.
Inputs are moved with `.to("cuda")` before the forward. There is no CPU offloading.

## Is LLMDet-large compute-bound or misconfigured?

It is both.

**Compute-bound.** The forward takes 93 % of the per-image time. During it the GPU sits at 99 % median utilisation, at
full SM clock (~2,940 MHz) and 238–259 W.

**Inefficient configuration.** The per-image cost is about 4 × 445 ms, for three reasons:

1. **Four full forwards per image.** The 31 hazard prompts are sent in chunks of 8 (a conservative guard against the
   256-token text limit). Each chunk re-runs the Swin-L image backbone and the fusion encoder/decoder on the same
   image. With the single-chunk signal vocabulary the same model ran at 335 ms/img. The 31 short prompts are well under
   256 tokens, so one or two chunks are probably possible.
2. **fp32 matmuls with TF32 disabled.** `torch.backends.cuda.matmul.allow_tf32` is False (the PyTorch default), so
   the matmuls do not use tensor cores. Correction (later): cuDNN convolutions *do* use TF32, because
   `torch.backends.cudnn.allow_tf32` defaults to True; the convolutions are a small part of this model. bf16 autocast
   or TF32 matmuls would likely be much faster on the RTX 5080 (measured in `runs/opt`, see `reports/opt_report.txt`).
3. **CPU pre/post-processing repeated per chunk.** About 130 ms per image, which produces the GPU gaps (82 % mean vs
   99 % median).

## Other teachers

- **YOLOE** is too small to saturate the GPU at batch 1. JPEG decode and pre/post-processing take ~11 ms of the
  27–36 ms. It is not a bottleneck at 28–36 img/s. The 26s post-processing figure (12.6 ms) is an outlier and was not
  investigated.
- **Florence-2** and **Qwen3-VL** are bound by autoregressive decode and kernel launches (20–45 % GPU). That makes them
  sensitive to CPU contention.
  - Qwen measured 418/482 ms here, against 206/114 ms over the full 377-crop run earlier.
  - Qwen-2B came out slower than 4B in this run, which points to CPU/launch overhead rather than GPU compute.
  - The pilot builder's HEVC decoding (~12 cores) was running concurrently. The earlier figures should be re-measured
    on an idle CPU before quoting them as throughput.

## Candidate fixes (not run; they change outputs and need re-validation on the proxy)

- LLMDet:
  - send all prompts in one chunk (or two), keeping a token-count check;
  - bf16 autocast, or `torch.backends.cuda.matmul.allow_tf32 = True`;
  - preprocess the image once and reuse `pixel_values` across chunks.
- Florence: greedy decoding (num_beams 1).
- Qwen: rerun on an idle CPU first; optionally pass several crops per generate() call.
