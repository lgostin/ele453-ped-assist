"""Run one open-vocabulary teacher over a list of images and save its raw predictions (one JSON line per image).

  python -I scripts/teachers.py --teacher llmdet-large --images pilot/images.txt --vocab hazards_3a signals \
      --out runs/llmdet-large/preds.jsonl [--conf 0.05]

Every prompt in configs/prompts.json is its own text class; each prediction keeps the prompt that fired and the target
class it maps back to. Thresholds are deliberately low: precision/recall are swept later in evaluate.py, so the raw
file must keep low-confidence boxes. Images are read one at a time (bounded RAM); one model is on the GPU.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_budget  # noqa: E402
import model_pins  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HF = {"gdino-tiny": "IDEA-Research/grounding-dino-tiny", "llmdet-base": "iSEE-Laboratory/llmdet_base",
      "llmdet-large": "iSEE-Laboratory/llmdet_large", "florence2-large": "florence-community/Florence-2-large"}
YOLOE_W = {"yoloe-26s": "yoloe-26s-seg.pt", "yoloe-26l": "yoloe-26l-seg.pt", "yoloe-26x": "yoloe-26x-seg.pt"}


# Per-stage wall time (s) summed over the timed images: preprocessing (CPU resize/normalise + host-to-device copy),
# forward (GPU model call, synchronised), postprocessing (box decoding, NMS, label mapping)
STAGES = {"pre": 0.0, "forward": 0.0, "post": 0.0}
INPUT_SHAPES = set()
TIMING = [True]                                  # False during the untimed warm-up


class stage:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        torch.cuda.synchronize(); self.t = time.time()

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        if TIMING[0]:
            STAGES[self.name] += time.time() - self.t


def placement(module):
    """Device and dtype of every parameter and buffer: proves nothing is left on (or offloaded to) the CPU."""
    devs, dtypes, off = {}, {}, []
    for n, t in [*module.named_parameters(), *module.named_buffers()]:
        devs[str(t.device)] = devs.get(str(t.device), 0) + t.numel()
        dtypes[str(t.dtype)] = dtypes.get(str(t.dtype), 0) + t.numel()
        if t.device.type != "cuda":
            off.append(n)
    hooks = sorted({type(m._hf_hook).__name__ for m in module.modules() if hasattr(m, "_hf_hook")})
    return {"elements_by_device": devs, "elements_by_dtype": dtypes, "non_cuda_tensors": off[:20], "n_non_cuda": len(off),
            "accelerate_offload_hooks": hooks, "hf_device_map": getattr(module, "hf_device_map", None)}


def load_vocab(groups):
    cfg = json.loads((ROOT / "configs" / "prompts.json").read_text())
    return [(p, cls) for g in groups for cls, ps in cfg[g].items() for p in ps]


def map_label(label, prompts):
    # Grounding models return the matched words, sometimes a fragment or a merge of two phrases: map to the prompt
    # that equals it, else the longest prompt containing it, else the prompt it contains
    label = label.strip().lower()
    exact = [p for p in prompts if p == label]
    inside = sorted([p for p in prompts if label and label in p], key=len, reverse=True)
    contains = sorted([p for p in prompts if p in label], key=len, reverse=True)
    return (exact or inside or contains or [None])[0]


def yoloe_runner(name, vocab, conf, imgsz):
    from ultralytics import YOLOE
    w = ROOT / "weights" / YOLOE_W[name]
    m = YOLOE(str(w))
    prompts = [p for p, _ in vocab]
    m.set_classes(prompts, m.get_text_pe(prompts))
    version = f"{w.name} sha256:{hashlib.sha256(w.read_bytes()).hexdigest()[:16]}"
    m.predict(Image.new("RGB", (64, 64)), device=0, imgsz=imgsz, verbose=False)      # builds the predictor on cuda
    m.predictor.model.register_forward_pre_hook(lambda mod, x: INPUT_SHAPES.add(tuple(x[0].shape)) if TIMING[0] else None)

    def run(img):
        r = m.predict(img, device=0, conf=conf, imgsz=imgsz, iou=0.6, max_det=300, verbose=False, retina_masks=False)[0]
        if TIMING[0]:                            # ultralytics times its own stages (ms per image)
            for k, v in (("pre", "preprocess"), ("forward", "inference"), ("post", "postprocess")):
                STAGES[k] += r.speed[v] / 1000
        return [(prompts[int(c)], float(s), [float(v) for v in b]) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
    run.info = {"precision": "fp16" if getattr(m.predictor.model, "fp16", False) else "fp32", "batch": 1, "imgsz": imgsz,
                "placement": placement(m.predictor.model.model)}   # AutoBackend wraps the nn.Module
    return run, version


def grounding_runner(name, vocab, conf, chunk=8):
    from huggingface_hub import HfApi
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    repo = HF[name]
    proc = AutoProcessor.from_pretrained(repo, revision=model_pins.rev(repo))
    model = AutoModelForZeroShotObjectDetection.from_pretrained(repo, revision=model_pins.rev(repo)).to("cuda").eval()
    prompts = [p for p, _ in vocab]
    # The text encoder takes at most 256 tokens, so the vocabulary is sent in chunks of a few phrases per pass
    chunks = [prompts[i:i + chunk] for i in range(0, len(prompts), chunk)]
    version = model_pins.version(repo)

    @torch.inference_mode()
    def run(img):
        out = []
        for ch in chunks:
            with stage("pre"):
                inp = proc(images=img, text=[ch], return_tensors="pt").to("cuda")
            if TIMING[0]:
                INPUT_SHAPES.add(tuple(inp["pixel_values"].shape))
            with stage("forward"):
                raw = model(**inp)
            with stage("post"):
                res = proc.post_process_grounded_object_detection(raw, inp.input_ids, threshold=conf, text_threshold=conf,
                                                                  target_sizes=[img.size[::-1]], text_labels=[ch])[0]
                for b, s, t in zip(res["boxes"], res["scores"], res["text_labels"]):
                    p = map_label(t, ch)
                    if p:
                        out.append((p, float(s), [float(v) for v in b]))
        return out
    run.info = {"precision": str(next(model.parameters()).dtype).replace("torch.", ""), "batch": 1,
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "prompt_chunks": len(chunks),
                "forwards_per_image": len(chunks), "placement": placement(model)}
    return run, version


def florence_runner(name, vocab):
    from huggingface_hub import HfApi
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    repo = HF[name]
    proc = AutoProcessor.from_pretrained(repo)
    model = Florence2ForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).to("cuda").eval()
    task = "<OPEN_VOCABULARY_DETECTION>"
    first = {}
    for p, cls in vocab:                     # one generate() per prompt is slow: use only the first synonym per class
        first.setdefault(cls, p)
    version = model_pins.version(repo)

    @torch.inference_mode()
    def run(img):
        out = []
        for p in first.values():
            with stage("pre"):
                inp = proc(text=task + p, images=img, return_tensors="pt").to("cuda", torch.float16)
            if TIMING[0]:
                INPUT_SHAPES.add(tuple(inp["pixel_values"].shape))
            with stage("forward"):
                ids = model.generate(**inp, max_new_tokens=256, num_beams=3, do_sample=False)
            with stage("post"):
                txt = proc.batch_decode(ids, skip_special_tokens=False)[0]
                res = proc.post_process_generation(txt, task=task, image_size=img.size)[task]
                out += [(p, None, [float(v) for v in b]) for b in res.get("bboxes", [])]   # Florence-2 gives no scores
        return out
    run.info = {"precision": "fp16", "batch": 1, "generate_calls_per_image": len(first), "num_beams": 3,
                "placement": placement(model)}
    return run, version


def tiled(run, grid):
    """Full frame plus an overlapping grid x grid set of original-resolution tiles (SAHI-style slicing), merged by
    class-wise NMS. Small objects such as pedestrian signals get more pixels per object inside a tile."""
    from torchvision.ops import batched_nms

    def run_tiled(img):
        W, H = img.size
        tw, th = int(W / grid * 1.25), int(H / grid * 1.25)        # 25 % overlap so no object is cut by every tile
        preds = list(run(img))
        for gy in range(grid):
            for gx in range(grid):
                x0, y0 = min(int(gx * W / grid), W - tw), min(int(gy * H / grid), H - th)
                for p, s, b in run(img.crop((x0, y0, x0 + tw, y0 + th))):
                    preds.append((p, s, [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]))
        if not preds:
            return preds
        boxes = torch.tensor([b for _, _, b in preds])
        scores = torch.tensor([s if s is not None else 1.0 for _, s, _ in preds])
        names = sorted({p for p, _, _ in preds})
        keep = batched_nms(boxes, scores, torch.tensor([names.index(p) for p, _, _ in preds]), 0.5)
        return [preds[i] for i in keep.tolist()]
    run_tiled.info = {**getattr(run, "info", {}), "model_calls_per_image": 1 + grid * grid}
    return run_tiled


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, choices=[*YOLOE_W, *HF])
    ap.add_argument("--images", type=Path, required=True, help="text file, one image path per line")
    ap.add_argument("--vocab", nargs="+", default=["hazards_3a", "signals"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=1280, help="YOLOE inference size")
    ap.add_argument("--tiles", type=int, default=0, help="also run an N x N grid of overlapping tiles (0 = full frame only)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (short profiling runs)")
    a = ap.parse_args()
    budget_mb = gpu_budget.apply()
    vocab = load_vocab(a.vocab)
    cls_of = dict(vocab)
    t_load = time.time()
    if a.teacher in YOLOE_W:
        run, version = yoloe_runner(a.teacher, vocab, a.conf, a.imgsz)
    elif a.teacher.startswith("florence"):
        run, version = florence_runner(a.teacher, vocab)
    else:
        run, version = grounding_runner(a.teacher, vocab, a.conf)
    if a.tiles:
        run, version = tiled(run, a.tiles), f"{version} tiles={a.tiles}x{a.tiles}+full"
    load_s = time.time() - t_load
    images = [l.strip() for l in a.images.read_text(encoding="utf-8").splitlines() if l.strip()]
    images = images[:a.limit] if a.limit else images
    t_read = 0.0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    times = []
    with open(a.out, "w", encoding="utf-8") as f:
        for i, path in enumerate(images):
            t0 = time.time()
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            t_read += time.time() - t0
            if i == 0:
                TIMING[0] = False
                run(img)                       # warm-up (CUDA kernels, cudnn autotune) is not timed
                TIMING[0] = True
            torch.cuda.synchronize(); t = time.time()
            preds = run(img)
            torch.cuda.synchronize(); times.append(time.time() - t)
            f.write(json.dumps({"image": path, "teacher": a.teacher, "teacher_version": version, "width": img.width,
                                "height": img.height, "ms": round(times[-1] * 1000, 1),
                                "boxes": [{"cls": cls_of[p], "prompt": p, "score": s, "xyxy": [round(v, 1) for v in b]}
                                          for p, s, b in preds]}) + "\n")
    summary = {"teacher": a.teacher, "teacher_version": version, "images": len(images), "vocab": a.vocab, "conf": a.conf, "tiles": a.tiles,
               "load_s": round(load_s, 1), "mean_ms": round(1000 * sum(times) / len(times), 1),
               "images_per_s": round(len(times) / sum(times), 3), "torch_peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20,
               "vram_budget_mb": budget_mb, **gpu_budget.peaks(),
               "stage_ms_per_image": {"jpeg_decode": round(1000 * t_read / len(images), 1),
                                      **{k: round(1000 * v / len(times), 1) for k, v in STAGES.items()}},
               "model_input_shapes": sorted(INPUT_SHAPES)[:8], "torch_threads": torch.get_num_threads(),
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, **getattr(run, "info", {})}
    a.out.with_name("summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(main())
