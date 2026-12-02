"""Bounded LLMDet inference-efficiency variants (2026-12-02 authorisation). The reference is teachers.py's configuration:
fp32, four prompt groups, the processor re-run per group, no feature reuse.

  python -I scripts/llmdet_opt.py --images proxy/3a.txt --out runs/llmdet_opt/<name>/preds.jsonl \
      --groups 4 --precision fp32 --reuse none [--repo iSEE-Laboratory/llmdet_large]

--groups     1, 2 or 4: the 30 hazard prompts in that many groups (30 / 15+15 / 8+8+8+6, in vocabulary order). One
             group is 88 tokens with [CLS]/[SEP], below max_text_len 256, so nothing is truncated (checked at start).
             A different grouping changes the text context of every phrase, so its predictions are NOT assumed equal.
--precision  fp32 | tf32 (fp32 weights, TF32 tensor-core matmul/conv) | bf16 (torch.autocast bfloat16; weights fp32)
--reuse      none     the reference: processor(image, text) per group
             pre      the image is resized/normalised ONCE per image and each group's text tokenised ONCE at start;
                      the same tensors are given to the model (identical inputs by construction)
             backbone pre + the Swin image backbone runs once per image and its multi-scale features are reused by
                      every group (exact: the backbone does not see the text; text fusion happens later in the
                      encoder), and each group's BERT text features are cached once
Output format equals teachers.py (preds.jsonl + summary.json with stage timers), so evaluate.py works unchanged.
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_budget  # noqa: E402
import teachers as T  # noqa: E402  (map_label, load_vocab, stage timers, placement check)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default="iSEE-Laboratory/llmdet_large")
    ap.add_argument("--vocab", nargs="+", default=["hazards_3a"])
    ap.add_argument("--groups", type=int, choices=[1, 2, 4], default=4)
    ap.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default="fp32")
    ap.add_argument("--reuse", choices=["none", "pre", "backbone"], default="none")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    budget_mb = gpu_budget.apply()
    from huggingface_hub import HfApi
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = a.precision == "tf32"
    proc = AutoProcessor.from_pretrained(a.repo)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(a.repo).to("cuda").eval()
    vocab = T.load_vocab(a.vocab)
    cls_of = dict(vocab)
    prompts = [p for p, _ in vocab]
    size = math.ceil(len(prompts) / a.groups) if a.groups > 1 else len(prompts)
    if a.groups == 4:
        size = 8                                    # the reference grouping (teachers.py chunk=8)
    groups = [prompts[i:i + size] for i in range(0, len(prompts), size)]
    max_len = model.config.max_text_len
    text = [proc(text=[g], return_tensors="pt").to("cuda") for g in groups]   # tokenised once (reuse pre/backbone)
    tok_lens = [int(t["input_ids"].shape[1]) for t in text]
    assert max(tok_lens) <= max_len, f"group of {max(tok_lens)} tokens would be truncated at {max_len}"
    version = f"{a.repo}@{HfApi().model_info(a.repo).sha[:12]} groups={len(groups)} {a.precision} reuse={a.reuse}"

    cache = {"bb_key": None, "bb": None, "txt": {}}
    if a.reuse == "backbone":
        bb, tb = model.model.backbone, model.model.text_backbone
        bb_fwd, tb_fwd = bb.forward, tb.forward

        def bb_cached(pixel_values, pixel_mask):
            key = (pixel_values.data_ptr(), tuple(pixel_values.shape))
            if cache["bb_key"] != key:
                cache["bb_key"], cache["bb"] = key, bb_fwd(pixel_values, pixel_mask)
            feats, pos = cache["bb"]
            return list(feats), list(pos)           # fresh lists: GroundingDinoModel.forward appends to `pos`
        bb.forward = bb_cached

        def tb_cached(input_ids, *args, **kw):
            key = input_ids.cpu().numpy().tobytes()
            if key not in cache["txt"]:
                cache["txt"][key] = tb_fwd(input_ids, *args, **kw)
            return cache["txt"][key]
        tb.forward = tb_cached

    @torch.inference_mode()
    def run(img):
        out = []
        if a.reuse != "none":
            with T.stage("pre"):
                pix = proc.image_processor(images=img, return_tensors="pt").to("cuda")
            cache["bb_key"] = None                  # new image: the backbone must run again
        for g, txt in zip(groups, text):
            if a.reuse == "none":
                with T.stage("pre"):
                    inp = proc(images=img, text=[g], return_tensors="pt").to("cuda")
            else:
                inp = {**txt, **pix}
            if T.TIMING[0]:
                T.INPUT_SHAPES.add(tuple(inp["pixel_values"].shape))
            with T.stage("forward"):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.precision == "bf16"):
                    raw = model(**inp)
            with T.stage("post"):
                raw.logits, raw.pred_boxes = raw.logits.float(), raw.pred_boxes.float()
                res = proc.post_process_grounded_object_detection(raw, inp["input_ids"], threshold=a.conf, text_threshold=a.conf,
                                                                  target_sizes=[img.size[::-1]], text_labels=[g])[0]
                for b, s, t in zip(res["boxes"], res["scores"], res["text_labels"]):
                    p = T.map_label(t, g)
                    if p:
                        out.append((p, float(s), [float(v) for v in b]))
        return out

    images = [l.strip() for l in a.images.read_text(encoding="utf-8").splitlines() if l.strip()]
    images = images[:a.limit] if a.limit else images
    a.out.parent.mkdir(parents=True, exist_ok=True)
    times = []
    with open(a.out, "w", encoding="utf-8") as f:
        for i, path in enumerate(images):
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            if i == 0:
                T.TIMING[0] = False; run(img); T.TIMING[0] = True
            torch.cuda.synchronize(); t = time.time()
            preds = run(img)
            torch.cuda.synchronize(); times.append(time.time() - t)
            f.write(json.dumps({"image": path, "teacher": "llmdet-large", "teacher_version": version, "width": img.width,
                                "height": img.height, "ms": round(times[-1] * 1000, 1),
                                "boxes": [{"cls": cls_of[p], "prompt": p, "score": s, "xyxy": [round(v, 1) for v in b]}
                                          for p, s, b in preds]}) + "\n")
    s = {"teacher": "llmdet-large", "teacher_version": version, "images": len(images), "groups": len(groups),
         "group_token_lengths": tok_lens, "max_text_len": max_len, "precision": a.precision, "reuse": a.reuse,
         "mean_ms": round(1000 * sum(times) / len(times), 1), "images_per_s": round(len(times) / sum(times), 3),
         "stage_ms_per_image": {k: round(1000 * v / len(times), 1) for k, v in T.STAGES.items()},
         "model_input_shapes": sorted(T.INPUT_SHAPES)[:4], "vram_budget_mb": budget_mb, **gpu_budget.peaks(),
         "placement": T.placement(model)}
    a.out.with_name("summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "placement"}))


if __name__ == "__main__":
    main()
