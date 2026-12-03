"""Throughput variant of classify_signals.py: several crops per generate() call (left-padded batch). The prompt,
state mapping and crop are IMPORTED from classify_signals.py (the frozen v1 code, hash-checked at start), so only
batching differs. Padding can change numerics, so states are compared with the batch-1 run, not assumed equal.
Not used for the registered Chipotle evaluation (that stays batch 1).

  python -I scripts/classify_batched.py --boxes <jsonl> --out <jsonl> [--model ...] [--batch 8] [--limit N]
"""
import argparse, json, sys, time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_budget  # noqa: E402
import check_frozen  # noqa: E402
from classify_signals import ATTR_PROMPT, attr_state, crop  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    bad, _ = check_frozen.check()
    assert not bad, f"frozen classifier code changed: {bad}"
    budget_mb = gpu_budget.apply()
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"                   # decoder-only generation needs left padding
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    rows = [json.loads(l) for l in open(a.boxes, encoding="utf-8")]
    rows = rows[:a.limit] if a.limit else rows
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cache, pre_t, gen_t = {}, 0.0, 0.0
    # Untimed warm-up at the batch size (kernel selection), on the first crop repeated; nothing is written
    im0 = ImageOps.exif_transpose(Image.open(rows[0]["image"])).convert("RGB")
    w = [[{"role": "user", "content": [{"type": "image", "image": crop(im0, rows[0]["xyxy"])}, {"type": "text", "text": ATTR_PROMPT}]}]] * a.batch
    with torch.inference_mode():
        model.generate(**proc.apply_chat_template(w, tokenize=True, add_generation_prompt=True, return_dict=True, padding=True,
                                                  return_tensors="pt").to("cuda"), max_new_tokens=8, do_sample=False)
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            t0 = time.time()
            msgs = []
            for r in chunk:
                if r["image"] not in cache:
                    cache = {r["image"]: ImageOps.exif_transpose(Image.open(r["image"])).convert("RGB")}
                msgs.append([{"role": "user", "content": [{"type": "image", "image": crop(cache[r["image"]], r["xyxy"])},
                                                          {"type": "text", "text": ATTR_PROMPT}]}])
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           padding=True, return_tensors="pt").to("cuda")
            torch.cuda.synchronize(); t1 = time.time(); pre_t += t1 - t0
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=8, do_sample=False)
            torch.cuda.synchronize(); gen_t += time.time() - t1
            for r, ans in zip(chunk, proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)):
                ans = ans.strip()
                f.write(json.dumps({**r, "state": attr_state(ans), "cls_prompt": "attributes", "answer": ans, "vlm": a.model,
                                    "batch": a.batch}) + "\n")
    n = len(rows)
    s = {"crops": n, "batch": a.batch, "mean_ms_per_crop": round(1000 * (pre_t + gen_t) / n, 1),
         "stage_ms_per_crop": {"pre": round(1000 * pre_t / n, 1), "generate": round(1000 * gen_t / n, 1)},
         "crops_per_s": round(n / (pre_t + gen_t), 2), "vram_budget_mb": budget_mb, **gpu_budget.peaks(), "vlm": a.model}
    a.out.with_suffix(".summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
