"""Stage 2 of the Model 2 auto-annotation: classify the displayed state of each detected signal housing on a crop
taken from the ORIGINAL-resolution frame, with a local vision-language model and a closed answer set.

  python -I scripts/classify_signals.py --boxes <jsonl> --out <jsonl> [--model Qwen/Qwen3-VL-4B-Instruct]

--boxes lines: {"image": path, "xyxy": [x1, y1, x2, y2], ...any other keys are passed through}
Output adds {"state": one of STATES, "answer": raw model text, "vlm": model id}. One crop per generate() call; greedy
decoding, at most 4 new tokens. Flashing cannot be seen in one frame: it is derived later from the state sequence.
"""
import argparse, json, time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_budget  # noqa: E402
import model_pins  # noqa: E402

STATES = {"A": "walk", "B": "dont_walk", "C": "countdown", "D": "dark", "E": "vehicle_signal", "F": "unreadable"}
PROMPT = ("This is a crop around a traffic signal seen by a pedestrian in the United States. What does it show?\n"
          "A) pedestrian WALK: a white or white-blue walking person symbol\n"
          "B) DON'T WALK: an orange or red raised hand\n"
          "C) only countdown digits, no symbol lit\n"
          "D) a pedestrian signal that is dark or off\n"
          "E) a vehicle traffic light (red, yellow or green circles or arrows), not a pedestrian signal\n"
          "F) unreadable: too small, blurred, occluded, or not a signal\n"
          "Answer with one letter only.")


# Attribute prompt: the model names what it sees (shape, colour); the code maps it to a state. This avoids asking the
# model to choose "WALK" itself, which the letter prompt over-selected for vehicle lights and dark housings.
ATTR_PROMPT = ("Look at the traffic signal in this image. Which symbol is lit, and in what colour?\n"
               "Shapes: walking_person, raised_hand, circle, arrow, digits, nothing_lit, unclear\n"
               "Colours: white, orange, red, yellow, green, none\n"
               "Answer with exactly two words: <shape> <colour>")


def attr_state(ans):
    w = ans.lower().replace(",", " ").split()
    shape, colour = (w + ["", ""])[:2]
    if shape in ("circle", "arrow"):
        return "vehicle_signal"
    if shape == "walking_person" and colour in ("white", "none", "green"):
        return "walk"                      # US WALK figure is white (lunar white); some cameras render it blue-green
    if shape in ("raised_hand", "walking_person") and colour in ("orange", "red", "yellow"):
        return "dont_walk"                 # a lit orange/red pedestrian symbol is the stop phase, whatever shape is named
    if shape == "digits":
        return "countdown"
    if shape == "nothing_lit":
        return "dark"
    return "unreadable"


def crop(img, xyxy, pad=0.35, min_side=64, max_side=768):
    # Context margin around the housing: the symbol is judged with its housing and surroundings visible
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    m = max(w, h) * pad
    c = img.crop((max(0, x1 - m), max(0, y1 - m), min(img.width, x2 + m), min(img.height, y2 + m)))
    # Tiny crops are upsampled so the vision tokens see something; huge ones are capped (vision tokens grow with area)
    s = max(min_side / max(1, min(c.size)), 1.0) if max(c.size) < max_side else max_side / max(c.size)
    return c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.BICUBIC) if s != 1 else c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--prompt", choices=["letter", "attributes"], default="attributes")
    ap.add_argument("--limit", type=int, default=0, help="only the first N crops (short profiling runs)")
    a = ap.parse_args()
    budget_mb = gpu_budget.apply()
    proc = AutoProcessor.from_pretrained(a.model, revision=model_pins.rev(a.model))
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, revision=model_pins.rev(a.model)).to("cuda").eval()
    rows = [json.loads(l) for l in open(a.boxes, encoding="utf-8")]
    rows = rows[:a.limit] if a.limit else rows
    cache, times, pre_t, post_t, n_tok = {}, [], [], [], []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["image"], tuple(d["xyxy"])) for d in map(json.loads, open(a.out, encoding="utf-8"))} if a.out.exists() else set()
    with open(a.out, "a", encoding="utf-8") as f:      # resumable: crops already classified are skipped
        for r in rows:
            if (r["image"], tuple(r["xyxy"])) in done:
                continue
            t0 = time.time()
            if r["image"] not in cache:
                cache = {r["image"]: ImageOps.exif_transpose(Image.open(r["image"])).convert("RGB")}   # one frame in RAM
            msgs = [{"role": "user", "content": [{"type": "image", "image": crop(cache[r["image"]], r["xyxy"])},
                                                 {"type": "text", "text": PROMPT if a.prompt == "letter" else ATTR_PROMPT}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to("cuda")
            torch.cuda.synchronize(); t = time.time(); pre_t.append(t - t0); n_tok.append(inp["input_ids"].shape[1])
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=4 if a.prompt == "letter" else 8, do_sample=False)
            torch.cuda.synchronize(); times.append(time.time() - t)
            t1 = time.time()
            ans = proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            post_t.append(time.time() - t1)
            f.write(json.dumps({**r, "state": STATES.get(ans[:1].upper(), "unparsed") if a.prompt == "letter" else attr_state(ans), "cls_prompt": a.prompt, "answer": ans, "vlm": a.model}) + "\n")
    s = {"crops": len(rows), "mean_ms": round(1000 * sum(times) / max(1, len(times)), 1),
         "vram_budget_mb": budget_mb, **gpu_budget.peaks(), "vlm": a.model,
         "stage_ms_per_crop": {k: round(1000 * sum(v) / max(1, len(v)), 1) for k, v in (("pre", pre_t), ("generate", times), ("post", post_t))},
         "mean_input_tokens": round(sum(n_tok) / max(1, len(n_tok))), "batch": 1, "precision": "bfloat16",
         "placement": {"non_cuda_tensors": [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device.type != "cuda"][:20],
                       "devices": sorted({str(t.device) for t in model.parameters()}),
                       "hf_device_map": getattr(model, "hf_device_map", None)}}
    a.out.with_suffix(".summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
