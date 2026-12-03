"""EXPERIMENTAL v2 candidate D of the signal-state classifier: the frozen v1 crop with a magenta box drawn round the
target, and the v1 prompt with its first sentence pointing at the box. It is NOT the default and NOT validated on
private recordings or on flashing pedestrian signals. Configuration, benchmark results and acceptance criteria are in
configs/signal_classifier_candidate_v2D.json; the benchmark is reports/CROP_VARIANTS.md (variant D).

  python -I scripts/signal_classifier_v2d.py --boxes <jsonl> --out <jsonl>      (normally via lola_signals.py --classifier v2d-candidate)
  python -I scripts/signal_classifier_v2d.py --check                             hash check only

Same model, revision, decoding (greedy, 8 new tokens, bf16, batch 1), state mapping (v1 attr_state) and crop (v1 crop,
pad 0.35) as v1; only the image (magenta rectangle) and the prompt's first sentence differ. The v1 code is imported,
never changed, and its frozen hashes are checked before the candidate's own hashes.
"""
import argparse, ast, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CFG = ROOT / "configs" / "signal_classifier_candidate_v2D.json"
NAME = "signal_classifier_candidate_v2D"


def d_prompt():
    from classify_signals import ATTR_PROMPT
    first, rest = ATTR_PROMPT.split("\n", 1)
    return "Look at the traffic signal inside the magenta box in this image. " + first.split(". ", 1)[1] + "\n" + rest


def d_input(img, xyxy):
    """(crop, prompt) of candidate D; identical to crop_variants.make_input("D", ...)."""
    from PIL import ImageDraw
    from classify_signals import crop
    x1, y1, x2, y2 = xyxy
    im = img.copy(); lw = max(2, round(0.04 * max(x2 - x1, y2 - y1)))
    ImageDraw.Draw(im).rectangle([x1 - lw, y1 - lw, x2 + lw - 1, y2 + lw - 1], outline=(255, 0, 255), width=lw)
    return crop(im, xyxy), d_prompt()


def sources():
    src = Path(__file__).read_text(encoding="utf-8")
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body
            if isinstance(n, ast.FunctionDef) and n.name in ("d_prompt", "d_input")}


def check():
    """[] if v1 is still frozen and candidate D's code and prompt match its registered hashes, else the mismatches."""
    import check_frozen
    bad, _ = check_frozen.check()
    if bad:
        return [f"v1:{b}" for b in bad]
    cfg = json.loads(CFG.read_text(encoding="utf-8"))["hashes"]
    got = {f"{k}_sha256": hashlib.sha256(v.encode()).hexdigest() for k, v in sources().items()}
    got["prompt_text_sha256"] = hashlib.sha256(d_prompt().encode()).hexdigest()
    return [k for k, v in got.items() if cfg.get(k) != v]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = check()
    if a.check or bad:
        print("OK", NAME) if not bad else print("MISMATCH", bad)
        sys.exit(1 if bad else 0)
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import gpu_budget, model_pins
    from classify_signals import attr_state
    model_id = json.loads(CFG.read_text(encoding="utf-8"))["configuration"]["model"]
    budget_mb = gpu_budget.apply()
    proc = AutoProcessor.from_pretrained(model_id, revision=model_pins.rev(model_id))
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, revision=model_pins.rev(model_id)).to("cuda").eval()
    rows = [json.loads(l) for l in open(a.boxes, encoding="utf-8")]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["image"], tuple(d["xyxy"])) for d in map(json.loads, open(a.out, encoding="utf-8"))} if a.out.exists() else set()
    cache, times = {}, []
    with open(a.out, "a", encoding="utf-8") as f:      # resumable: crops already classified are skipped
        for r in rows:
            if (r["image"], tuple(r["xyxy"])) in done:
                continue
            if r["image"] not in cache:
                cache = {r["image"]: ImageOps.exif_transpose(Image.open(r["image"])).convert("RGB")}
            im, prompt = d_input(cache[r["image"]], r["xyxy"])
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
            t = time.time()
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=8, do_sample=False)
            times.append(time.time() - t)
            ans = proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            f.write(json.dumps({**r, "state": attr_state(ans), "cls_prompt": "v2D_candidate", "answer": ans, "vlm": model_id,
                                "classifier": NAME}) + "\n")
    s = {"classifier": NAME, "crops": len(rows), "new": len(times), "mean_ms": round(1000 * sum(times) / max(1, len(times)), 1),
         "vram_budget_mb": budget_mb, **gpu_budget.peaks(), "vlm": model_id}
    a.out.with_suffix(".summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
