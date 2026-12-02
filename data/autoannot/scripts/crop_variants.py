"""Crop-variant comparison for the signal-state classifier (reports/CROP_VARIANTS_REGISTRATION.md). PUBLIC images only
(traffic_signals/yolo_v1 train + test). The frozen classifier v1 (classify_signals.py) is imported, never changed;
variant A reproduces it exactly, B-E are experimental and reported separately.

  python -I scripts/crop_variants.py build                         -> runs/cropvar/gt_boxes.jsonl, images.txt
  (LLMDet-large on runs/cropvar/images.txt -> runs/cropvar/det/preds.jsonl, guarded)
  python -I scripts/crop_variants.py build-det                     -> runs/cropvar/det_boxes.jsonl
  python -I scripts/crop_variants.py classify --variant A --boxes runs/cropvar/gt_boxes.jsonl --out <states.jsonl>  (GPU)
  python -I scripts/crop_variants.py report                        -> runs/cropvar/report.json
"""
import argparse, collections, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs" / "cropvar"
import site_paths  # noqa: E402
IMG = site_paths.path("prepared_root") / "traffic_signals" / "yolo_v1" / "images"
ST = {"ped_go": "walk", "ped_stop": "dont_walk", "ped_countdown": "countdown", "ped_unknown": "unreadable"}
ABSTAIN = {"dark", "unreadable", "unparsed"}
VARIANTS = "ABCDE"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def ctx(b, pad=0.35):
    m = max(b[2] - b[0], b[3] - b[1]) * pad
    return [b[0] - m, b[1] - m, b[2] + m, b[3] + m]


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def gt_images():
    from build_proxy import read_gt, NSIG
    for split in ("train", "test"):
        for p in sorted((IMG / split).glob("*.jpg")):
            g = read_gt(p, NSIG); g["split"] = split; g["source"] = p.name.split("__")[0]
            yield g


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, imgs = [], []
    for g in gt_images():
        imgs.append(g["image"])
        for b in g["boxes"]:
            st = ST.get(b["cls"], "vehicle_signal")
            nb = [ST.get(o["cls"], "vehicle_signal") for o in g["boxes"] if o is not b and inter(ctx(b["xyxy"]), o["xyxy"]) > 0]
            tag = ("isolated" if not nb else "walk-target-w-neighbour" if st == "walk" else
                   "walk-neighbour" if "walk" in nb else "other-neighbour")
            rows.append({"image": g["image"], "xyxy": b["xyxy"], "gt_cls": b["cls"], "gt_state": st, "tag": tag,
                         "split": g["split"], "source": g["source"]})
    rng = random.Random(453)
    iso = [r for r in rows if r["tag"] == "isolated"]; rng.shuffle(iso)
    keep = [r for r in rows if r["tag"] != "isolated"] + iso[:300]
    with open(OUT / "gt_boxes.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in keep)
    (OUT / "images.txt").write_text("".join(i + "\n" for i in imgs))
    print(len(keep), "GT boxes", dict(collections.Counter(r["tag"] for r in keep)), len(imgs), "images")


def cmd_build_det(a):
    from multirate_eval import nms
    gt = {g["image"]: g for g in gt_images()}
    rows = []
    for r in map(json.loads, open(OUT / "det" / "preds.jsonl")):
        g = gt[r["image"]]; ped = [b for b in g["boxes"] if b["cls"].startswith("ped_")]
        for d in nms([b for b in r["boxes"] if b["cls"] == "ped_signal" and (b["score"] or 1) >= 0.22]):
            best = max(ped, key=lambda b: iou(d["xyxy"], b["xyxy"]), default=None)
            v = iou(d["xyxy"], best["xyxy"]) if best else 0
            walks = [b for b in ped if b["cls"] == "ped_go"]
            if v >= 0.5:
                tag, st = "on_gt", ST[best["cls"]]
            elif any(0.1 <= iou(d["xyxy"], b["xyxy"]) for b in walks):
                tag, st = "loose_on_walk", "walk"
            elif v < 0.1 and any(inter(ctx(d["xyxy"]), b["xyxy"]) > 0 for b in walks):
                tag, st = "fp_near_walk", "not_signal"
            elif v < 0.1:
                tag, st = "fp_other", "not_signal"
            else:
                tag, st = "loose_other", ST[best["cls"]]
            rows.append({"image": r["image"], "xyxy": [round(x, 1) for x in d["xyxy"]], "det_score": d["score"], "tag": tag,
                         "gt_state": st, "source": g["source"], "split": g["split"]})
    rng = random.Random(453)                     # stratified random sample (registration amendment 1)
    quota = {"fp_near_walk": 250, "loose_on_walk": 150, "on_gt": 100, "fp_other": 100}
    keep = []
    for tag, k in quota.items():
        pool = [r for r in rows if r["tag"] == tag]; rng.shuffle(pool); keep += pool[:k]
    with open(OUT / "det_boxes.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in keep)
    print(len(rows), "detected boxes", dict(collections.Counter(r["tag"] for r in rows)), "->", len(keep), "kept",
          dict(collections.Counter(r["tag"] for r in keep)))


def make_input(variant, img, xyxy):
    """(crop image, prompt) for one variant. A is exactly the frozen v1 crop and prompt."""
    from PIL import ImageDraw, ImageEnhance
    from classify_signals import ATTR_PROMPT, crop
    x1, y1, x2, y2 = xyxy
    if variant == "A":
        return crop(img, xyxy), ATTR_PROMPT
    if variant == "B":
        return crop(img, xyxy, pad=0.15), ATTR_PROMPT
    if variant == "C":
        return crop(img, xyxy, pad=0.0), ATTR_PROMPT
    if variant == "D":
        im = img.copy(); lw = max(2, round(0.04 * max(x2 - x1, y2 - y1)))
        ImageDraw.Draw(im).rectangle([x1 - lw, y1 - lw, x2 + lw - 1, y2 + lw - 1], outline=(255, 0, 255), width=lw)
        first, rest = ATTR_PROMPT.split("\n", 1)
        return crop(im, xyxy), "Look at the traffic signal inside the magenta box in this image. " + first.split(". ", 1)[1] + "\n" + rest
    if variant == "E":
        dim = ImageEnhance.Brightness(img).enhance(0.35)
        dim.paste(img.crop((round(x1), round(y1), round(x2), round(y2))), (round(x1), round(y1)))
        return crop(dim, xyxy), ATTR_PROMPT
    raise ValueError(variant)


def cmd_classify(a):
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import check_frozen, gpu_budget
    from classify_signals import attr_state
    bad, cfg = check_frozen.check()
    assert not bad, f"frozen classifier changed: {bad}"
    repo, rev = cfg["model"].split("@")
    gpu_budget.apply()
    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16).to("cuda").eval()
    rows = [json.loads(l) for l in open(a.boxes)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["image"], tuple(d["xyxy"])) for d in map(json.loads, open(a.out))} if a.out.exists() else set()
    cache, times = {}, []
    with open(a.out, "a") as f:
        for r in rows:
            if (r["image"], tuple(r["xyxy"])) in done:
                continue
            if r["image"] not in cache:
                cache = {r["image"]: ImageOps.exif_transpose(Image.open(r["image"])).convert("RGB")}
            im, prompt = make_input(a.variant, cache[r["image"]], r["xyxy"])
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
            t = time.time()
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=8, do_sample=False)
            times.append(time.time() - t)
            ans = proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            f.write(json.dumps({**r, "variant": a.variant, "answer": ans, "state": attr_state(ans)}) + "\n")
    print(json.dumps({"variant": a.variant, "boxes": len(rows), "new": len(times), "mean_ms": round(1000 * sum(times) / max(1, len(times)), 1),
                      **gpu_budget.peaks()}))


def metrics(rows):
    n = len(rows)
    walk = [r for r in rows if r["gt_state"] == "walk"]
    notw = [r for r in rows if r["gt_state"] != "walk"]
    dw = [r for r in rows if r["gt_state"] == "dont_walk"]
    readable = [r for r in rows if r["gt_state"] in ("walk", "dont_walk", "vehicle_signal")]
    com = [r for r in readable if r["state"] not in ABSTAIN]
    frac = lambda k, m: f"{k}/{m}" + (f" ({k / m:.1%})" if m else "")
    return {"n": n,
            "false_walk": frac(sum(r["state"] == "walk" for r in notw), len(notw)),
            "dont_walk_as_walk": frac(sum(r["state"] == "walk" for r in dw), len(dw)),
            "walk_recall": frac(sum(r["state"] == "walk" for r in walk), len(walk)),
            "readable_acc_committed": frac(sum(r["state"] == r["gt_state"] for r in com), len(com)),
            "abstain": frac(sum(r["state"] in ABSTAIN for r in rows), n),
            "dark_on_unlit": frac(sum(r["state"] == "dark" for r in rows if r["gt_state"] == "unreadable"),
                                  sum(r["gt_state"] == "unreadable" for r in rows))}


def cmd_report(a):
    rep = {}
    for kind in ("gt", "det"):
        for v in VARIANTS:
            p = OUT / f"{kind}_{v}.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(l) for l in open(p)]
            for grp in ("all", "roboflow_pedlight", "tlony"):
                sub = rows if grp == "all" else [r for r in rows if r["source"] == grp]
                by = collections.defaultdict(list)
                for r in sub:
                    by[r["tag"]].append(r)
                rep.setdefault(kind, {}).setdefault(grp, {})[v] = {"all": metrics(sub), **{t: metrics(x) for t, x in sorted(by.items())}}
    # pairwise flips vs A on the confusion cases (same boxes)
    flips = {}
    for kind, tag in (("gt", "walk-neighbour"), ("det", "fp_near_walk")):
        pa = OUT / f"{kind}_A.jsonl"
        if not pa.exists():
            continue
        A = {(r["image"], tuple(r["xyxy"])): r["state"] for r in map(json.loads, open(pa)) if r["tag"] == tag}
        for v in VARIANTS[1:]:
            p = OUT / f"{kind}_{v}.jsonl"
            if p.exists():
                V = {(r["image"], tuple(r["xyxy"])): r["state"] for r in map(json.loads, open(p)) if r["tag"] == tag}
                k = set(A) & set(V)
                flips[f"{kind}:{tag}:{v}"] = {"walk_in_A_not_in_variant": sum(A[x] == "walk" and V[x] != "walk" for x in k),
                                              "walk_in_variant_not_in_A": sum(V[x] == "walk" and A[x] != "walk" for x in k), "n": len(k)}
    rep["flips_vs_A"] = flips
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1)[:6000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build"); sp.add_parser("build-det"); sp.add_parser("report")
    c = sp.add_parser("classify"); c.add_argument("--variant", choices=list(VARIANTS), required=True)
    c.add_argument("--boxes", type=Path, required=True); c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"build": cmd_build, "build-det": cmd_build_det, "classify": cmd_classify, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
