"""Box and confidence agreement of a variant run with a reference run of the same teacher on the same images.

  python -I scripts/agreement.py --ref runs/llmdet_opt/ref/preds.jsonl --runs runs/llmdet_opt/*/preds.jsonl [--min-score 0.2]

Per image, reference boxes with score >= --min-score (the range thresholds actually use) are matched greedily, by
descending score, to variant boxes of the same PROMPT with IoU >= 0.5 and any score >= 0.05 (the stored floor).
  kept           share of reference boxes found again
  iou_mean       mean IoU of the matched pairs (1.0 = identical boxes)
  dscore_mean / dscore_p95 / dscore_max   absolute confidence change of the matched pairs
  new            variant boxes >= --min-score with no reference box of the same prompt at IoU >= 0.5
  identical      matched pairs whose box and score are equal to the stored precision (0.1 px, 1e-6); greedy pairing
                 can swap near-duplicate boxes of one prompt, so images_set_identical (all boxes >= min-score equal) is the exact test
"""
import argparse, json, statistics
from pathlib import Path


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def load(p):
    return {(r := json.loads(l))["image"]: r["boxes"] for l in open(p, encoding="utf-8")}


def compare(ref, var, min_score):
    n_ref = kept = new = ident = 0
    ious, ds = [], []
    for img, rb in ((i, b) for i, b in ref.items() if i in var):     # images run by both
        vb = list(var.get(img, []))
        used = set()
        for r in sorted([b for b in rb if b["score"] >= min_score], key=lambda b: -b["score"]):
            n_ref += 1
            cands = [(iou(r["xyxy"], v["xyxy"]), j) for j, v in enumerate(vb) if j not in used and v["prompt"] == r["prompt"]]
            cands = [c for c in cands if c[0] >= 0.5]
            if cands:
                i, j = max(cands); used.add(j); kept += 1; ious.append(i)
                d = abs(vb[j]["score"] - r["score"]); ds.append(d)
                ident += d < 1e-6 and all(abs(x - y) <= 0.1 for x, y in zip(vb[j]["xyxy"], r["xyxy"]))
        for j, v in enumerate(vb):
            if j not in used and v["score"] >= min_score and not any(
                    b["prompt"] == v["prompt"] and iou(b["xyxy"], v["xyxy"]) >= 0.5 for b in rb):
                new += 1
    q = sorted(ds)
    key = lambda bs: sorted((b["prompt"], tuple(b["xyxy"]), round(b["score"], 4)) for b in bs if b["score"] >= min_score)
    same_img = sum(key(rb) == key(var[i]) for i, rb in ref.items() if i in var)    # exact per-image set equality
    return {"images_set_identical": f"{same_img} / {sum(i in var for i in ref)}","ref_boxes": n_ref, "kept": round(kept / max(1, n_ref), 4), "iou_mean": round(statistics.mean(ious), 4) if ious else None,
            "dscore_mean": round(statistics.mean(ds), 4) if ds else None, "dscore_p95": round(q[int(0.95 * (len(q) - 1))], 4) if q else None,
            "dscore_max": round(max(ds), 4) if ds else None, "new": new, "identical": f"{ident} / {kept}"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--min-score", type=float, default=0.2)
    a = ap.parse_args()
    ref = load(a.ref)
    for r in a.runs:
        if Path(r).resolve() != Path(a.ref).resolve():
            print(json.dumps({"run": Path(r).parent.name, **compare(ref, load(r), a.min_score)}))


if __name__ == "__main__":
    main()
