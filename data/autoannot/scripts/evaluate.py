"""Score teacher predictions against human-labelled boxes (the public proxy sets).

  python -I scripts/evaluate.py --gt proxy/3a_gt.jsonl --runs runs/proxy3a/llmdet-large runs/proxy3a/yoloe-26x \
      [--combine] --out runs/proxy3a/eval.json

Per class: greedy matching by descending score to an unmatched ground-truth box of the same class at IoU >= 0.5.
  AP          all-point interpolated average precision over the score ranking (VOC 2010+ style)
  best_f1     the threshold maximising F1, with its precision / recall
  r_at_p50    highest recall reached while precision >= 0.5 (annotation completeness at a tolerable correction load)
  iou         mean IoU of the true positives at the best-F1 threshold
  small_r     recall of small objects (box long side < 32 px after scaling the image to 640 px wide) at best-F1
  missed      ground-truth boxes no prediction of ANY class covers at IoU >= 0.5 (at best-F1); wrong_cls those covered
              only by another class
--combine adds two derived teachers per pair: union (both teachers' boxes, class-wise NMS 0.6, max score kept) and
agree (only boxes both teachers found at IoU >= 0.5, score = mean). Agreement is not assumed correct: it is scored.
"""
import argparse, itertools, json
from pathlib import Path

import numpy as np


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def load_preds(run):
    out = {}
    for line in open(Path(run) / "preds.jsonl", encoding="utf-8"):
        r = json.loads(line)
        out[r["image"]] = [(b["cls"], 1.0 if b["score"] is None else b["score"], b["xyxy"]) for b in r["boxes"]]
    return out


def nms(boxes, thr=0.6):
    keep = []
    for b in sorted(boxes, key=lambda b: -b[1]):
        if all(k[0] != b[0] or iou(k[2], b[2]) < thr for k in keep):
            keep.append(b)
    return keep


def combine(pa, pb):
    union, agree = {}, {}
    for img in pa.keys() | pb.keys():
        a, b = nms(pa.get(img, [])), nms(pb.get(img, []))
        union[img] = nms(a + b)
        agree[img] = [(c, (s + max(t[1] for t in b if t[0] == c and iou(t[2], x) >= 0.5)) / 2, x)
                      for c, s, x in a if any(t[0] == c and iou(t[2], x) >= 0.5 for t in b)]
    return union, agree


def evaluate(gt, preds, classes):
    res = {}
    for cls in classes:
        scored, n_gt, small_total = [], 0, 0
        for g in gt:
            G = [b["xyxy"] for b in g["boxes"] if b["cls"] == cls]
            n_gt += len(G)
            P = sorted([p for p in nms(preds.get(g["image"], [])) if p[0] == cls], key=lambda p: -p[1])
            used = [False] * len(G)
            for _, s, x in P:
                j = max(range(len(G)), key=lambda j: -1 if used[j] else iou(G[j], x), default=None)
                hit = j is not None and not used[j] and iou(G[j], x) >= 0.5
                if hit:
                    used[j] = True
                scored.append((s, hit, iou(G[j], x) if hit else 0, g["image"]))
        if n_gt == 0:
            continue
        scored.sort(key=lambda t: -t[0])
        tp = np.cumsum([t[1] for t in scored]); fp = np.cumsum([not t[1] for t in scored])
        rec = tp / n_gt if len(scored) else np.array([0.0]); prec = tp / np.maximum(tp + fp, 1) if len(scored) else np.array([0.0])
        mprec = np.maximum.accumulate(prec[::-1])[::-1] if len(scored) else prec
        ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * mprec)) if len(scored) else 0.0
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        k = int(np.argmax(f1)) if len(scored) else 0
        thr = scored[k][0] if scored else 1.0
        ok = prec >= 0.5
        res[cls] = {"n_gt": n_gt, "AP": round(ap, 3), "best_f1": round(float(f1[k]), 3) if scored else 0, "thr": round(thr, 3),
                    "p": round(float(prec[k]), 3) if scored else 0, "r": round(float(rec[k]), 3) if scored else 0,
                    "r_at_p50": round(float(rec[ok].max()), 3) if ok.any() else 0.0,
                    "iou": round(float(np.mean([t[2] for t in scored[:k + 1] if t[1]] or [0])), 3)}
        res[cls].update(coverage(gt, preds, cls, thr))
    return res


def coverage(gt, preds, cls, thr):
    """Missed / wrong-class / small-object recall at one threshold (per class threshold from best F1)."""
    missed = wrong = small = small_hit = 0
    for g in gt:
        P = [p for p in preds.get(g["image"], []) if p[1] >= thr]
        scale = 640 / g["width"]
        for b in (b for b in g["boxes"] if b["cls"] == cls):
            same = any(p[0] == cls and iou(p[2], b["xyxy"]) >= 0.5 for p in P)
            other = [p[0] for p in P if p[0] != cls and iou(p[2], b["xyxy"]) >= 0.5]
            is_small = max(b["xyxy"][2] - b["xyxy"][0], b["xyxy"][3] - b["xyxy"][1]) * scale < 32
            small += is_small; small_hit += is_small and same
            missed += not same and not other; wrong += not same and bool(other)
    return {"missed": missed, "wrong_cls": wrong, "n_small": small, "small_r": round(small_hit / small, 3) if small else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gt = [json.loads(l) for l in open(a.gt)]
    classes = sorted({b["cls"] for g in gt for b in g["boxes"]})
    teachers = {Path(r).name: load_preds(r) for r in a.runs}
    if a.combine:
        for x, y in itertools.combinations(list(teachers), 2):
            teachers[f"{x}+{y}"], teachers[f"{x}&{y}"] = combine(teachers[x], teachers[y])
    out = {}
    for name, preds in teachers.items():
        r = evaluate(gt, preds, classes)
        tot = sum(v["n_gt"] for v in r.values())
        r["_all"] = {"mAP50": round(float(np.mean([v["AP"] for v in r.values()])), 3),
                     "recall_at_p50_weighted": round(sum(v["r_at_p50"] * v["n_gt"] for v in r.values()) / tot, 3),
                     "missed": sum(v["missed"] for v in r.values()), "wrong_cls": sum(v["wrong_cls"] for v in r.values()), "n_gt": tot}
        out[name] = r
        print(f"{name:32s} mAP50 {r['_all']['mAP50']:.3f}  R@P50 {r['_all']['recall_at_p50_weighted']:.3f}  "
              f"missed {r['_all']['missed']}/{tot}  wrong_cls {r['_all']['wrong_cls']}")
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
