#!/usr/bin/env python3
"""PR curves, val_wotr subset scores and bollard false-positive breakdown from saved validation predictions.

Reads the `predictions.json` that `val_3a.py` already wrote (conf >= 0.001) for each model on each evaluation set. No
inference is run. Matching is IoU >= 0.5, same class, greedy by confidence (`size_ap.match`), so AP here is AP50.

  python models/hazards/experiments/model3a_pr_analysis.py --eval-root artifacts/hazards/stage_a_eval `
      --categories results/hazards/model3a_expanded_v1/wotr_sequences/val_wotr_categories.csv --out <dir>

**Outputs:**
- `pr_curves.csv` and `pr_curves.png`: bollard thin (`val_other`), bollard stone (`val_wotr_restored`), dog
  (`val_wotr`), stairs (`val_other`).
- `val_wotr_subsets.json`: AP50 per class on the val_wotr images grouped by their WOTR relation to training data.
- `bollard_fp.json`: unmatched bollard detections at conf >= 0.25, split by shape, and whether E7 also predicted a
  bollard there.
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np
from ultralytics.utils.metrics import ap_per_class, box_iou
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.obstacles.size_ap import load_ground_truth, load_predictions, match  # noqa: E402

MODELS = {"E7": "E7", "A1": "stage_c_a1_ema_e20", "B2": "stage_c_b2_ema_e20"}
NAMES = ["person", "two_wheeler", "vehicle", "dog", "pole", "bollard", "cone_barrel", "barrier", "stairs", "trash_bin", "fire_hydrant", "tree"]
CURVES = {"bollard_thin": ("val_other", 5), "bollard_stone": ("val_wotr_restored", 5), "dog": ("val_wotr", 3), "stairs": ("val_other", 8)}


def images_of(root, s, tag):
    import yaml
    d = yaml.safe_load((root / s / tag / "data.yaml").read_text(encoding="utf-8"))
    return [Path(x) for x in Path(d["val"]).read_text(encoding="utf-8").split()]


def pr(P, G, c):
    """Precision and recall over descending confidence for class c."""
    p = P[P[:, 1] == c]
    p = p[np.argsort(-p[:, 0])]
    tp = np.cumsum(~np.isnan(p[:, 3]))
    n_gt = max(int((G[:, 0] == c).sum()), 1)
    return p[:, 0], tp / np.arange(1, len(p) + 1), tp / n_gt


def ap50(P, G, keep_c):
    tp = ~np.isnan(P[:, 3:4])
    out = {}
    if len(G):
        res = ap_per_class(tp, P[:, 0], P[:, 1], G[:, 0])
        out = {NAMES[int(c)]: round(float(a), 4) for c, a in zip(res[6], res[5][:, 0]) if int(c) in keep_c}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--categories", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = {}
    def matched(s, tag, subset=None):
        if (s, tag) not in cache:
            imgs = images_of(a.eval_root, s, tag)
            cache[(s, tag)] = (load_ground_truth(imgs), load_predictions(a.eval_root / s / tag / "val" / "predictions.json"))
        gt, preds = cache[(s, tag)]
        if subset is not None:
            gt = {k: v for k, v in gt.items() if k in subset}
        return match(gt, preds, 640)
    # PR curves
    rows, curves = [], {}
    for name, (s, c) in CURVES.items():
        for m, tag in MODELS.items():
            P, G = matched(s, tag)
            conf, prec, rec = pr(P, G, c)
            curves[(name, m)] = (conf, prec, rec)
            for k in range(0, len(conf), max(len(conf) // 200, 1)):
                rows.append([name, m, round(float(conf[k]), 4), round(float(prec[k]), 4), round(float(rec[k]), 4)])
    with open(a.out / "pr_curves.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["curve", "model", "conf", "precision", "recall"], *rows])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, name in zip(axes, CURVES):
        for m, col in zip(MODELS, ("#555555", "#1f77b4", "#d62728")):
            conf, prec, rec = curves[(name, m)]
            ax.plot(rec, prec, color=col, label=m)
            for t, mk in ((0.25, "o"), (0.35, "s")):
                k = np.searchsorted(-conf, -t, side="right") - 1
                if k >= 0:
                    ax.plot(rec[k], prec[k], mk, color=col)
        ax.set(title=f"{name} ({CURVES[name][0]})", xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.3)
    axes[0].legend(title="circle conf 0.25, square 0.35")
    fig.tight_layout()
    fig.savefig(a.out / "pr_curves.png", dpi=110)
    # val_wotr subsets by WOTR relation to training data
    cats = {}
    for r in csv.DictReader(open(a.categories)):
        cats.setdefault(r["category"], set()).add("guidecane__images__val__" + Path(r["guidecaneod_image"]).stem)
    wotr_classes = {0, 1, 2, 3, 4, 6, 9, 10, 11}
    subsets = {}
    for cat, stems in cats.items():
        for m, tag in MODELS.items():
            P, G = matched("val_wotr", tag, stems)
            per = ap50(P, G, wotr_classes)
            subsets.setdefault(cat, {"images": len(stems)})[m] = {"mean_AP50": round(float(np.mean(list(per.values()))), 4), "per_class": per}
    (a.out / "val_wotr_subsets.json").write_text(json.dumps(subsets, indent=1))
    # Bollard false positives at conf >= 0.25 (unmatched), by shape, and whether E7 predicted a bollard there
    fp = {}
    for s in ("val_other", "val_wotr_restored"):
        _, e7_preds = cache[(s, "E7")]
        gt, _ = cache[(s, MODELS["B2"])]
        for m, tag in MODELS.items():
            preds = cache[(s, tag)][1]
            n = {"thin": 0, "stocky": 0, "also_e7_bollard": 0, "tp": 0, "images_with_fp": 0}
            for stem, g in gt.items():
                p = preds.get(stem, np.zeros((0, 6)))
                p = p[(p[:, 5] == 5) & (p[:, 4] >= 0.25)]
                gb = g["xyxy"][g["cls"] == 5]
                iou = box_iou(torch.tensor(p[:, :4]), torch.tensor(gb)).numpy() if len(p) and len(gb) else np.zeros((len(p), len(gb)))
                taken, any_fp = set(), False
                e7 = e7_preds.get(stem, np.zeros((0, 6)))
                e7 = e7[(e7[:, 5] == 5) & (e7[:, 4] >= 0.25)]
                for i in np.argsort(-p[:, 4]):
                    j = next((j for j in np.argsort(-iou[i]) if iou[i, j] >= 0.5 and j not in taken), None) if len(gb) else None
                    if j is not None:
                        taken.add(j); n["tp"] += 1
                        continue
                    any_fp = True
                    w, h = p[i, 2] - p[i, 0], p[i, 3] - p[i, 1]
                    n["thin" if h >= 2 * w else "stocky"] += 1
                    if len(e7) and box_iou(torch.tensor(p[i:i + 1, :4]), torch.tensor(e7[:, :4])).max() >= 0.5:
                        n["also_e7_bollard"] += 1
                n["images_with_fp"] += any_fp
            fp.setdefault(s, {})[m] = n
    (a.out / "bollard_fp.json").write_text(json.dumps(fp, indent=1))
    print(json.dumps({"subsets": {k: {m: v[m]["mean_AP50"] for m in MODELS} | {"images": v["images"]} for k, v in subsets.items()},
                      "bollard_fp": fp}, indent=1))


if __name__ == "__main__":
    main()
