#!/usr/bin/env python3
"""Private review set for B2's unmatched bollard detections at conf >= 0.25 (saved validation predictions only).

**Question:** is B2's lower bollard precision real false positives, missing annotations, or both?

**Strata** (seed 453, at most `--n` each):
- `stone_stocky` / `stone_thin`: B2 detections on `val_wotr_restored` (stone bollards labelled, thin posts not)
  matching no bollard label, split by box shape (thin: height >= 2 x width).
- `thin_set`: B2 detections on `val_other` (bollards labelled exhaustively) matching no label and absent from E7.

**What it writes:**
- **Crops:** for each sampled box, a crop with context, the box drawn and the labelled bollards dimmed, under a private
  folder outside git (`--out`, e.g. `<data root>/derived/model3a_review/bollard_fp_v1`).
- **`review.csv`:** to fill in by a person. Verdicts: stone_bollard_unlabelled, thin_post_unlabelled, other_object,
  duplicate_or_partial, unsure.
- **Privacy:** nothing is uploaded or committed.

  python models/hazards/experiments/model3a_bollard_review.py --eval-root artifacts/hazards/stage_a_eval --out <private dir>
"""
import argparse, csv, random, sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import box_iou

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.obstacles.size_ap import load_ground_truth, load_predictions  # noqa: E402
from models.hazards.experiments.model3a_pr_analysis import images_of  # noqa: E402

BOLLARD = 5


def unmatched(gt, preds, other=None):
    """B2 bollard boxes at conf >= 0.25 with no bollard label at IoU >= 0.5 (and, if given, no `other` box there)."""
    out = []
    for stem, g in gt.items():
        p = preds.get(stem, np.zeros((0, 6)))
        p = p[(p[:, 5] == BOLLARD) & (p[:, 4] >= 0.25)]
        if not len(p):
            continue
        gb = g["xyxy"][g["cls"] == BOLLARD]
        iou = box_iou(torch.tensor(p[:, :4]), torch.tensor(gb)).numpy() if len(gb) else np.zeros((len(p), 0))
        o = other.get(stem, np.zeros((0, 6))) if other is not None else np.zeros((0, 6))
        o = o[(o[:, 5] == BOLLARD) & (o[:, 4] >= 0.25)]
        for i in range(len(p)):
            if iou.shape[1] and iou[i].max() >= 0.5:
                continue
            if len(o) and box_iou(torch.tensor(p[i:i + 1, :4]), torch.tensor(o[:, :4])).max() >= 0.5:
                continue
            out.append((stem, p[i, :5], gb))
    return out


def crop(image_path, box, labels, out_path):
    im = cv2.imread(str(image_path))
    for b in labels:
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (160, 160, 160), 1)
    x1, y1, x2, y2 = map(int, box[:4])
    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 2)
    w, h = x2 - x1, y2 - y1
    pad = max(w, h, 64)
    H, W = im.shape[:2]
    c = im[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
    cv2.imwrite(str(out_path), c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if (REPO_ROOT.resolve() in a.out.resolve().parents) and "artifacts" not in a.out.parts:
        sys.exit("refused: the review crops must be written outside git")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(453)
    strata = {}
    for s in ("val_wotr_restored", "val_other"):
        imgs = images_of(a.eval_root, s, "stage_c_b2_ema_e20")
        paths = {p.stem: p for p in imgs}
        gt = load_ground_truth(imgs)
        b2 = load_predictions(a.eval_root / s / "stage_c_b2_ema_e20" / "val" / "predictions.json")
        if s == "val_wotr_restored":
            fps = unmatched(gt, b2)
            for name, keep in (("stone_stocky", lambda b: b[3] - b[1] < 2 * (b[2] - b[0])), ("stone_thin", lambda b: b[3] - b[1] >= 2 * (b[2] - b[0]))):
                strata[name] = [(paths[st], b, gb) for st, b, gb in fps if keep(b)]
        else:
            e7 = load_predictions(a.eval_root / s / "E7" / "val" / "predictions.json")
            strata["thin_set"] = [(paths[st], b, gb) for st, b, gb in unmatched(gt, b2, e7)]
    with open(a.out / "review.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["crop", "stratum", "stratum_total", "image", "conf", "x1", "y1", "x2", "y2", "verdict", "note"])
        for name, items in strata.items():
            for k, (img, b, gb) in enumerate(rng.sample(items, min(a.n, len(items)))):
                f = f"{name}_{k:02d}.jpg"
                crop(img, b, gb, a.out / f)
                w.writerow([f, name, len(items), img.name, round(float(b[4]), 3), *(round(float(v)) for v in b[:4]), "", ""])
    print({k: len(v) for k, v in strata.items()}, "->", a.out)


if __name__ == "__main__":
    main()
