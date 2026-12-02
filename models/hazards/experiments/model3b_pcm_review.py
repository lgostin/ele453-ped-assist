#!/usr/bin/env python3
"""PCM (Rome) human-review sets for Model 3B: copies with PCM's original boxes drawn, and decision CSVs to fill.

**Sets** (fixed seed 453; written to a private folder, never into the dataset):
- **`cracks/`**: 50 of the pothole images whose original `Crack` boxes the curation dropped to background. Crack boxes
  are drawn in red, potholes in green, manholes in blue.
  - **Decision per image:** `ordinary_crack` / `broken_pavement` / `unclear`. Broken pavement counts as damage in our
    ontology; it would be label noise as background.
- **`negatives/`**: 50 of the manhole-only negatives, manhole boxes in blue.
  - **Decision per image:** `clean` / `has_damage` / `unclear`. Any visible pothole or broken pavement disqualifies a
    negative.

  python models/hazards/experiments/model3b_pcm_review.py --acquisition <data root>/datasets/acquisition --out <folder>
"""
import argparse, csv, collections, random
from pathlib import Path

import cv2

COLOURS = {"Crack": (0, 0, 255), "Pothole": (0, 200, 0), "Manhole": (255, 128, 0)}


def boxes_by_uid(objects_csv):
    out = collections.defaultdict(list)
    for r in csv.DictReader(open(objects_csv, encoding="utf-8")):
        out[r["uid"]].append((r["cls"], float(r["cx"]), float(r["cy"]), float(r["w"]), float(r["h"])))
    return out


def draw(src, dst, boxes):
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    for cls, cx, cy, bw, bh in boxes:
        p1, p2 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
        cv2.rectangle(img, p1, p2, COLOURS.get(cls, (200, 200, 200)), 2)
        cv2.putText(img, cls, (p1[0], max(12, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOURS.get(cls, (200, 200, 200)), 1)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])          # a new file; the original is only read


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acquisition", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    boxes = boxes_by_uid(a.acquisition / "audit" / "pcm_rome" / "objects.csv")
    sets = {"cracks": ("m3b_pcm_potholes", lambda u: any(b[0] == "Crack" for b in boxes[u]), "ordinary_crack / broken_pavement / unclear"),
            "negatives": ("m3b_pcm_negatives", lambda u: True, "clean / has_damage / unclear")}
    a.out.mkdir(parents=True, exist_ok=False)
    for name, (cand, keep, choices) in sets.items():
        rows = [r for r in csv.DictReader(open(a.acquisition / "curated" / cand / "manifest.csv", encoding="utf-8")) if keep(r["uid"])]
        pick = sorted(random.Random(453).sample(rows, min(a.n, len(rows))), key=lambda r: r["uid"])
        (a.out / name).mkdir()
        with open(a.out / f"{name}_decisions.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "uid", "original_boxes", f"decision ({choices})", "note"])
            for k, r in enumerate(pick):
                f = f"{k:02d}_{Path(r['original']).stem}.jpg"
                draw(Path(r["original"]), a.out / name / f, boxes[r["uid"]])
                w.writerow([f, r["uid"], ";".join(sorted({b[0] for b in boxes[r["uid"]]})), "", ""])
        print(name, len(pick), "of", len(rows))


if __name__ == "__main__":
    main()
