#!/usr/bin/env python3
"""Human review of the ROD stairs images that carry per-step boxes (4 or more `stairs` boxes; acquisition handoff).

**Definition:** `docs/datasets/MODEL3_FINETUNE_ANNOTATION.md`. **stairs** is a flight of two or more steps, boxed as one
box around the visible steps. ROD is `present_only`, so only stairs is reviewed: the image flag is `stairs_reviewed`,
not `verified_all_classes`.

**Commands:**
- **`prepare`** copies the images (never links them) into a private review folder. Every existing stairs box becomes
  a `?stairs` proposal.
- **Review,** with the keyboard reviewer and the flag set to `stairs_reviewed`:

      python scripts/guarded_run.py --light --job-mem-gb 3 --log <folder>/review_guard.csv -- `
        python models/hazards/experiments/model3_label_review.py --folder <folder> --flag stairs_reviewed

  - **Merge the boxes:** delete the per-step proposals (`x`), draw one box per flight in labelme (`d`), then `v`.
  - **Keep the boxes:** if they already are whole flights, accept them (Enter), then `v`.
  - **Exclude the image** if it cannot be boxed consistently (`e`).
- **`export`** writes stairs-only YOLO labels for reviewed, non-excluded images, plus `review_accounting.json`: accepted
  and excluded images, and boxes before and after.

  python models/hazards/experiments/model3_rod_stairs_review.py prepare --curated <acquisition>/curated/m3a_targeted_rod --out <folder>
  python models/hazards/experiments/model3_rod_stairs_review.py export --folder <folder> --out <folder>/export
"""
import argparse, json, shutil
from pathlib import Path

import cv2

FLAG, STAIRS = "stairs_reviewed", 8


def prepare(curated, out, min_boxes=4):
    out.mkdir(parents=True, exist_ok=False)
    n, prepared = 0, {}
    for lab in sorted((curated / "labels").glob("*.txt")):
        rows = [r.split() for r in open(lab) if r.strip()]
        if len(rows) < min_boxes:
            continue
        img = next((curated / "images").glob(lab.stem + ".*"))
        dst = out / (lab.stem + img.suffix.lower())
        shutil.copyfile(img, dst)                     # a copy: the curated image is a hard link to ROD
        h, w = cv2.imread(str(dst)).shape[:2]
        shapes = []
        for r in rows:
            assert int(r[0]) == STAIRS, f"{lab.name}: not a stairs box"
            x, y, bw, bh = map(float, r[1:5])
            shapes.append({"label": "?stairs", "points": [[(x - bw / 2) * w, (y - bh / 2) * h], [(x + bw / 2) * w, (y + bh / 2) * h]],
                           "group_id": None, "description": "ROD box", "shape_type": "rectangle", "flags": {}, "mask": None})
        doc = {"version": "5.5.0", "flags": {FLAG: False, "exclude": False}, "shapes": shapes, "imagePath": dst.name,
               "imageData": None, "imageHeight": h, "imageWidth": w}
        dst.with_suffix(".json").write_text(json.dumps(doc, indent=1))
        prepared[dst.stem] = len(rows)
        n += 1
    (out / "prepared.json").write_text(json.dumps(prepared, indent=1))   # original box count per image
    (out / "labels.txt").write_text("stairs\n")
    (out / "flags.txt").write_text(f"{FLAG}\nexclude\n")
    return n


def export(folder, out):
    (out / "labels").mkdir(parents=True, exist_ok=True)
    prepared = json.loads((folder / "prepared.json").read_text())
    acc = {"images": len(prepared), "accepted": [], "excluded": [], "unreviewed": [],
           "boxes_before": sum(prepared.values()), "boxes_after": 0}
    for js in sorted(j for j in folder.glob("*.json") if j.stem in prepared):
        doc = json.loads(js.read_text())
        if doc["flags"].get("exclude"):
            acc["excluded"].append(js.stem)
            continue
        if not doc["flags"].get(FLAG) or any(s["label"].startswith("?") for s in doc["shapes"]):
            acc["unreviewed"].append(js.stem)
            continue
        w, h, lines = doc["imageWidth"], doc["imageHeight"], []
        for s in doc["shapes"]:
            assert s["label"] == "stairs" and s["shape_type"] == "rectangle", f"{js.name}: {s['label']}"
            (xa, ya), (xb, yb) = s["points"]
            x1, x2 = sorted((min(max(xa, 0), w), min(max(xb, 0), w)))
            y1, y2 = sorted((min(max(ya, 0), h), min(max(yb, 0), h)))
            lines.append(f"{STAIRS} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (out / "labels" / f"{js.stem}.txt").write_text("".join(l + "\n" for l in lines))
        acc["accepted"].append(js.stem)
        acc["boxes_after"] += len(lines)
    (out / "review_accounting.json").write_text(json.dumps(acc, indent=1))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in acc.items()})
    return acc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "export"])
    ap.add_argument("--curated", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(prepare(a.curated, a.out), "images prepared") if a.step == "prepare" else export(a.folder, a.out)
