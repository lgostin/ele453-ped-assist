"""External point-level evaluation of Model 3B on ProjectSidewalk crops (never used for training).

    python models/hazards/ground/eval_sidewalk.py --weights artifacts/runs/hazards/3b_surface_damage_v1/weights/best.pt
    python models/hazards/ground/eval_sidewalk.py --weights ... --split test     # held out until 3B is selected

Each CSV row marks one surface problem with one point (x, y) and multi-label tags. Byte-identical crops are
predicted once and each of their rows is scored. A row is hit when its point lies inside a detection with
conf >= --conf. Point-hit recall is reported overall and per tag. Labels are not exhaustive (other problems
in a crop are often unlabelled), so precision cannot be measured. Instead, the mean fraction of the image
covered by detections is reported: a random point would be hit with that probability, so recall well above
it means the detections are placed on the problems, not just large.
The development split is the official train split minus crops byte-identical to a test crop.
Street View imagery: keep outputs numeric; never save these images to the repository.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.common import REPORTS_DIR, abs_from_rel, load_registry  # noqa: E402
from models.hazards.ground.eval_3b import predict_batches  # noqa: E402

FOCUS_TAGS = ["height-difference", "uneven-slanted", "very-broken", "cracks", "bumpy"]


def load_rows(split: str) -> pd.DataFrame:
    s = pd.read_csv(REPORTS_DIR / "audit_ground" / "samples.csv", low_memory=False)
    s = s[(s["dataset"] == "project_sidewalk") & s["readable"].astype(bool)]
    if split == "train":
        s = s[(s["split_official"] == "train") & ~s["sha256"].isin(s.loc[s["split_official"] == "test", "sha256"])]
    else:
        s = s[s["split_official"] == "test"]
    a = [json.loads(x) for x in s["attrs"]]
    return s.assign(x=[d["x"] for d in a], y=[d["y"] for d in a], tags=[d.get("tags", []) for d in a])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "runs" / "hazards" / "eval_3b")
    a = ap.parse_args()

    from ultralytics import YOLO  # imported after arg parsing so --help works without it

    rows = load_rows(a.split)
    images = rows.drop_duplicates("sha256")
    reg = load_registry()
    paths = [str(abs_from_rel(p, reg)) for p in images["image_rel"]]
    boxes, cover = {}, {}
    for sha, r in zip(images["sha256"], predict_batches(YOLO(str(a.weights)), paths, imgsz=a.imgsz, conf=a.conf,
                                                         device=a.device)):
        b = r.boxes.xyxyn.cpu().numpy()
        boxes[sha] = b
        grid = np.zeros((96, 144), bool)    # coarse raster of the 3:2 crop for the covered fraction
        for x1, y1, x2, y2 in b:
            grid[int(y1 * 96):int(np.ceil(y2 * 96)), int(x1 * 144):int(np.ceil(x2 * 144))] = True
        cover[sha] = grid.mean()
    rows["hit"] = [bool(((b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3])).any())
                   for b, x, y in zip(rows["sha256"].map(boxes), rows["x"], rows["y"])]
    per_tag = rows.explode("tags").groupby("tags")["hit"].agg(["size", "mean"])
    res = {"split": a.split, "weights": a.weights.name, "imgsz": a.imgsz, "conf": a.conf,
           "rows": len(rows), "distinct_images": len(images),
           "point_hit_recall": round(float(rows["hit"].mean()), 4),
           "mean_image_fraction_covered": round(float(np.mean(list(cover.values()))), 4),
           "images_with_any_detection": round(float(np.mean([len(b) > 0 for b in boxes.values()])), 4),
           "detections_per_image": round(float(np.mean([len(b) for b in boxes.values()])), 3),
           "point_hit_recall_by_tag": {t: {"rows": int(per_tag.loc[t, "size"]), "recall": round(float(per_tag.loc[t, "mean"]), 4)}
                                       for t in per_tag.index if t in FOCUS_TAGS or per_tag.loc[t, "size"] >= 200}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"sidewalk_{a.split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
