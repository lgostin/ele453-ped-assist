"""Validate Model 3A weights on one prepared split, optionally without listed images.

    python models/hazards/obstacles/val_3a.py --weights artifacts/runs/hazards/3a_guidecane_v1/weights/best.pt
    python models/hazards/obstacles/val_3a.py --weights ... --exclude results/hazards/3a_guidecane_v1/guidecane_ptl_overlap.csv
    python models/hazards/obstacles/val_3a.py --weights <unified>.pt --data <data root>/prepared/environment/yolo_v1/data.yaml

--data validates on that data.yaml's `val` list instead (the unified 13-class view lists the same GuideCaneOD val
images; surface_damage has no box there, so the means cover the 12 obstacle classes). Also reported: AP50 and
recall by object size in input pixels, and per class precision / recall at conf 0.25 (size_ap.py).

--exclude takes a CSV with a `guidecane_uid` (or `uid`) column and an optional boolean `train_shot_within_2` column
(only True rows are dropped), e.g. results/hazards/phase4_final/leakage/exclude_leakage_reduced.csv.
Use --split val during development; the test split is for the final evaluation only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.common import PREPARED_DIR  # noqa: E402
from models.hazards.obstacles.size_ap import operating_point, size_metrics  # noqa: E402
from models.hazards.obstacles.train_3a import portable  # noqa: E402

PREPARED = PREPARED_DIR / "hazards_3a"


def image_list(split: str, exclude: Path | None, out_dir: Path) -> tuple[Path, int, int]:
    """Text file of prepared image paths for the split, minus excluded uids. Ultralytics accepts it as `val`."""
    m = pd.read_csv(PREPARED / "manifest_images.csv")
    m = m[m["split"] == split]
    n_all = len(m)
    if exclude:
        x = pd.read_csv(exclude)
        if "train_shot_within_2" in x:
            x = x[x["train_shot_within_2"].astype(bool)]
        m = m[~m["uid"].isin(x["guidecane_uid"] if "guidecane_uid" in x else x["uid"])]
    path = out_dir / f"{split}_images.txt"
    path.write_text("\n".join((PREPARED / p).as_posix() for p in m["prepared_image"]) + "\n", encoding="utf-8")
    return path, n_all, len(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--exclude", type=Path, help="CSV of images to leave out (see above)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8, help="DataLoader workers (results do not depend on it; ~2 GB each on Windows)")
    ap.add_argument("--data", type=Path, help="validate on this data.yaml's val list (default: the 3A manifest split)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "runs" / "hazards" / "val_3a")
    a = ap.parse_args()

    from ultralytics import YOLO  # imported after arg parsing so --help works without it

    a.out = a.out.resolve()   # list paths in data.yaml must be absolute
    a.out.mkdir(parents=True, exist_ok=True)
    if a.data:
        data = yaml.safe_load(a.data.read_text(encoding="utf-8"))
        lst = Path(data["path"]) / data[a.split] if a.split in data else None
        assert a.split == "val" and lst and not a.exclude, "--data takes the val list as it is"
        n_all = n_used = len(lst.read_text(encoding="utf-8").split())
    else:
        lst, n_all, n_used = image_list(a.split, a.exclude, a.out)
        data = yaml.safe_load((PREPARED / "yolo_v1" / "data.yaml").read_text(encoding="utf-8"))
    data.update(train=str(lst), val=str(lst))   # labels are found by replacing /images/ with /labels/
    for k in ("test", "exhaustive_classes_by_source", "repeat"):
        data.pop(k, None)
    (a.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    r = YOLO(str(a.weights)).val(data=str(a.out / "data.yaml"), split="val", imgsz=a.imgsz, device=a.device,
                                 workers=a.workers, project=str(a.out), name=a.split, exist_ok=True, plots=False,
                                 save_json=True)
    names = r.names
    res = {"split": a.split, "weights": portable(a.weights), "imgsz": a.imgsz, "images": n_used, "images_in_split": n_all,
           "excluded_by": a.exclude.name if a.exclude else None,
           "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
           "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
           "per_class": {names[c]: {"AP50": round(float(r.box.ap50[i]), 4), "AP50_95": round(float(r.box.ap[i]), 4),
                                    "precision": round(float(r.box.p[i]), 4), "recall": round(float(r.box.r[i]), 4)}
                         for i, c in enumerate(r.box.ap_class_index)}}
    images = [Path(x) for x in lst.read_text(encoding="utf-8").split()]
    res["by_size"] = size_metrics(a.out / a.split / "predictions.json", images, names, a.imgsz)
    res["at_conf_0.25"] = operating_point(a.out / a.split / "predictions.json", images, names, 0.25)
    if a.imgsz != 640:  # same objects as a 640 model: buckets defined in 640 input pixels
        res["by_size_at_640"] = size_metrics(a.out / a.split / "predictions.json", images, names, 640)
    tag = f"{a.split}{'_clean' if a.exclude else ''}"
    (a.out / f"metrics_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
