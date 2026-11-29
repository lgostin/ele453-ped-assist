"""Validate Model 3A weights on one prepared split, optionally without listed images.

    python models/hazards/obstacles/val_3a.py --weights artifacts/runs/hazards/3a_guidecane_v1/weights/best.pt
    python models/hazards/obstacles/val_3a.py --weights ... --exclude results/hazards/3a_guidecane_v1/guidecane_ptl_overlap.csv

--exclude takes a CSV with a `guidecane_uid` column and an optional boolean `train_shot_within_2` column (only
True rows are dropped). Use --split val during development; the test split is for the final evaluation only.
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
        m = m[~m["uid"].isin(x["guidecane_uid"])]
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
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "runs" / "hazards" / "val_3a")
    a = ap.parse_args()

    from ultralytics import YOLO  # imported after arg parsing so --help works without it

    a.out.mkdir(parents=True, exist_ok=True)
    lst, n_all, n_used = image_list(a.split, a.exclude, a.out)
    data = yaml.safe_load((PREPARED / "yolo_v1" / "data.yaml").read_text(encoding="utf-8"))
    data.update(train=str(lst), val=str(lst))   # labels are found by replacing /images/ with /labels/
    data.pop("test", None)
    (a.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    r = YOLO(str(a.weights)).val(data=str(a.out / "data.yaml"), split="val", imgsz=a.imgsz, device=a.device,
                                 project=str(a.out), name=a.split, exist_ok=True, plots=False)
    names = r.names
    res = {"split": a.split, "images": n_used, "images_in_split": n_all,
           "excluded_by": a.exclude.name if a.exclude else None,
           "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
           "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
           "per_class": {names[c]: {"AP50": round(float(r.box.ap50[i]), 4), "AP50_95": round(float(r.box.ap[i]), 4)}
                         for i, c in enumerate(r.box.ap_class_index)}}
    tag = f"{a.split}{'_clean' if a.exclude else ''}"
    (a.out / f"metrics_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
