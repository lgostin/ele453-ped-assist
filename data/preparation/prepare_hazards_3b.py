"""Prepare the Model 3B (ground hazard) training set: one class, surface_damage (ontology hazards_3b).

Inputs : <data root>/reports/audit_ground/{samples,objects}.csv (audit of RDD2022 / IndianFootpath /
         ProjectSidewalk / HRP4K), configs/datasets/ontology.yaml
Outputs: <data root>/prepared/hazards_3b/
           yolo_v1/images/{train,val,test}/   hard links to the original images
           yolo_v1/labels/{train,val,test}/   YOLO labels, class 0 = surface_damage
           yolo_v1/train.txt                  training list; IndianFootpath images repeated --if-repeat times
           yolo_v1/val_indian_footpath.txt    validation list used for model selection (pedestrian view only)
           yolo_v1/data.yaml                  Ultralytics config
           manifest_images.csv, stats.json

    python data/preparation/prepare_hazards_3b.py --audit-dir <data root>/reports/audit_ground

Splits. IndianFootpath (primary): the official test split is kept, train + val are regrouped by leak group.
HRP4K (supplementary road potholes): official split. Any image whose leak group also has an image in a
higher-priority split (test > val > train) is excluded, so no near-duplicate crosses splits.

IndianFootpath masks -> boxes (damage_regions): the mask is resized to a long side of 1500 px, thresholded
at 128 (47 masks have resampled edge values), closed with a square kernel of 2 % of the short side so the
fragments of one damaged patch (broken pavers with intact ones between them) join, then split into
8-connected components. Components under 0.05 % of the image are dropped (resampling specks; about
12 x 12 px at 640). Each remaining component becomes one box. An image left without a region is excluded
instead of becoming a negative, because it does contain labelled damage.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import PREPARED_DIR, abs_from_rel, load_registry  # noqa: E402
from data.preparation.export import link_or_copy, safe_name, write_data_yaml, write_manifest, write_yolo_label  # noqa: E402
from data.preparation.ontology import load_ontology  # noqa: E402
from data.preparation.prepare_hazards_3a import verify  # noqa: E402
from data.preparation.splits import assign  # noqa: E402

OUT = PREPARED_DIR / "hazards_3b"
MASK_LONG_SIDE = 1500
CLOSE_FRAC = 0.02
MIN_REGION_FRAC = 0.0005
MIN_HRP4K_PX640 = 8      # long side at 640; smaller potholes are below the stride-8 head's resolution


def damage_regions(mask_path: str) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Region label image (0 = background, 1..n = kept regions) and normalized (xc, yc, w, h) per region."""
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    scale = MASK_LONG_SIDE / max(m.shape)
    m = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    k = max(3, round(CLOSE_FRAC * min(m.shape)))
    fg = cv2.morphologyEx((m >= 128).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, comp, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    h, w = fg.shape
    regions, boxes = np.zeros_like(comp), []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area / (h * w) >= MIN_REGION_FRAC:
            boxes.append(((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
            regions[comp == i] = len(boxes)
    return regions, boxes


def build(samples, objects, seed):
    s = samples[samples["dataset"].isin(["indian_footpath", "hrp4k"]) & samples["readable"].astype(bool)]
    s = assign(s, {"indian_footpath": {"mode": "regroup_trainval", "val_frac": 0.17},
                   "hrp4k": {"mode": "official"}}, seed)
    boxes = {}
    for r in s[s["dataset"] == "indian_footpath"].itertuples():
        boxes[r.uid] = [dict(zip(("xc", "yc", "w", "h"), b)) for b in damage_regions(r.mask_abs)[1]]
    o = objects[objects["dataset"] == "hrp4k"]
    o = o[o[["w_px640", "h_px640"]].max(axis=1) >= MIN_HRP4K_PX640]
    for uid, g in o.groupby("uid"):
        boxes[uid] = g[["xc", "yc", "w", "h"]].to_dict("records")
    s["n_source_boxes"] = s["uid"].map(objects.groupby("uid").size()).fillna(0).astype(int)
    s["n_target_boxes"] = s["uid"].map(lambda u: len(boxes.get(u, [])))
    # labelled damage that the rules removed entirely: excluded, never turned into a negative image
    lost = (s["n_target_boxes"] == 0) & ((s["dataset"] == "indian_footpath") | (s["n_source_boxes"] > 0))
    s.loc[lost & (s["status"] == "included"), "status"] = "excluded_small_damage"
    return s, boxes


def export(reg, s, boxes, if_repeat):
    root = OUT / "yolo_v1"
    if root.exists():
        assert PREPARED_DIR in root.resolve().parents
        shutil.rmtree(root)   # generated links and labels only; originals are untouched
    s = s[s["status"] == "included"].copy()
    used, img_paths, lbl_paths = {}, [], []
    for r in s.to_dict("records"):
        name = safe_name(r["dataset"], r["image_rel"])
        img = root / "images" / r["split"] / name
        lbl = root / "labels" / r["split"] / (Path(name).stem + ".txt")
        mode = link_or_copy(abs_from_rel(r["image_rel"], reg), img, "hardlink")
        used[mode] = used.get(mode, 0) + 1
        write_yolo_label(lbl, [{"target_id": 0, **b} for b in boxes.get(r["uid"], [])])
        img_paths.append(img.relative_to(OUT).as_posix())
        lbl_paths.append(lbl.relative_to(OUT).as_posix())
    s["prepared_image"], s["prepared_label"] = img_paths, lbl_paths

    def image_list(rows, repeat=1):
        return "".join(((OUT / p).as_posix() + "\n") * repeat for p in rows["prepared_image"])
    train = s[s["split"] == "train"]
    # repeating the 3-4x smaller pedestrian-view set keeps road potholes from dominating training
    (root / "train.txt").write_text(image_list(train[train["dataset"] == "hrp4k"]) +
                                    image_list(train[train["dataset"] == "indian_footpath"], if_repeat), encoding="utf-8")
    val = s[(s["split"] == "val") & (s["dataset"] == "indian_footpath")]
    (root / "val_indian_footpath.txt").write_text(image_list(val), encoding="utf-8")
    write_data_yaml(root / "data.yaml", root, {"train": "train.txt", "val": "val_indian_footpath.txt"},
                    {0: "surface_damage"}, {"ontology": "hazards_3b v1", "if_repeat": if_repeat})
    return s, used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", type=Path, required=True)
    ap.add_argument("--if-repeat", type=int, default=3, help="times each IndianFootpath train image is listed")
    ap.add_argument("--seed", type=int, default=453)
    args = ap.parse_args()
    assert load_ontology()["hazards_3b"]["classes"] == {0: "surface_damage"}
    reg = load_registry()
    samples = pd.read_csv(args.audit_dir / "samples.csv", low_memory=False)
    objects = pd.read_csv(args.audit_dir / "objects.csv", low_memory=False)
    s, boxes = build(samples, objects, args.seed)
    inc, used = export(reg, s, boxes, args.if_repeat)
    check = verify(reg, inc, 1, OUT)
    cols = ["uid", "dataset", "image_rel", "split_official", "split", "split_reason", "status", "leak_group",
            "width", "height", "n_source_boxes", "n_target_boxes"]
    write_manifest(s[cols].merge(inc[["uid", "prepared_image", "prepared_label"]], on="uid", how="left"),
                   OUT / "manifest_images.csv")
    by = ["dataset", "split"]
    stats = {"link_modes_used": used, "verification": check,
             "status_by_dataset": s.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_dict("index"),
             "images_by_dataset_split": inc.groupby(by).size().unstack(fill_value=0).to_dict("index"),
             "negatives_by_dataset_split": inc[inc["n_target_boxes"] == 0].groupby(by).size().unstack(fill_value=0)
                                              .to_dict("index"),
             "boxes_by_dataset_split": inc.groupby(by)["n_target_boxes"].sum().unstack(fill_value=0).to_dict("index"),
             "hrp4k_boxes_dropped_small": int(s.loc[s["dataset"] == "hrp4k", "n_source_boxes"].sum()
                                              - s.loc[s["dataset"] == "hrp4k", "n_target_boxes"].sum()),
             "if_repeat": args.if_repeat}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
