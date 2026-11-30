"""Prepare the Model 3A (obstacle detection) training set: GuideCaneOD remapped to the hazards_3a ontology.

Inputs : <data root>/reports/audit_hazards/{samples,objects}.csv (audit of ROD / GuideCaneOD / HRP4K),
         configs/datasets/ontology.yaml (hazards_3a)
Outputs: <data root>/prepared/hazards_3a/
           yolo_v1/images/{train,val,test}/   hard links to the original GuideCaneOD images
           yolo_v1/labels/{train,val,test}/   remapped YOLO labels (12 classes)
           yolo_v1/data.yaml                  Ultralytics config (absolute paths)
           manifest_images.csv                one row per source image, with split and box counts
           class_mapping.csv                  source class -> target class, boxes per split
           stats.json                         class distributions and the verification result

    python data/preparation/prepare_hazards_3a.py --audit-dir <data root>/reports/audit_hazards

Only GuideCaneOD is used (official split kept). ROD stays out of this first baseline: its labels are
present_only, so training on it conventionally would teach its unlabelled people and cars as background.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import PREPARED_DIR, abs_from_rel, load_registry  # noqa: E402
from data.preparation.export import link_or_copy, safe_name, write_data_yaml, write_manifest, write_yolo_label  # noqa: E402
from data.preparation.ontology import load_ontology  # noqa: E402
from data.preparation.plan_hazards_3a import target_of  # noqa: E402
from data.preparation.splits import assign  # noqa: E402

OUT = PREPARED_DIR / "hazards_3a"
SOURCES = {"guidecane": {"mode": "official"}}


def build(samples, objects, onto, seed):
    h = onto["hazards_3a"]
    ids = {name: int(i) for i, name in h["classes"].items()}
    s = assign(samples[samples["dataset"].isin(SOURCES)], SOURCES, seed)
    o = objects[objects["dataset"].isin(SOURCES)].copy()
    rules = {ds: target_of(h["sources"][ds], include_candidates=False) for ds in SOURCES}
    unknown = {(d, c) for d, c in zip(o["dataset"], o["cls_name"]) if c not in rules[d]}
    assert not unknown, f"source classes missing from the ontology: {unknown}"
    o["target"] = [rules[d][c] for d, c in zip(o["dataset"], o["cls_name"])]
    o["target_id"] = o["target"].map(ids)
    o = o.merge(s[["uid", "split"]], on="uid")
    kept = o.dropna(subset=["target"])
    # exact duplicate boxes (31 in GuideCaneOD) carry no information; Ultralytics would drop them too
    kept = kept.drop_duplicates(["uid", "target_id", "xc", "yc", "w", "h"])
    s["n_source_boxes"] = s["uid"].map(o.groupby("uid").size()).fillna(0).astype(int)
    s["n_target_boxes"] = s["uid"].map(kept.groupby("uid").size()).fillna(0).astype(int)
    return s, o, kept


def export(reg, s, kept, onto, link_mode):
    root = OUT / "yolo_v1"
    if root.exists():
        assert PREPARED_DIR in root.resolve().parents
        shutil.rmtree(root)   # generated links and labels only; originals are untouched
    boxes = {u: g.to_dict("records") for u, g in kept.groupby("uid")}
    used, img_paths, lbl_paths = {}, [], []
    for r in s.to_dict("records"):
        name = safe_name(r["dataset"], r["image_rel"])
        img = root / "images" / r["split"] / name
        lbl = root / "labels" / r["split"] / (Path(name).stem + ".txt")
        m = link_or_copy(abs_from_rel(r["image_rel"], reg), img, link_mode)
        used[m] = used.get(m, 0) + 1
        write_yolo_label(lbl, boxes.get(r["uid"], []))
        img_paths.append(img.relative_to(OUT).as_posix())
        lbl_paths.append(lbl.relative_to(OUT).as_posix())
    names = {int(i): n for i, n in onto["hazards_3a"]["classes"].items()}
    write_data_yaml(root / "data.yaml", root, {"train": "images/train", "val": "images/val", "test": "images/test"},
                    names, {"ontology": f"hazards_3a v{onto['hazards_3a']['version']}", "sources": list(SOURCES)})
    return used, img_paths, lbl_paths


def verify(reg, s, n_classes, out=OUT):
    """Re-read every prepared label: pairing with its image, class range, normalised coordinates, link."""
    bad, n_boxes = [], 0
    for r in s.to_dict("records"):
        img, lbl = out / r["prepared_image"], out / r["prepared_label"]
        if not (img.exists() and lbl.exists()):
            bad.append((r["uid"], "missing image or label"))
            continue
        if not os.path.samefile(img, abs_from_rel(r["image_rel"], reg)):
            bad.append((r["uid"], "not a hard link to the original"))
        lines = lbl.read_text(encoding="utf-8").split()
        vals = [float(v) for v in lines]
        rows = [vals[i:i + 5] for i in range(0, len(vals), 5)]
        n_boxes += len(rows)
        if len(vals) % 5 or len(rows) != r["n_target_boxes"]:
            bad.append((r["uid"], "box count differs from the manifest"))
        for c, xc, yc, w, h in rows:
            if c != int(c) or not 0 <= c < n_classes:
                bad.append((r["uid"], f"class id {c}"))
            if not (w > 0 and h > 0 and 0 <= xc - w / 2 + 1e-6 and xc + w / 2 - 1e-6 <= 1
                    and 0 <= yc - h / 2 + 1e-6 and yc + h / 2 - 1e-6 <= 1):
                bad.append((r["uid"], f"box outside [0, 1]: {xc} {yc} {w} {h}"))
    for split in ("train", "val", "test"):
        imgs = {p.stem for p in (out / "yolo_v1" / "images" / split).iterdir()}
        lbls = {p.stem for p in (out / "yolo_v1" / "labels" / split).iterdir() if p.suffix == ".txt"}
        if imgs != lbls:
            bad.append((split, f"{len(imgs ^ lbls)} unpaired files"))
    return {"images_checked": len(s), "boxes_checked": n_boxes, "problems": len(bad), "examples": bad[:20]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", type=Path, required=True)
    ap.add_argument("--link-mode", default="hardlink", choices=["hardlink", "symlink", "copy"])
    ap.add_argument("--seed", type=int, default=453)
    args = ap.parse_args()
    reg, onto = load_registry(), load_ontology()
    samples = pd.read_csv(args.audit_dir / "samples.csv", low_memory=False)
    objects = pd.read_csv(args.audit_dir / "objects.csv", low_memory=False)
    s, o, kept = build(samples, objects, onto, args.seed)
    assert (s["status"] == "included").all() and s["readable"].astype(bool).all(), "leak or unreadable images"
    used, s["prepared_image"], s["prepared_label"] = export(reg, s, kept, onto, args.link_mode)
    check = verify(reg, s, len(onto["hazards_3a"]["classes"]))

    cols = ["uid", "dataset", "image_rel", "ann_rel", "split_official", "split", "leak_group", "width", "height",
            "label_status", "n_source_boxes", "n_target_boxes", "prepared_image", "prepared_label"]
    write_manifest(s[cols], OUT / "manifest_images.csv")
    mapping = o.groupby(["dataset", "cls_name", "split"], dropna=False).size().unstack(fill_value=0)
    mapping.insert(0, "target", o.groupby(["dataset", "cls_name"])["target"].first())
    mapping.to_csv(OUT / "class_mapping.csv")
    kept = kept.assign(short_px640=kept[["w_px640", "h_px640"]].min(axis=1))
    stats = {
        "link_modes_used": used, "verification": check,
        "images_by_split": s.groupby("split").size().to_dict(),
        "negative_images_by_split": s[s["n_target_boxes"] == 0].groupby("split").size().to_dict(),
        "empty_source_label_files": int((s["label_status"] == "empty").sum()),
        "boxes_by_class_split": kept.groupby(["target", "split"]).size().unstack(fill_value=0).to_dict("index"),
        "images_by_class_split": kept.groupby(["target", "split"])["uid"].nunique().unstack(fill_value=0)
                                     .to_dict("index"),
        "dropped_boxes_by_source_class": o[o["target"].isna()].groupby("cls_name").size().to_dict(),
        "duplicate_boxes_removed": int(o["target"].notna().sum() - len(kept)),
        "box_short_side_px640_median_by_class": kept.groupby("target")["short_px640"].median().round(1).to_dict()}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
