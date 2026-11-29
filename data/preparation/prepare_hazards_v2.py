"""Prepare the Phase 4 (v2) Model 3 views from one pool of images labelled in the environment_v1 ontology.

    python data/preparation/prepare_hazards_v2.py

Pool (13 classes: hazards_3a ids 0-11, surface_damage 12):
  guidecane        v1 split and labels (prepared/hazards_3a), boxes of the 12 3A classes
  indian_footpath  v1 split and labels (prepared/hazards_3b), surface_damage
  hrp4k            v1 split and labels (prepared/hazards_3b), surface_damage
  rdd2022          new: D40 potholes from the official XML (datasets/RDD2022_official_xml), 5 countries, boxes with
                   long side >= 8 px at 640; split 80/10/10 by global group (the mirror's split leaks)
  walkscapes       new: frames verified by eye to show no surface damage (reports/review_3b_negatives/review.csv)
v1 evaluation splits are kept unchanged, so v1 and v2 models are compared on the same images.

Leakage (ADR 0007 option B): a training image is excluded when its global group (data/audit/global_groups.py), or
a PTL shot within 2 frames of it, contains any evaluation image: an official val/test image of a Model 1/2 dataset
(PTL, CeyMo, WalkScapes, Roboflow lights, TLoNY) or a val/test image of this pool.

Views (images are hard links to the originals; labels rewritten):
  hazards_3a/yolo_v2    12 classes, GuideCaneOD only                    data.yaml
  hazards_3b/yolo_v2    surface_damage only                             data_v2a.yaml (v1 data + verified negatives),
                                                                        data_v2b.yaml (+ RDD2022 potholes)
  environment/yolo_v1   13 classes, all sources, exhaustive_classes_by_source for masked training
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.audit.global_groups import related_groups  # noqa: E402
from data.common import PREPARED_DIR, REPORTS_DIR, abs_from_rel, load_registry  # noqa: E402
from data.preparation.export import link_or_copy, safe_name, write_data_yaml, write_yolo_label  # noqa: E402
from data.preparation.ontology import load_ontology  # noqa: E402
from data.preparation.splits import split_groups  # noqa: E402

SURFACE = 12
RDD_COUNTRIES = {"India", "Japan", "Czech", "United_States", "China_MotorBike"}
RDD_EXIF_ROTATED = {"India_000430", "India_004810"}   # excluded rather than trusting orientation handling
MIN_LONG_PX640 = 8
MODEL12_DATASETS = {"ptl", "ceymo", "walkscapes", "roboflow_pedlight", "tlony"}
EVAL_SPLITS = {"val", "valid", "validation", "test"}
REPEAT = {"indian_footpath": 3, "walkscapes": 3}       # pedestrian-view images listed 3x, as in 3B v1


def read_label(path: Path, cls_offset: int = 0) -> list[tuple]:
    v = [float(x) for x in path.read_text(encoding="utf-8").split()]
    return [(int(v[i]) + cls_offset, *v[i + 1:i + 5]) for i in range(0, len(v), 5)]


def v1_rows(view: str, cls_offset: int) -> pd.DataFrame:
    root = PREPARED_DIR / view
    m = pd.read_csv(root / "manifest_images.csv")
    m = m[m["status"] == "included"] if "status" in m else m
    m = m[["uid", "dataset", "image_rel", "split"]].assign(boxes=[read_label(root / p, cls_offset) for p in m["prepared_label"]])
    return m


def rdd_rows(xml_dir: Path, groups: dict, seed: int) -> pd.DataFrame:
    s = pd.read_csv(REPORTS_DIR / "audit_ground" / "samples.csv", usecols=["uid", "dataset", "image_rel"], low_memory=False)
    s = s[s["dataset"] == "rdd2022"]
    rows = []
    for uid, rel in zip(s["uid"], s["image_rel"]):
        stem = Path(rel).stem
        country = stem.rsplit("_", 1)[0]
        if country not in RDD_COUNTRIES or stem in RDD_EXIF_ROTATED:
            continue
        root = ET.parse(xml_dir / country / f"{stem}.xml").getroot()
        w, h = int(root.find("size/width").text), int(root.find("size/height").text)
        assert root.find("filename").text == stem + ".jpg", stem
        boxes = []
        for o in root.iter("object"):
            if o.find("name").text != "D40":
                continue
            x1, y1, x2, y2 = (float(o.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax"))
            if max(x2 - x1, y2 - y1) * 640 / max(w, h) >= MIN_LONG_PX640:
                boxes.append((SURFACE, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
        if boxes:   # positives only: pothole-free road images would add road negatives full of unlabelled cracks
            rows.append({"uid": uid, "dataset": "rdd2022", "image_rel": rel, "boxes": boxes})
    r = pd.DataFrame(rows)
    sizes = r.assign(g=r["uid"].map(groups)).groupby("g").size().to_dict()
    split = split_groups(sizes, {"train": 0.8, "val": 0.1, "test": 0.1}, seed)
    return r.assign(split=r["uid"].map(groups).map(split))


def walkscapes_rows() -> pd.DataFrame:
    r = pd.read_csv(REPORTS_DIR / "review_3b_negatives" / "review.csv")
    r = r[r["verdict"] == "ok"]
    rel = "walkscapes-dataset-data-main/" + r["uid"].str.split(":", n=1).str[1]
    return pd.DataFrame({"uid": r["uid"], "dataset": "walkscapes", "image_rel": rel, "split": r["split"],
                         "boxes": [[] for _ in range(len(r))]})


def protect(pool: pd.DataFrame, g: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    other = g[g["dataset"].isin(MODEL12_DATASETS) & g["split_official"].isin(EVAL_SPLITS)]
    eval_groups = set(other["global_group"]) | set(pool.loc[pool["split"] != "train", "global_group"])
    protected = related_groups(eval_groups, edges)
    linked = (pool["split"] == "train") & pool["global_group"].isin(protected)
    return pool.assign(status=["excluded_eval_link" if x else "included" for x in linked])


def export(pool, root: Path, class_map: dict[int, int], reg) -> pd.DataFrame:
    if root.exists():
        assert PREPARED_DIR in root.resolve().parents
        shutil.rmtree(root)   # generated links and labels only; originals are untouched
    out = []
    for r in pool.to_dict("records"):
        name = safe_name(r["dataset"], r["image_rel"])
        img = root / "images" / r["split"] / name
        link_or_copy(abs_from_rel(r["image_rel"], reg), img, "hardlink")
        boxes = [dict(zip(("target_id", "xc", "yc", "w", "h"), (class_map[b[0]], *b[1:]))) for b in r["boxes"] if b[0] in class_map]
        write_yolo_label(root / "labels" / r["split"] / (Path(name).stem + ".txt"), boxes)
        out.append({**r, "prepared_image": img.as_posix(), "n_boxes": len(boxes)})
    return pd.DataFrame(out)


def write_list(root: Path, name: str, rows: pd.DataFrame, repeat: dict | None = None) -> str:
    text = "".join((p + "\n") * (repeat or {}).get(d, 1) for p, d in zip(rows["prepared_image"], rows["dataset"]))
    (root / name).write_text(text, encoding="utf-8")
    return name


def verify(view: pd.DataFrame, nc: int, reg) -> dict:
    """Re-read every label: class range, normalised boxes, pairing and hard link to the original."""
    bad, n = [], 0
    for r in view.to_dict("records"):
        img = Path(r["prepared_image"])
        lbl = Path(str(img).replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)).with_suffix(".txt")
        if not os.path.samefile(img, abs_from_rel(r["image_rel"], reg)):
            bad.append((r["uid"], "not a hard link"))
        rows = read_label(lbl)
        n += len(rows)
        if len(rows) != r["n_boxes"] or any(not 0 <= c < nc or not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1)
                                            for c, x, y, w, h in rows):
            bad.append((r["uid"], "label"))
    return {"images": len(view), "boxes": n, "problems": len(bad), "examples": bad[:10]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rdd-xml", type=Path, default=PREPARED_DIR.parent / "datasets" / "RDD2022_official_xml")
    ap.add_argument("--seed", type=int, default=453)
    a = ap.parse_args()
    reg, onto = load_registry(), load_ontology()["environment_v1"]
    g = pd.read_csv(REPORTS_DIR / "global_groups_v1" / "global_groups.csv")
    edges = pd.read_csv(REPORTS_DIR / "global_groups_v1" / "scene_edges.csv")
    groups = dict(zip(g["uid"], g["global_group"]))
    pool = pd.concat([v1_rows("hazards_3a", 0), v1_rows("hazards_3b", SURFACE), rdd_rows(a.rdd_xml, groups, a.seed),
                      walkscapes_rows()], ignore_index=True)
    assert not pool["uid"].duplicated().any() and pool["uid"].isin(groups).all()
    pool = protect(pool.assign(global_group=pool["uid"].map(groups)), g, edges)
    inc = pool[pool["status"] == "included"]
    # no global group may hold both training and evaluation images
    assert not (set(inc.loc[inc["split"] == "train", "global_group"]) & set(inc.loc[inc["split"] != "train", "global_group"]))

    names = {int(k): v for k, v in onto["classes"].items()}
    is3a, is3b = inc["dataset"] == "guidecane", inc["dataset"] != "guidecane"
    status = pool.groupby(["dataset", "split", "status"]).size().unstack(fill_value=0)
    report = {"pool_status": {f"{d}/{s}": row for (d, s), row in status.to_dict("index").items()}}

    root = PREPARED_DIR / "hazards_3a" / "yolo_v2"
    v = export(inc[is3a], root, {i: i for i in range(12)}, reg)
    sp = {s: write_list(root, f"{s}.txt", v[v["split"] == s]) for s in ("train", "val", "test")}
    write_data_yaml(root / "data.yaml", root, sp, {i: names[i] for i in range(12)}, {"ontology": "hazards_3a v1 (data v2)"})
    report["hazards_3a/yolo_v2"] = verify(v, 12, reg)

    root = PREPARED_DIR / "hazards_3b" / "yolo_v2"
    v = export(inc[is3b], root, {SURFACE: 0}, reg)
    tr, va = v[v["split"] == "train"], v[v["split"] == "val"]
    write_list(root, "train_v2a.txt", tr[tr["dataset"] != "rdd2022"], REPEAT)
    write_list(root, "train_v2b.txt", tr, REPEAT)
    write_list(root, "val.txt", va[va["dataset"].isin(["indian_footpath", "walkscapes"])])   # pedestrian view: selection
    for ds in ("indian_footpath", "walkscapes", "hrp4k", "rdd2022"):
        write_list(root, f"val_{ds}.txt", va[va["dataset"] == ds])
        write_list(root, f"test_{ds}.txt", v[(v["split"] == "test") & (v["dataset"] == ds)])
    for k in ("v2a", "v2b"):
        write_data_yaml(root / f"data_{k}.yaml", root, {"train": f"train_{k}.txt", "val": "val.txt"}, {0: "surface_damage"},
                        {"ontology": "hazards_3b v1 (data v2)", "repeat": REPEAT})
    report["hazards_3b/yolo_v2"] = verify(v, 1, reg)

    root = PREPARED_DIR / "environment" / "yolo_v1"
    v = export(inc, root, {i: i for i in range(13)}, reg)
    write_list(root, "train.txt", v[v["split"] == "train"], REPEAT)
    write_list(root, "val_guidecane.txt", v[(v["split"] == "val") & (v["dataset"] == "guidecane")])
    write_list(root, "val_3b.txt", v[(v["split"] == "val") & v["dataset"].isin(["indian_footpath", "walkscapes"])])
    write_data_yaml(root / "data.yaml", root, {"train": "train.txt", "val": "val_guidecane.txt"}, names,
                    {"ontology": "environment_v1 (proposed)", "repeat": REPEAT,
                     "exhaustive_classes_by_source": onto["exhaustive_classes_by_source"]})
    report["environment/yolo_v1"] = verify(v, 13, reg)
    report["boxes_by_class_split"] = (v.explode("boxes").dropna(subset=["boxes"]).assign(c=lambda d: d["boxes"].str[0].map(names))
                                      .groupby(["c", "split"]).size().unstack(fill_value=0).to_dict("index"))
    report["images_by_dataset_split"] = v.groupby(["dataset", "split"]).size().unstack(fill_value=0).to_dict("index")
    pool.drop(columns="boxes").assign(n_boxes=pool["boxes"].map(len)).to_csv(PREPARED_DIR / "environment" / "manifest_v2_pool.csv", index=False)
    (PREPARED_DIR / "environment" / "stats_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
