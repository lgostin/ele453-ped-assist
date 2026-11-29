"""Prepare Model 3A v3 (Phase 4, experiment E6): the 3A v2 view plus ROD photos with established licences and COCO
2017 dog / fire-hydrant images with permissive licences. 12 classes; masked training (exhaustive classes per source).

    python data/preparation/prepare_hazards_v3.py

Sources added to the v2 training set (v2 itself is unchanged; val and test are the same GuideCaneOD images):
  rod   One image per Roboflow source photo (investigation `rod_tiers.csv`: include tier, keep_one_per_base) of the
        clusters whose licence is established (results/hazards/phase4_proposal/README.md section 8, decided from the
        original Roboflow stem): Fire hydrant (all, field campaign, MIT); Dustbin and Traffic Cone `IMG_####` field
        photos (MIT); Stairs 640 px non-`stair###` images (stair-in-school + stair-detection-project, CC BY 4.0).
        Dropped: stock / unidentified-source cones, unlicensed `stair###`, 512 px stairs (licence only probable).
        ROD collections label one class per photo, so no class is exhaustive: its boxes train only their own class.
  coco  datasets/COCO2017_dog_hydrant (data/download/coco_subset.py). COCO labels its 80 classes exhaustively, so
        person, two_wheeler, vehicle, dog and fire_hydrant are exhaustive; the other 7 classes are masked.
Leakage: the v2 rule (global groups plus one-hop PTL scene edges, data/audit/global_groups.py). COCO is not in
the audits, so every COCO image is pHash-compared with every audited image. GuideCaneOD turns out to contain COCO
photos (384 of the 1,581 at distance 0 or 2, 55 of them in its val / test), so every COCO image within distance 6
of an audited image is dropped: either it is an evaluation image, or the GuideCaneOD copy with its own 12-class
labels is already in training.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.adapters.parsers import parse_yolo_text  # noqa: E402
from data.audit.dedup import hex_to_u64  # noqa: E402
from data.audit.imagescan import scan_image  # noqa: E402
from data.common import PREPARED_DIR, REPORTS_DIR, abs_from_rel, load_registry  # noqa: E402
from data.preparation.export import write_data_yaml  # noqa: E402
from data.preparation.ontology import load_ontology  # noqa: E402
from data.preparation.prepare_hazards_v2 import export, protect, v1_rows, verify, write_list  # noqa: E402

COCO_DIR = "COCO2017_dog_hydrant"
COCO_TO_3A = {"person": 0, "bicycle": 1, "motorcycle": 1, "car": 2, "bus": 2, "truck": 2, "dog": 3, "fire hydrant": 10}
COCO_EXHAUSTIVE = ["person", "two_wheeler", "vehicle", "dog", "fire_hydrant"]
MAX_DIST = 6


def rod_licence(cluster: str, stem: str, res: str) -> bool:
    if cluster == "single:Fire hydrant":
        return True
    if cluster in ("single:Dustbin", "single:Traffic Cone"):
        return re.match(r"IMG_\d+_", stem) is not None
    if cluster == "single:Stairs":
        return res == "640x640" and re.match(r"stair\d+", stem) is None
    return False


def rod_rows(reg, names: list[str], mapping: dict) -> pd.DataFrame:
    stats = REPORTS_DIR / "phase4_investigation" / "stats"
    idx = pd.read_csv(stats / "rod_image_index.csv").merge(
        pd.read_csv(stats / "rod_tiers.csv")[["uid", "tier", "keep_one_per_base"]], on="uid")
    keep = idx[(idx["tier"] == "include") & idx["keep_one_per_base"]
               & np.array([rod_licence(c, s, r) for c, s, r in zip(idx["cluster"], idx["old_stem"], idx["res"])])]
    s = pd.read_csv(REPORTS_DIR / "audit_hazards" / "samples.csv", usecols=["uid", "image_rel", "ann_rel"], low_memory=False)
    keep = keep.merge(s, on="uid")
    rows = []
    for r in keep.to_dict("records"):
        objs, _ = parse_yolo_text(abs_from_rel(r["ann_rel"], reg).read_text(encoding="utf-8"), len(names), polygons_to_boxes=True)
        boxes = [(mapping[names[o["cls_id"]]], o["xc"], o["yc"], o["w"], o["h"]) for o in objs if names[o["cls_id"]] in mapping]
        rows.append({"uid": r["uid"], "dataset": "rod", "image_rel": r["image_rel"], "split": "train",
                     "boxes": boxes, "rod_cluster": r["cluster"]})
    return pd.DataFrame(rows)


def coco_rows(reg) -> pd.DataFrame:
    sub = json.loads((reg["_root"] / COCO_DIR / "instances_subset.json").read_text(encoding="utf-8"))
    rows = []
    for split, d in sub.items():
        cats = {c["id"]: c["name"] for c in d["categories"]}
        boxes = {}
        for a in d["annotations"]:
            if cats[a["category_id"]] in COCO_TO_3A and not a["iscrowd"]:
                boxes.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            w, h = im["width"], im["height"]
            b = [(COCO_TO_3A[cats[a["category_id"]]], (a["bbox"][0] + a["bbox"][2] / 2) / w, (a["bbox"][1] + a["bbox"][3] / 2) / h,
                  a["bbox"][2] / w, a["bbox"][3] / h) for a in boxes.get(im["id"], []) if a["bbox"][2] > 0 and a["bbox"][3] > 0]
            rows.append({"uid": f"coco:{split}/{im['file_name']}", "dataset": "coco", "split": "train", "boxes": b,
                         "image_rel": f"{COCO_DIR}/images/{split}/{im['file_name']}", "coco_licence": im["license"]})
    return pd.DataFrame(rows)


def coco_matches(coco: pd.DataFrame, reg) -> pd.DataFrame:
    """The closest audited image of each COCO image, when within pHash distance MAX_DIST."""
    audits = [REPORTS_DIR / d / "samples.csv" for d in ("audit", "audit_hazards", "audit_ground")]
    s = pd.concat([pd.read_csv(p, usecols=["uid", "dataset", "split_official", "phash"], dtype={"phash": str}, low_memory=False)
                   for p in audits]).dropna(subset=["phash"]).drop_duplicates("uid")
    ref = hex_to_u64(s["phash"]).view(np.uint8).reshape(-1, 8)
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    hashes = [scan_image(str(abs_from_rel(r, reg)))["phash"] for r in coco["image_rel"]]
    matches = []
    for uid, h in zip(coco["uid"], hex_to_u64(pd.Series(hashes)).view(np.uint8).reshape(-1, 8)):
        dist = bits[ref ^ h].sum(1)
        j = int(dist.argmin())
        if dist[j] <= MAX_DIST:
            matches.append({"coco_uid": uid, "uid": s["uid"].iloc[j], "dataset": s["dataset"].iloc[j],
                            "split_official": s["split_official"].iloc[j], "dist": int(dist[j])})
    return pd.DataFrame(matches)


def main():
    reg, onto = load_registry(), load_ontology()
    names = {int(k): v for k, v in onto["hazards_3a"]["classes"].items()}
    ids = {v: k for k, v in names.items()}
    rod_map = {k: ids[v["target"]] for k, v in onto["hazards_3a"]["sources"]["rod"].items()
               if v.get("target") in ids and not v.get("candidate")}
    g = pd.read_csv(REPORTS_DIR / "global_groups_v1" / "global_groups.csv")
    edges = pd.read_csv(REPORTS_DIR / "global_groups_v1" / "scene_edges.csv")
    groups = dict(zip(g["uid"], g["global_group"]))

    gc, rod, coco = v1_rows("hazards_3a", 0), rod_rows(reg, reg["datasets"]["rod"]["class_names"], rod_map), coco_rows(reg)
    matches = coco_matches(coco, reg)
    coco = coco[~coco["uid"].isin(matches["coco_uid"])].assign(global_group=lambda d: d["uid"])
    pool = pd.concat([gc.assign(global_group=gc["uid"].map(groups)), rod.assign(global_group=rod["uid"].map(groups)), coco],
                     ignore_index=True)
    assert pool["global_group"].notna().all() and not pool["uid"].duplicated().any()
    pool = protect(pool, g, edges)
    inc = pool[pool["status"] == "included"]
    assert not (set(inc.loc[inc["split"] == "train", "global_group"]) & set(inc.loc[inc["split"] != "train", "global_group"]))
    v2_train = (PREPARED_DIR / "hazards_3a" / "yolo_v2" / "train.txt").read_text(encoding="utf-8").split()
    assert ((inc["dataset"] == "guidecane") & (inc["split"] == "train")).sum() == len(v2_train), "GuideCaneOD must equal v2"

    root = PREPARED_DIR / "hazards_3a" / "yolo_v3"
    v = export(inc, root, {i: i for i in range(12)}, reg)
    sp = {s: write_list(root, f"{s}.txt", v[v["split"] == s]) for s in ("train", "val", "test")}
    exhaustive = {"guidecane": list(names.values()), "coco": COCO_EXHAUSTIVE, "rod": []}
    write_data_yaml(root / "data.yaml", root, sp, names, {"ontology": "hazards_3a v1 (data v3: + ROD established, + COCO permissive)",
                                                          "exhaustive_classes_by_source": exhaustive})
    tr = v[v["split"] == "train"].explode("boxes").dropna(subset=["boxes"])
    report = {"verify": verify(v, 12, reg),
              "pool_status": pool.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_dict("index"),
              "train_images_by_dataset": v[v["split"] == "train"].groupby("dataset").size().to_dict(),
              "train_boxes_by_class_dataset": tr.assign(c=tr["boxes"].str[0].map(names)).groupby(["c", "dataset"]).size()
                                              .unstack(fill_value=0).to_dict("index"),
              "rod_images_by_cluster": rod.groupby("rod_cluster").size().to_dict(),
              "coco_dropped_as_audited_duplicates": {f"{d}/{s}": n for (d, s), n in
                                                     matches.groupby(["dataset", "split_official"]).size().items()},
              "coco_phash_matches": matches.to_dict("records")}
    pool.drop(columns="boxes").assign(n_boxes=pool["boxes"].map(len)).to_csv(PREPARED_DIR / "hazards_3a" / "manifest_v3_pool.csv", index=False)
    (PREPARED_DIR / "hazards_3a" / "stats_v3.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("coco_phash_matches", "train_boxes_by_class_dataset")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
