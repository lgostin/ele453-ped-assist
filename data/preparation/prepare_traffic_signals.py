"""Prepare Model 2 (traffic-signal detection) training data.

Inputs : reports/audit/{samples,objects}.csv (run audit_datasets.py first), configs/datasets/ontology.yaml
Outputs: prepared/traffic_signals/
           yolo_v1/images/{train,val,test}/   hard links to the original photographs
           yolo_v1/labels/{train,val,test}/   remapped YOLO labels (8 unified classes)
           yolo_v1/data.yaml                  Ultralytics config (absolute paths)
           yolo_v1/lists/*.txt                per-source evaluation lists
           manifest_detection.csv             one row per source image (incl. excluded + reason)
           manifest_boxes.csv                 one row per prepared box with source class/line
           manifest_ptl_image_level.csv       PTL image-level signal labels (NO boxes)
           stats.json

    python data/preparation/prepare_traffic_signals.py [--version v1|v2] [--link-mode hardlink|symlink|copy] [--dry-run]

--version v1 (default) uses TLoNY + Roboflow ped-light exactly as before. v2 adds the UCI US signals and
the Roboflow "pedestrian traffic lights" set (largely PTL photos with boxes) and writes yolo_v2/ plus
manifests and stats with a _v2 suffix, so v1 outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import AUDIT_DIR, PREPARED_DIR, abs_from_rel, dumps, load_registry  # noqa: E402
from data.preparation.export import link_or_copy, safe_name, write_data_yaml, write_manifest, write_yolo_label  # noqa: E402
from data.preparation.ontology import SignalMapper, load_ontology  # noqa: E402
from data.preparation.splits import assign, clean_eval_flag  # noqa: E402
from data.adapters.parsers import roboflow_source_stem  # noqa: E402

OUT = PREPARED_DIR / "traffic_signals"
DET_SOURCES = {"tlony": {"mode": "official"},
               "roboflow_pedlight": {"mode": "regroup_trainval", "val_frac": 0.15},
               "uci_pedsignals": {"mode": "regroup_trainval", "val_frac": 0.15},
               "rf_pedtl": {"mode": "regroup_trainval", "val_frac": 0.15}}
VERSIONS = {"v1": ["tlony", "roboflow_pedlight"],
            "v2": ["tlony", "roboflow_pedlight", "uci_pedsignals", "rf_pedtl"]}
# Classes each source actually annotates. Absence of a box for any OTHER class is "unknown", not
# background: a trainer must mask those class losses (e.g. Roboflow images contain unlabeled vehicle
# signals and countdown displays). ped_countdown boxes exist only in rf_pedtl (v2).
ANNOTATED_CLASSES = {"tlony": ["ped_go", "ped_stop", "ped_unknown", "veh_red", "veh_yellow", "veh_green",
                               "veh_unknown"],
                     "roboflow_pedlight": ["ped_go", "ped_stop"],
                     "uci_pedsignals": ["ped_go", "ped_stop"],
                     "rf_pedtl": ["ped_go", "ped_stop", "ped_countdown"]}


def nested_same_class(boxes: list[dict]) -> int:
    """Pairs of same-class boxes where one contains the other's centre (housing + lamp double boxes)."""
    n = 0
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a["target"] == b["target"] and (
                    (abs(b["xc"] - a["xc"]) <= a["w"] / 2 and abs(b["yc"] - a["yc"]) <= a["h"] / 2) or
                    (abs(a["xc"] - b["xc"]) <= b["w"] / 2 and abs(a["yc"] - b["yc"]) <= b["h"] / 2)):
                n += 1
    return n


def resolve_nested(boxes: list[dict], policy: str) -> list[dict]:
    """Optionally collapse same-class nested pairs: 'outer' keeps the housing-level box (TLoNY-like
    granularity), 'inner' keeps the lamp-level box. 'keep' (default) leaves source labels untouched."""
    if policy == "keep":
        return boxes
    drop = set()
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes):
            if i != j and a["target"] == b["target"] and a["w"] * a["h"] > b["w"] * b["h"] and                     abs(b["xc"] - a["xc"]) <= a["w"] / 2 and abs(b["yc"] - a["yc"]) <= a["h"] / 2:
                drop.add(j if policy == "outer" else i)
    return [b for k, b in enumerate(boxes) if k not in drop]


def ptl_eval_keys(samples) -> tuple[set, set]:
    """Leak groups and lower-case file stems of PTL validation/test photos (the image-level eval set)."""
    ev = samples[(samples["dataset"] == "ptl") & samples["split_official"].isin(["validation", "test"])]
    return set(ev["leak_group"]), {Path(r).stem.lower() for r in ev["image_rel"]}


def build_detection(samples, objects, onto, seed, nested_policy="keep", sources=tuple(VERSIONS["v1"])):
    rows, boxes = [], []
    objs_by_uid = {u: g.sort_values("idx").to_dict("records") for u, g in objects.groupby("uid")}
    det = samples[samples["dataset"].isin(sources)].copy()
    det = assign(det, {k: DET_SOURCES[k] for k in sources}, seed)
    mappers = {ds: SignalMapper(onto, ds) for ds in sources}
    # a box-labelled copy of a PTL eval photo must never train the detector that PTL evaluates:
    # match by leak group (pixels) and, for the PTL-derived Roboflow set, by original file name too
    ptl_groups, ptl_stems = ptl_eval_keys(samples) if "rf_pedtl" in sources else (set(), set())
    for r in det.to_dict("records"):
        src = objs_by_uid.get(r["uid"], [])
        tgt, class_reason = mappers[r["dataset"]].map_image(src)
        n_nested = nested_same_class(tgt)
        tgt = resolve_nested(tgt, nested_policy)
        status, reason = r["status"], ""
        if r["label_status"] != "ok":
            status, reason = "excluded_label", f"label_status={r['label_status']}"
        elif not r["readable"]:
            status, reason = "excluded_unreadable", r["error"]
        elif class_reason:
            status, reason = "excluded_class", class_reason
        elif status == "excluded_leak":
            reason = r["split_reason"]
        elif r["split"] in ("train", "val") and (
                r["leak_group"] in ptl_groups or
                roboflow_source_stem(Path(r["image_rel"]).stem).lower() in ptl_stems):
            status, reason = "excluded_leak", "same photo as a PTL validation/test image"
        rows.append({
            "sample_id": r["uid"], "dataset": r["dataset"], "original_image": r["image_rel"],
            "original_annotation": r["ann_rel"], "official_split": r["split_official"],
            "assigned_split": r["split"], "split_reason": r["split_reason"], "status": status,
            "exclusion_reason": reason if status != "included" else "",
            "leak_group": r["leak_group"], "dup_group": r["dup_group"],
            "width": r["width"], "height": r["height"], "luma_bin": r["luma_bin"],
            "labels_original": dumps([{"cls": o["cls_name"], "line": int(o["line"])} for o in src]),
            "labels_target": dumps([{"cls": b["target"], "style": b["style"], "src": b["src_cls"],
                                     "line": b["src_line"]} for b in tgt]),
            "n_target_boxes": len(tgt), "n_nested_same_class_pairs": n_nested,
            "annotated_classes": ";".join(ANNOTATED_CLASSES[r["dataset"]])})
        if status == "included":
            for b in tgt:
                boxes.append({"sample_id": r["uid"], "dataset": r["dataset"], "assigned_split": r["split"],
                              **b, "w_px": b["w"] * r["width"], "h_px": b["h"] * r["height"],
                              "short_px640": min(b["w"] * r["width"], b["h"] * r["height"]) * 640 /
                              max(r["width"], r["height"])})
    return pd.DataFrame(rows), pd.DataFrame(boxes)


def build_ptl(samples, onto, seed):
    rules = onto["traffic_signals"]["image_level"]["ptl"]
    p = samples[samples["dataset"] == "ptl"].copy()
    p = assign(p, {"ptl": {"mode": "official"}}, seed)
    p["clean_eval"] = clean_eval_flag(p)
    out = []
    for r in p.to_dict("records"):
        a = json.loads(r["attrs"])
        rule = rules[a["signal"]]
        out.append({"sample_id": r["uid"], "original_image": r["image_rel"],
                    "original_annotation": f"{r['ann_rel']}#file_name={Path(r['image_rel']).name}",
                    "official_split": r["split_official"], "assigned_split": r["split"],
                    "status": r["status"], "split_reason": r["split_reason"],
                    "clean_eval": bool(r["clean_eval"]), "leak_group": r["leak_group"],
                    "ptl_signal": a["signal"], "ptl_signal_id": a["signal_id"],
                    "target_ped_state": rule.get("target") or "UNMAPPED",
                    "countdown": bool(rule.get("countdown", False)),
                    "mapping_basis": rule.get("basis"), "blocked": a["blocked"],
                    "photographer": a["photographer"]})
    return pd.DataFrame(out)


def export_yolo(reg, man, boxes, onto, link_mode, version="v1"):
    root = OUT / f"yolo_{version}"
    if root.exists():
        assert PREPARED_DIR in root.resolve().parents
        shutil.rmtree(root)   # generated directory only (links/labels); originals are untouched
    used = {}
    inc = man[man["status"] == "included"]
    bx = {u: g.to_dict("records") for u, g in boxes.groupby("sample_id")} if len(boxes) else {}
    lists = {}
    prepared_paths = {}
    for r in inc.to_dict("records"):
        name = safe_name(r["dataset"], r["original_image"])
        img_dst = root / "images" / r["assigned_split"] / name
        lbl_dst = root / "labels" / r["assigned_split"] / (Path(name).stem + ".txt")
        m = link_or_copy(abs_from_rel(r["original_image"], reg), img_dst, link_mode)
        used[m] = used.get(m, 0) + 1
        write_yolo_label(lbl_dst, bx.get(r["sample_id"], []))
        prepared_paths[r["sample_id"]] = (img_dst.relative_to(OUT).as_posix(), lbl_dst.relative_to(OUT).as_posix())
        lists.setdefault(f"{r['assigned_split']}_{r['dataset']}", []).append(img_dst.resolve().as_posix())
    (root / "lists").mkdir(parents=True, exist_ok=True)
    for k, v in lists.items():
        (root / "lists" / f"{k}.txt").write_text("\n".join(sorted(v)) + "\n", encoding="utf-8")
    names = {int(k): v for k, v in onto["traffic_signals"]["classes"].items()}
    splits = {"train": "images/train", "val": "images/val"}
    if (root / "images" / "test").exists():
        splits["test"] = "images/test"
    write_data_yaml(root / "data.yaml", root, splits, names,
                    {"ontology_version": onto["traffic_signals"]["version"],
                     "annotated_classes_by_source": {k: ANNOTATED_CLASSES[k] for k in VERSIONS[version]},
                     "note": ("ped_countdown (2) has no training boxes yet. " if version == "v1" else
                              "ped_countdown (2) boxes come only from rf_pedtl. ") + "ped_go != safe to cross."})
    return used, prepared_paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link-mode", default="hardlink", choices=["hardlink", "symlink", "copy"])
    ap.add_argument("--seed", type=int, default=453)
    ap.add_argument("--nested-policy", default="keep", choices=["keep", "outer", "inner"],
                    help="same-class nested boxes (Roboflow housing+lamp): keep both (default), outer, inner")
    ap.add_argument("--dry-run", action="store_true", help="build manifests only, do not write images/labels")
    ap.add_argument("--version", default="v1", choices=sorted(VERSIONS), help="source set (v1 = original)")
    args = ap.parse_args()
    reg = load_registry()
    onto = load_ontology()
    samples = pd.read_csv(AUDIT_DIR / "samples.csv", dtype={"phash": str})
    objects = pd.read_csv(AUDIT_DIR / "objects.csv")

    man, boxes = build_detection(samples, objects, onto, args.seed, args.nested_policy, VERSIONS[args.version])
    sfx = "" if args.version == "v1" else f"_{args.version}"   # v1 file names unchanged
    ptl = build_ptl(samples, onto, args.seed)
    used = {}
    if not args.dry_run:
        used, paths = export_yolo(reg, man, boxes, onto, args.link_mode, args.version)
        man["prepared_image"] = man["sample_id"].map(lambda u: paths.get(u, ("", ""))[0])
        man["prepared_label"] = man["sample_id"].map(lambda u: paths.get(u, ("", ""))[1])
    write_manifest(man, OUT / f"manifest_detection{sfx}.csv")
    write_manifest(boxes, OUT / f"manifest_boxes{sfx}.csv")
    write_manifest(ptl, OUT / f"manifest_ptl_image_level{sfx}.csv")

    stats = {
        "nested_policy": args.nested_policy,
        "link_modes_used": used,
        "nested_same_class_pairs": man[man["status"] == "included"].groupby("dataset").agg(
            images_with_nested=("n_nested_same_class_pairs", lambda x: int((x > 0).sum())),
            pairs=("n_nested_same_class_pairs", "sum")).to_dict("index"),
        "images_by_status": man.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_dict("index"),
        "exclusion_reasons": man[man["status"] != "included"].groupby(["dataset", "exclusion_reason"]).size()
                               .rename("n").reset_index().to_dict("records"),
        "included_images_by_split": man[man["status"] == "included"].groupby(["dataset", "assigned_split"])
                                       .size().unstack(fill_value=0).to_dict("index"),
        "boxes_by_class_split": boxes.groupby(["target", "assigned_split"]).size().unstack(fill_value=0)
                                     .to_dict("index") if len(boxes) else {},
        "boxes_by_class_dataset": boxes.groupby(["target", "dataset"]).size().unstack(fill_value=0)
                                       .to_dict("index") if len(boxes) else {},
        "boxes_by_style": boxes.groupby(["target", "style"], dropna=False).size().rename("n").reset_index()
                               .fillna("n/a").to_dict("records") if len(boxes) else [],
        "box_short_side_px640_quantiles_by_dataset": {
            ds: {str(q): round(float(v), 1) for q, v in g["short_px640"].quantile([.1, .25, .5, .75, .9]).items()}
            for ds, g in boxes.groupby("dataset")} if len(boxes) else {},
        "ptl_image_level": {
            "by_split_status": ptl.groupby(["official_split", "status"]).size().unstack(fill_value=0).to_dict("index"),
            "clean_eval_counts": ptl[ptl["official_split"] != "train"].groupby(["official_split", "clean_eval"])
                                   .size().unstack(fill_value=0).to_dict("index"),
            "target_counts": ptl.groupby(["target_ped_state", "official_split"]).size().unstack(fill_value=0)
                                .to_dict("index")},
    }
    (OUT / f"stats{sfx}.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    main()
