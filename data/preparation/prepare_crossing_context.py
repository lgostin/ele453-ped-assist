"""Prepare Model 1 (crossing context) training data in three interchangeable views.

Inputs : reports/audit/samples.csv + objects.csv, configs/datasets/ontology.yaml
Outputs: prepared/crossing_context/
           manifest_presence.csv     image-level crosswalk presence 1 / 0 / unknown (+ evidence)
           manifest_segmentation.csv
           manifest_detection.csv
           manifest_centerline.csv   PTL zebra midline endpoints (coordinate regression)
           seg_v1/images|masks/{split}/   hard-linked photos + binary PNG masks (0 bg, 1 crosswalk, 255 ignore)
           det_v1/images|labels/{split}/  hard-linked photos + YOLO 'crosswalk' boxes
           */lists/{split}_{strict|all}.txt
               strict = only sources whose background is exhaustively labelled (no unlabeled crosswalks)
               all    = strict + FPV (only the approached crosswalk is masked: background NOT reliable)
           stats.json

    python scripts/prepare_crossing_context.py [--link-mode hardlink] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import AUDIT_DIR, PREPARED_DIR, abs_from_rel, dumps, load_registry  # noqa: E402
from data.preparation.export import link_or_copy, safe_name, write_data_yaml, write_manifest  # noqa: E402
from data.preparation.export import yolo_line  # noqa: E402
from data.preparation.ontology import load_ontology  # noqa: E402
from data.preparation.splits import assign, clean_eval_flag  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = PREPARED_DIR / "crossing_context"
ZEBRA, VOID = 10, 255
PRESENT_FRAC = 0.0005      # >= 0.05 % of the image = crosswalk present
NEG_MAX_VOID = 0.10        # a negative needs < 10 % unlabeled (void) pixels
MIN_BOX_FRAC = 0.0005      # derived component boxes smaller than this are dropped

POLICIES = {
    "walkscapes": {"mode": "official"},
    "ptl": {"mode": "official"},
    "ceymo": {"mode": "regroup_trainval", "val_frac": 0.15},
    "fpv": {"mode": "generate", "fracs": {"train": 0.4, "val": 0.3, "test": 0.3}, "stratify": "condition",
            "train_only_if": lambda r: not str(r["condition"]).startswith("real")},
}


def mask_to_binary(mask_path: str, dataset: str) -> np.ndarray:
    m = np.asarray(Image.open(mask_path).convert("L"))
    if dataset == "walkscapes":
        out = np.zeros(m.shape, np.uint8)
        out[m == ZEBRA] = 1
        out[m == VOID] = 255
        return out
    return (m >= 128).astype(np.uint8)     # FPV: JPEG-compressed 0/255 mask


def component_boxes(binary: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Normalized (xc, yc, w, h) of crosswalk components after a small closing (joins occlusion gaps)."""
    h, w = binary.shape
    k = max(3, int(round(0.01 * min(h, w))))
    fg = cv2.morphologyEx((binary == 1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area / (h * w) >= MIN_BOX_FRAC:
            out.append(((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
    return out


def process_mask(job: tuple[str, str, str, str]) -> dict:
    uid, dataset, mask_path, out_png = job
    b = mask_to_binary(mask_path, dataset)
    total = b.size
    lower = b[b.shape[0] // 2:]
    rec = {"uid": uid, "crosswalk_frac": float((b == 1).sum() / total),
           "crosswalk_frac_lower_half": float((lower == 1).sum() / lower.size),
           "void_frac": float((b == 255).sum() / total), "boxes": component_boxes(b)}
    if out_png:
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(b).save(out_png, optimize=True)
    return rec


def presence(row) -> tuple[str, str]:
    ds = row["dataset"]
    if ds == "fpv":
        return ("1", "fpv mask (approached crosswalk)") if row["crosswalk_frac"] > 0 else ("unknown", "empty fpv mask")
    if ds == "walkscapes":
        f = row["crosswalk_frac"]
        if f >= PRESENT_FRAC:
            return "1", f"walkscapes zebra {f:.4f}"
        if f == 0 and row["void_frac"] < NEG_MAX_VOID:
            return "0", f"walkscapes dense labels, zebra=0, void={row['void_frac']:.3f}"
        return "unknown", f"walkscapes zebra {f:.5f} below threshold or void {row['void_frac']:.3f}"
    if ds == "ptl":
        return "1", "ptl zebra midline annotated"
    if ds == "ceymo":
        return ("1", "ceymo pedestrian_crossing box") if row["n_pc"] > 0 else \
            ("0", "ceymo: no pedestrian_crossing box (ASSUMES exhaustive marking labels)")
    return "unknown", "crosswalks not annotated"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link-mode", default="hardlink", choices=["hardlink", "symlink", "copy"])
    ap.add_argument("--seed", type=int, default=453)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    reg = load_registry()
    onto = load_ontology()
    samples = pd.read_csv(AUDIT_DIR / "samples.csv", dtype={"phash": str})
    objects = pd.read_csv(AUDIT_DIR / "objects.csv")

    s = samples[samples["dataset"].isin(POLICIES) & (samples["task"] != "unlabeled")].copy()
    s = assign(s, POLICIES, args.seed)
    s["clean_eval"] = clean_eval_flag(s)
    pc = objects[(objects["dataset"] == "ceymo") & (objects["cls_name"] == "pedestrian_crossing")]
    s["n_pc"] = s["uid"].map(pc.groupby("uid").size()).fillna(0).astype(int)
    s["viewpoint"] = np.where(s["dataset"] == "ceymo", "vehicle", "pedestrian")
    s["domain"] = np.where(s["condition"].astype(str).str.startswith("synthetic"), "synthetic", "real")
    s["background_reliable"] = s["dataset"].isin(["walkscapes", "ceymo"])

    for d in ("seg_v1", "det_v1"):
        if (OUT / d).exists():
            assert PREPARED_DIR in (OUT / d).resolve().parents
            shutil.rmtree(OUT / d)     # generated links/labels/masks only

    # ---- masks: stats, derived boxes, binary PNGs (only for split-assigned, included samples)
    seg = s[s["ann_format"] == "mask"]
    jobs = []
    for r in seg.to_dict("records"):
        out_png = ""
        if r["status"] == "included":
            out_png = str(OUT / "seg_v1" / "masks" / r["split"] /
                          (Path(safe_name(r["dataset"], r["image_rel"])).stem + ".png"))
        jobs.append((r["uid"], r["dataset"], str(abs_from_rel(r["ann_rel"], reg)), out_png))
    print(f"[masks] processing {len(jobs)} masks", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        mres = {m["uid"]: m for m in ex.map(process_mask, jobs, chunksize=8)}
    for col in ("crosswalk_frac", "crosswalk_frac_lower_half", "void_frac"):
        s[col] = s["uid"].map(lambda u: mres[u][col] if u in mres else np.nan)
    pres = s.apply(presence, axis=1)
    s["crosswalk_present"] = [p[0] for p in pres]
    s["presence_evidence"] = [p[1] for p in pres]

    base_cols = ["uid", "dataset", "image_rel", "ann_rel", "split_official", "split", "split_reason", "status",
                 "clean_eval", "leak_group", "viewpoint", "domain", "condition", "luma_bin", "width", "height"]
    ren = {"uid": "sample_id", "image_rel": "original_image", "ann_rel": "original_annotation",
           "split_official": "official_split", "split": "assigned_split"}
    write_manifest(s[base_cols + ["crosswalk_present", "presence_evidence", "crosswalk_frac",
                                  "crosswalk_frac_lower_half", "void_frac", "n_pc", "background_reliable"]]
                   .rename(columns=ren), OUT / "manifest_presence.csv")

    # ---- centerline (PTL)
    ptl = s[s["dataset"] == "ptl"]
    cl = pd.DataFrame([{**{k: r[k] for k in base_cols}, **{k: json.loads(r["attrs"])[k] for k in
                       ("x1n", "y1n", "x2n", "y2n", "heading_deg", "blocked", "signal")}}
                       for r in ptl.to_dict("records")]).rename(columns=ren)
    write_manifest(cl, OUT / "manifest_centerline.csv")

    # ---- segmentation + detection exports
    lists = {"seg_v1": {}, "det_v1": {}}
    seg_rows, det_rows = [], []
    inc = s[s["status"] == "included"]
    for r in inc.to_dict("records"):
        name = safe_name(r["dataset"], r["image_rel"])
        src = abs_from_rel(r["image_rel"], reg)
        tier = "strict" if r["background_reliable"] else "partial"
        if r["dataset"] in ("walkscapes", "fpv"):
            dst = OUT / "seg_v1" / "images" / r["split"] / name
            link_or_copy(src, dst, args.link_mode)
            mpng = OUT / "seg_v1" / "masks" / r["split"] / (Path(name).stem + ".png")
            seg_rows.append({"sample_id": r["uid"], "dataset": r["dataset"], "original_image": r["image_rel"],
                             "original_annotation": r["ann_rel"], "assigned_split": r["split"], "tier": tier,
                             "prepared_image": dst.relative_to(OUT).as_posix(),
                             "prepared_mask": mpng.relative_to(OUT).as_posix(),
                             "crosswalk_frac": r["crosswalk_frac"], "condition": r["condition"]})
            lists["seg_v1"].setdefault((r["split"], tier), []).append(dst.resolve().as_posix())
        if r["dataset"] in ("walkscapes", "fpv", "ceymo"):
            if r["dataset"] == "ceymo":
                o = pc[pc["uid"] == r["uid"]]
                boxes = [(b.xc, b.yc, b.w, b.h) for b in o.itertuples()]
                how = "source boxes: pedestrian_crossing"
            else:
                boxes = mres[r["uid"]]["boxes"]
                how = "derived: mask connected components"
            dst = OUT / "det_v1" / "images" / r["split"] / name
            link_or_copy(src, dst, args.link_mode)
            lbl = OUT / "det_v1" / "labels" / r["split"] / (Path(name).stem + ".txt")
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("".join(yolo_line(0, *b) + "\n" for b in boxes), encoding="utf-8")
            det_rows.append({"sample_id": r["uid"], "dataset": r["dataset"], "original_image": r["image_rel"],
                             "original_annotation": r["ann_rel"], "assigned_split": r["split"], "tier": tier,
                             "box_source": how, "n_boxes": len(boxes), "boxes": dumps([list(map(lambda v: round(v, 6), b)) for b in boxes]),
                             "prepared_image": dst.relative_to(OUT).as_posix(),
                             "prepared_label": lbl.relative_to(OUT).as_posix(), "viewpoint": r["viewpoint"]})
            lists["det_v1"].setdefault((r["split"], tier), []).append(dst.resolve().as_posix())

    for d, ls in lists.items():
        (OUT / d / "lists").mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            strict = sorted(ls.get((split, "strict"), []))
            allp = sorted(strict + ls.get((split, "partial"), []))
            (OUT / d / "lists" / f"{split}_strict.txt").write_text("\n".join(strict) + "\n", encoding="utf-8")
            (OUT / d / "lists" / f"{split}_all.txt").write_text("\n".join(allp) + "\n", encoding="utf-8")
    for tier in ("strict", "all"):
        write_data_yaml(OUT / "det_v1" / f"data_{tier}.yaml", OUT / "det_v1",
                        {"train": f"lists/train_{tier}.txt", "val": f"lists/val_{tier}.txt",
                         "test": f"lists/test_{tier}.txt"}, {0: "crosswalk"},
                        {"note": "strict excludes FPV (unlabeled non-target crosswalks in background)"})
    write_manifest(pd.DataFrame(seg_rows), OUT / "manifest_segmentation.csv")
    write_manifest(pd.DataFrame(det_rows), OUT / "manifest_detection.csv")

    inc = s[s["status"] == "included"]
    stats = {
        "status_by_dataset": s.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_dict("index"),
        "presence_by_dataset_split": inc.groupby(["dataset", "split", "crosswalk_present"]).size()
                                        .rename("n").reset_index().to_dict("records"),
        "presence_totals_by_split": inc.groupby(["split", "crosswalk_present"]).size().unstack(fill_value=0)
                                       .to_dict("index"),
        "clean_eval": s[s["split_official"].isin(["val", "validation", "test"])]
                       .groupby(["dataset", "split_official", "clean_eval"]).size().rename("n").reset_index()
                       .to_dict("records"),
        "fpv_split_by_condition": inc[inc["dataset"] == "fpv"].groupby(["condition", "split"]).size()
                                     .unstack(fill_value=0).to_dict("index"),
        "fpv_real_videos_by_split": inc[(inc["dataset"] == "fpv") & (inc["domain"] == "real")]
                                       .groupby("split")["group_hint"].nunique().to_dict(),
        "seg_images_by_split_tier": pd.DataFrame(seg_rows).groupby(["assigned_split", "tier"]).size()
                                      .unstack(fill_value=0).to_dict("index") if seg_rows else {},
        "det_images_by_split_tier": pd.DataFrame(det_rows).groupby(["assigned_split", "tier"]).size()
                                      .unstack(fill_value=0).to_dict("index") if det_rows else {},
        "det_boxes_by_dataset": pd.DataFrame(det_rows).groupby("dataset")["n_boxes"].agg(["sum", "mean"])
                                  .round(2).to_dict("index") if det_rows else {},
        "walkscapes_crosswalk_frac_quantiles_positive": {
            str(q): round(float(v), 4) for q, v in
            inc[(inc["dataset"] == "walkscapes") & (inc["crosswalk_present"] == "1")]["crosswalk_frac"]
            .quantile([.1, .25, .5, .75, .9]).items()},
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("status_by_dataset", "presence_totals_by_split",
                                            "seg_images_by_split_tier", "det_images_by_split_tier",
                                            "fpv_real_videos_by_split", "det_boxes_by_dataset")}, indent=1))


if __name__ == "__main__":
    main()
