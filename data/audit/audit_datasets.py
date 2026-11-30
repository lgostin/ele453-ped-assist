"""Phase 1 dataset audit.

Parses every included dataset, fully decodes every photograph and mask, validates
annotations, finds exact / near duplicates and cross-split / cross-dataset leakage, and
writes machine-readable results to reports/audit/.

Usage (from the project root):
    python scripts/audit_datasets.py                 # full audit (cached image scan)
    python scripts/audit_datasets.py --datasets ptl tlony
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import AUDIT_DIR, abs_from_rel, dataset_dir, ensure_dir, load_registry  # noqa: E402
from data.audit.dedup import find_duplicates, group_split_conflicts, leakage_summary  # noqa: E402
from data.audit.imagescan import parse_hist, scan_images, scan_masks  # noqa: E402
from data.adapters.parsers import parse_dataset, sequence_key  # noqa: E402
from data.audit.validate import validate_images, validate_masks, validate_objects  # noqa: E402

LUMA_BINS = [-1, 50, 90, 150, 256]
LUMA_NAMES = ["dark", "dim", "normal", "bright"]


def ampel_sql_stats(reg) -> dict:
    """Count rows in the Ampel-Pilot SQL dump without a database (images are absent)."""
    f = dataset_dir(reg, "ampel_pilot") / "database" / "ampelpilot_data.sql"
    if not f.exists():
        return {}
    txt = f.read_text(encoding="utf-8", errors="replace")
    out = {}
    for table in ("images", "objects"):
        rows = 0
        for m in re.finditer(rf"INSERT INTO `{table}` VALUES (.*?);\n", txt, re.S):
            rows += len(re.findall(r"\),\(", m.group(1))) + 1
        out[f"sql_rows_{table}"] = rows
    imgs = sum(1 for p in (dataset_dir(reg, "ampel_pilot")).rglob("*")
               if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out["image_files_present"] = imgs
    return out


def dataset_summary(key, cfg, s: pd.DataFrame, o: pd.DataFrame, seg: pd.DataFrame, issues: pd.DataFrame) -> dict:
    photos = s[s["task"] != "unlabeled"]
    d = {"name": cfg["name"], "task": cfg["task"], "license": cfg.get("license", ""),
         "provenance": cfg.get("provenance", ""),
         "n_image_files": int(len(s)), "n_annotated_photos": int(len(photos)),
         "n_unlabeled_photos": int((s["task"] == "unlabeled").sum()),
         "n_unreadable": int((~s["readable"].astype(bool)).sum()),
         "label_status": s["label_status"].value_counts().to_dict(),
         "split_counts": photos["split_official"].value_counts().to_dict(),
         "formats": s["format"].value_counts().to_dict(),
         "exif_rotated": int((s["exif_orientation"].fillna(1) != 1).sum()),
         "resolutions_top": {f"{int(w)}x{int(h)}": int(n) for (w, h), n in
                             s.groupby(["width", "height"]).size().sort_values(ascending=False).head(8).items()},
         "n_distinct_resolutions": int(s.groupby(["width", "height"]).ngroups),
         "aspect_ratio_quantiles": {str(q): round(float(v), 3) for q, v in
                                    (s["width"] / s["height"]).quantile([0, .05, .5, .95, 1]).items()},
         "luma_bins": s["luma_bin"].value_counts().to_dict(),
         "issues_by_code": issues.groupby(["severity", "code"]).size().rename("n").reset_index()
                                 .to_dict("records") if len(issues) else []}
    if len(o):
        d["n_boxes"] = int(len(o))
        d["boxes_per_image"] = {"mean": round(float(o.groupby("uid").size().mean()), 2),
                                "max": int(o.groupby("uid").size().max())}
        d["class_counts"] = o["cls_name"].value_counts().to_dict()
        d["box_px640_short_side_quantiles"] = {
            str(q): round(float(v), 1) for q, v in
            np.minimum(o["w_px640"], o["h_px640"]).quantile([.05, .25, .5, .75, .95]).items()}
        d["box_native_short_side_quantiles"] = {
            str(q): round(float(v), 1) for q, v in
            np.minimum(o["w_px"], o["h_px"]).quantile([.05, .25, .5, .75, .95]).items()}
    if key == "ptl":
        a = pd.DataFrame([json.loads(x) for x in photos["attrs"]])
        d["class_counts"] = a["signal"].value_counts().to_dict()
        d["blocked_counts"] = a["blocked"].value_counts().to_dict()
        d["photographer_counts"] = a["photographer"].value_counts().to_dict()
        d["heading_deg_quantiles"] = {str(q): round(float(v), 1) for q, v in
                                      a["heading_deg"].quantile([0, .05, .5, .95, 1]).items()}
    if key == "walkscapes" and len(seg):
        names = cfg["class_names"]
        pix = {}
        pres = {}
        for h in seg["m_hist"]:
            hh = parse_hist(h)
            tot = sum(hh.values())
            for v, c in hh.items():
                pix[v] = pix.get(v, 0) + c
                if c / tot >= 0.0005:   # present = at least 0.05% of image area
                    pres[v] = pres.get(v, 0) + 1
        tot = sum(pix.values())
        d["class_pixel_frac"] = {names.get(k, str(k)): round(v / tot, 5) for k, v in sorted(pix.items())}
        d["class_image_presence"] = {names.get(k, str(k)): v for k, v in sorted(pres.items())}
    if key == "indian_footpath" and len(seg):
        hists = [parse_hist(h) for h in seg["m_hist"]]
        d["severity_counts"] = pd.Series([json.loads(a)["severity"] for a in s["attrs"]]).value_counts().to_dict()
        d["mask_value_sets"] = pd.Series([str(sorted(h)) for h in hists]).value_counts().head(8).to_dict()
        # damage = values >= 128; values 1-9 and 247-254 are resampling noise at polygon edges
        fg = pd.Series([sum(c for v, c in h.items() if v >= 128) / max(sum(h.values()), 1) for h in hists])
        d["damage_frac_quantiles"] = {str(q): round(float(v), 4) for q, v in fg.quantile([0, .25, .5, .75, 1]).items()}
    if key == "project_sidewalk":
        a = pd.DataFrame([json.loads(x) for x in s["attrs"]])
        d["tag_counts"] = a["tags"].explode().value_counts().to_dict()
        d["tags_per_image"] = a["tags"].map(len).value_counts().sort_index().to_dict()
        d["city_counts"] = s["condition"].value_counts().to_dict()
        d["point_xy_median"] = [round(float(a["x"].median()), 3), round(float(a["y"].median()), 3)]
    if key == "fpv" and len(seg):
        d["condition_counts"] = seg["condition"].value_counts().to_dict()
        d["fg_frac_quantiles"] = {str(q): round(float(v), 3) for q, v in
                                  seg["m_fg_frac"].quantile([0, .05, .5, .95, 1]).items()}
        d["n_empty_masks"] = int((seg["m_fg_frac"] == 0).sum())
        d["n_real_videos"] = int(seg.loc[seg["condition"].str.startswith("real"), "group_hint"].nunique())
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", help="subset of dataset keys (default: all included)")
    ap.add_argument("--group-thresh", type=int, default=6, help="pHash Hamming distance merged into a group")
    ap.add_argument("--report-thresh", type=int, default=10, help="pHash distance reported for inspection")
    ap.add_argument("--seq-gap", type=int, default=2, help="max frame-number gap for sequence links")
    ap.add_argument("--seq-dist", type=int, default=16, help="max pHash distance for sequence links")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=AUDIT_DIR)
    args = ap.parse_args()

    reg = load_registry()
    keys = args.datasets or [k for k, v in reg["datasets"].items() if v.get("include")]
    out = ensure_dir(args.out)

    S, O, I = [], [], []
    for k in keys:
        s, o, i = parse_dataset(reg, k)
        print(f"[parse] {k}: {len(s)} images, {len(o)} boxes, {len(i)} parse issues", flush=True)
        S += s
        O += o
        I += i
    samples = pd.DataFrame(S)
    objects = pd.DataFrame(O)
    samples["image_abs"] = [str(abs_from_rel(r, reg)) for r in samples["image_rel"]]
    samples["mask_abs"] = [str(abs_from_rel(r, reg)) if (f == "mask" and r) else ""
                           for r, f in zip(samples["ann_rel"], samples["ann_format"])]

    scan = scan_images(samples["image_abs"].tolist(), out / "cache" / "image_scan.csv", args.workers)
    keep = ["readable", "error", "file_bytes", "sha256", "format", "mode", "raw_w", "raw_h",
            "exif_orientation", "width", "height", "mean_luma", "phash"]
    samples = samples.join(scan[keep], on="image_abs")
    samples["luma_bin"] = pd.cut(samples["mean_luma"], LUMA_BINS, labels=LUMA_NAMES).astype(str)

    kinds = {"walkscapes": "walkscapes", "fpv": "binary", "indian_footpath": "index"}
    mask_items = [(m, kinds[d]) for m, d in zip(samples["mask_abs"], samples["dataset"]) if m]
    mscan = scan_masks(mask_items, out / "cache" / "mask_scan.csv", args.workers) if mask_items else pd.DataFrame()

    issues = I + validate_images(samples)
    objects, oi = validate_objects(objects, samples)
    issues += oi
    seg = pd.DataFrame()
    if len(mscan):
        seg, mi = validate_masks(samples, mscan)
        issues += mi

    pairs, samples = find_duplicates(samples, args.group_thresh, args.report_thresh, seq_key=sequence_key,
                                     seq_gap=args.seq_gap, seq_dist=args.seq_dist)
    for p in pairs[pairs["grouped"]].itertuples() if len(pairs) else []:
        if p.kind == "sequence" and p.split_official_a == p.split_official_b:
            continue
        same_ds = p.dataset_a == p.dataset_b
        if p.split_official_a != p.split_official_b or not same_ds:
            issues.append({"dataset": p.dataset_a if same_ds else f"{p.dataset_a}+{p.dataset_b}",
                           "uid": p.uid_a, "path": p.uid_b, "severity": "warning",
                           "code": "cross_split_duplicate" if same_ds else "cross_dataset_duplicate",
                           "detail": f"{p.kind} d={p.dist} {p.split_official_a} vs {p.split_official_b}"})
    if len(pairs):
        pairs = pairs[(pairs["kind"] != "sequence") | (pairs["split_official_a"] != pairs["split_official_b"])]
    issues = pd.DataFrame(issues)

    # derived mask-identity groups (FPV synthetic weather variants may share masks)
    if len(seg) and "m_mask_hash" in seg:
        fpv = seg[seg["dataset"] == "fpv"]
        mh = fpv.groupby("m_mask_hash")["condition"].agg(lambda x: tuple(sorted(x)))
        multi = mh[mh.map(len) > 1]
        (multi.map(lambda t: " + ".join(t)).value_counts().rename("n_mask_groups")
         .to_csv(out / "fpv_shared_mask_groups.csv"))

    summary = {}
    for k in keys:
        s = samples[samples["dataset"] == k]
        o = objects[objects["dataset"] == k] if len(objects) else objects
        sg = seg[seg["dataset"] == k] if len(seg) else seg
        ii = issues[issues["dataset"] == k] if len(issues) else issues
        summary[k] = dataset_summary(k, reg["datasets"][k], s, o, sg, ii)
    summary["ampel_pilot"] = {"name": reg["datasets"]["ampel_pilot"]["name"], "included": False,
                              "exclude_reason": reg["datasets"]["ampel_pilot"]["exclude_reason"],
                              **ampel_sql_stats(reg)}
    summary["_global"] = {
        "group_thresh": args.group_thresh, "report_thresh": args.report_thresh,
        "seq_gap": args.seq_gap, "seq_dist": args.seq_dist,
        "pairs_by_kind": pairs.groupby("kind").size().to_dict() if len(pairs) else {},
        "n_photos": int(len(samples)),
        "n_dup_pairs_grouped": int(pairs["grouped"].sum()) if len(pairs) else 0,
        "pair_distance_hist": pairs["dist"].value_counts().sort_index().to_dict() if len(pairs) else {},
        "n_leak_groups_multi_split": int(len(group_split_conflicts(samples))),
    }

    samples.drop(columns=["image_abs"]).to_csv(out / "samples.csv", index=False)
    if len(objects):
        objects.to_csv(out / "objects.csv", index=False)
    if len(seg):
        # reindex: index masks (IndianFootpath) have no binary-mask columns, binary masks no histogram
        seg.reindex(columns=["uid", "dataset", "split_official", "condition", "m_width", "m_height", "m_mode",
                             "m_hist", "m_fg_frac", "m_ambiguous_frac", "m_mask_hash"]).to_csv(out / "masks.csv", index=False)
    issues.to_csv(out / "issues.csv", index=False)
    pairs.to_csv(out / "dup_pairs.csv", index=False)
    leakage_summary(pairs).to_csv(out / "leakage_summary.csv", index=False)
    group_split_conflicts(samples, "dup_group").to_csv(out / "dup_group_conflicts.csv", index=False)
    group_split_conflicts(samples, "leak_group").to_csv(out / "leak_group_conflicts.csv", index=False)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print("[done] issues by dataset/severity:")
    if len(issues):
        print(issues.groupby(["dataset", "severity", "code"]).size().to_string())
    print(f"[done] outputs in {out}")


if __name__ == "__main__":
    main()
