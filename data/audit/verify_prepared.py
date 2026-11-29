"""Independent end-to-end check of prepared/ (reads only exported files + manifests).

Checks: every listed image exists and is the same file as its original (hard link) or identical
bytes; every image has a label/mask; YOLO lines parse and class ids are in range; masks contain only
{0,1,255} and match image size; no image appears in two splits; manifests agree with files.
Renders contact sheets of prepared samples into reports/figures/prepared/.

    python scripts/verify_prepared.py
"""
from __future__ import annotations

import filecmp
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import PREPARED_DIR, REPORTS_DIR, abs_from_rel, ensure_dir, load_registry  # noqa: E402
from data.adapters.parsers import parse_yolo_text  # noqa: E402
from data.audit.viz import caption, grid, load_oriented, draw_boxes, overlay_mask, _fit  # noqa: E402

FIG = REPORTS_DIR / "figures" / "prepared"


def check_yolo_tree(root: Path, nc: int, manifest: pd.DataFrame, reg, label_col="prepared_label") -> dict:
    errs, seen, counts = [], {}, {}
    for img in sorted((root / "images").rglob("*")):
        if not img.is_file():
            continue
        split = img.parent.name
        if img.name in seen:
            errs.append(f"{img.name} in {seen[img.name]} and {split}")
        seen[img.name] = split
        lbl = root / "labels" / split / (img.stem + ".txt")
        if not lbl.exists():
            errs.append(f"missing label {lbl}")
            continue
        objs, probs = parse_yolo_text(lbl.read_text(encoding="utf-8"), nc)
        errs += [f"{lbl.name}: {c} {d}" for c, d in probs]
        for o in objs:
            if not (0 < o["w"] <= 1 and 0 < o["h"] <= 1 and 0 <= o["xc"] <= 1 and 0 <= o["yc"] <= 1):
                errs.append(f"{lbl.name}: bad box {o}")
            counts[(split, o["cls_id"])] = counts.get((split, o["cls_id"]), 0) + 1
    # manifest <-> files and original identity
    inc = manifest[manifest.get("status", pd.Series("included", index=manifest.index)) == "included"] \
        if "status" in manifest else manifest
    n_same = 0
    for r in inc.to_dict("records"):
        p = root.parent / r["prepared_image"]
        o = abs_from_rel(r["original_image"], reg)
        if not p.exists():
            errs.append(f"manifest image missing {p}")
            continue
        if os.path.samefile(p, o) or filecmp.cmp(p, o, shallow=False):
            n_same += 1
        else:
            errs.append(f"prepared image differs from original: {p}")
    if len(inc) != len(seen):
        errs.append(f"manifest included={len(inc)} but files={len(seen)}")
    return {"n_images": len(seen), "n_identical_to_original": n_same, "errors": errs[:50],
            "n_errors": len(errs), "box_counts": {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())}}


def check_masks(manifest: pd.DataFrame, base: Path) -> dict:
    errs = []
    vals = set()
    for r in manifest.to_dict("records"):
        m = Image.open(base / r["prepared_mask"])
        im = Image.open(base / r["prepared_image"])
        if m.size != im.size:
            errs.append(f"size {r['prepared_mask']} {m.size} vs {im.size}")
        u = set(np.unique(np.asarray(m)).tolist())
        vals |= u
        if not u <= {0, 1, 255}:
            errs.append(f"values {r['prepared_mask']} {sorted(u)}")
    return {"n_masks": len(manifest), "mask_values_seen": sorted(vals), "n_errors": len(errs), "errors": errs[:50]}


def sheet_yolo(root: Path, names: dict, title: str, out: Path, n: int = 16, seed: int = 1):
    rng = np.random.default_rng(seed)
    imgs = [p for p in (root / "images").rglob("*") if p.is_file()]
    tiles = []
    for p in rng.choice(imgs, size=min(n, len(imgs)), replace=False):
        p = Path(p)
        lbl = root / "labels" / p.parent.name / (p.stem + ".txt")
        objs, _ = parse_yolo_text(lbl.read_text(encoding="utf-8"), len(names))
        im = _fit(load_oriented(p), 420)
        im = draw_boxes(im, [dict(o, text=names[o["cls_id"]]) for o in objs], width=2)
        tiles.append(caption(im, [f"{p.parent.name}  {p.name[:48]}", f"{len(objs)} boxes"]))
    grid(tiles, 4, title).save(out, quality=88)


def sheet_seg(man: pd.DataFrame, base: Path, out: Path, n: int = 16, seed: int = 1):
    pick = man.sample(min(n, len(man)), random_state=seed)
    tiles = []
    for r in pick.to_dict("records"):
        im = load_oriented(base / r["prepared_image"])
        m = np.asarray(Image.open(base / r["prepared_mask"]).resize(im.size, Image.NEAREST))
        vis = np.asarray(im).astype(np.float32)
        vis[m == 1] = vis[m == 1] * 0.4 + np.array([255, 255, 0]) * 0.6
        vis[m == 255] = vis[m == 255] * 0.4 + np.array([255, 0, 255]) * 0.6
        tiles.append(caption(_fit(Image.fromarray(vis.astype(np.uint8)), 380),
                             [f"{r['assigned_split']} {r['tier']} {r['dataset']}", Path(r['prepared_image']).name[:46]]))
    grid(tiles, 4, "crossing_context seg_v1: yellow=crosswalk(1) magenta=ignore(255)").save(out, quality=88)


def main():
    reg = load_registry()
    ensure_dir(FIG)
    report = {}
    ts = PREPARED_DIR / "traffic_signals"
    names = {int(k): v for k, v in yaml.safe_load((ts / "yolo_v1" / "data.yaml").read_text())["names"].items()}
    report["traffic_signals/yolo_v1"] = check_yolo_tree(ts / "yolo_v1", len(names),
                                                        pd.read_csv(ts / "manifest_detection.csv"), reg)
    sheet_yolo(ts / "yolo_v1", names, "traffic_signals yolo_v1 (prepared labels)", FIG / "traffic_signals_yolo_v1.jpg")
    cc = PREPARED_DIR / "crossing_context"
    report["crossing_context/det_v1"] = check_yolo_tree(cc / "det_v1", 1, pd.read_csv(cc / "manifest_detection.csv"), reg)
    sheet_yolo(cc / "det_v1", {0: "crosswalk"}, "crossing_context det_v1 (prepared labels)", FIG / "crossing_det_v1.jpg")
    segm = pd.read_csv(cc / "manifest_segmentation.csv")
    report["crossing_context/seg_v1"] = check_masks(segm, cc)
    sheet_seg(segm, cc, FIG / "crossing_seg_v1.jpg")
    # split disjointness across views by original image
    for name, f in (("ts", ts / "manifest_detection.csv"), ("cc_presence", cc / "manifest_presence.csv")):
        m = pd.read_csv(f)
        m = m[m["status"] == "included"]
        multi = m.groupby("leak_group")["assigned_split"].nunique()
        report[f"{name}_leak_groups_spanning_splits"] = int((multi > 1).sum())
    (REPORTS_DIR / "verify_prepared.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "box_counts"} if isinstance(v, dict) else v)
                      for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
