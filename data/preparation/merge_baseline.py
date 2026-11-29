#!/usr/bin/env python3
"""Merge the downloaded public datasets into ONE YOLO dataset for Model B.

  python data/preparation/merge_baseline.py --inspect      # show each source's classes + mapping
  python data/preparation/merge_baseline.py                # build <data root>/baseline/merged/
  python data/preparation/merge_baseline.py --link         # symlink images instead of copying

Output layout (what ultralytics expects):
  <data root>/baseline/merged/images/{train,val,test}/<source>__<name>.jpg
  <data root>/baseline/merged/labels/{train,val,test}/<source>__<name>.txt   (cls cx cy w h, 0..1)
  <data root>/baseline/merged/data.yaml       -> pass to models/baseline/train_infra.py
  <data root>/baseline/merged/manifest.csv    -> image, source, split, group, n_boxes

Splitting
  * Roboflow sources keep their own train/valid/test split.
  * Ampel-Pilot has no split and no location info, so images are sorted by
    their database id (= upload order, which groups photos taken together)
    and split in BLOCKS of `block_size` consecutive images. Whole blocks go to
    train/val/test, so near-duplicate photos of the same light don't end up
    on both sides of the split (that would inflate test scores).

Missing labels warning
  Each source labels only some classes (the button set doesn't box signals,
  the signal set doesn't box buttons). An unlabeled object in an image is
  treated as background during training. Images whose boxes were ALL dropped
  by the class mapping are therefore skipped (they may contain unlabeled
  targets); images that were empty in the source are kept as negatives.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import BASELINE_DIR, CONFIG_DIR  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}


# ---------------------------------------------------------------- class mapping
def guess_class(name: str, classes: List[str]) -> Optional[str]:
    toks = set(re.split(r"[^a-z]+", name.lower()))
    n = "_".join(sorted(toks))
    if "button" in n or "pushbutton" in toks or "aps" in toks:
        out = "aps_button"
    elif toks & {"crosswalk", "zebra", "crossing", "crosswalks"}:
        out = "crosswalk"
    elif "traffic" in toks or "vehicle" in toks or "car" in toks:
        out = None                                   # car traffic lights etc.
    elif toks & {"dont", "don", "stop", "red", "hand"}:
        out = "ped_dont_walk"
    elif toks & {"walk", "green", "go", "man"}:
        out = "ped_walk"
    else:
        out = None
    return out if out in classes else None


def build_map(src_names: List[str], user_map: Optional[dict], classes: List[str]) -> Dict[int, int]:
    """source class id -> unified class id (missing = drop)."""
    m: Dict[int, int] = {}
    for i, nm in enumerate(src_names):
        tgt = user_map.get(nm) if user_map is not None else guess_class(nm, classes)
        if tgt is not None:
            if tgt not in classes:
                raise ValueError(f"mapping target {tgt!r} is not in classes {classes}")
            m[i] = classes.index(tgt)
    return m


# ---------------------------------------------------------------- writers
class Writer:
    def __init__(self, out: str, link: bool):
        self.out, self.link = out, link
        self.rows: List[list] = []
        self.counts: Dict[str, Counter] = defaultdict(Counter)
        for s in ("train", "val", "test"):
            os.makedirs(os.path.join(out, "images", s), exist_ok=True)
            os.makedirs(os.path.join(out, "labels", s), exist_ok=True)

    def add_array(self, img, stem_src: str, lines: List[str], source: str, split: str, group: str):
        import cv2
        stem = f"{source}__{stem_src}"
        cv2.imwrite(os.path.join(self.out, "images", split, stem + ".jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(self.out, "labels", split, stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        self.rows.append([f"images/{split}/{stem}.jpg", source, split, group, len(lines)])
        self.counts[split]["images"] += 1
        for ln in lines:
            self.counts[split][int(ln.split()[0])] += 1

    def add(self, img_path: str, lines: List[str], source: str, split: str, group: str):
        stem = f"{source}__{os.path.splitext(os.path.basename(img_path))[0]}"
        ext = os.path.splitext(img_path)[1].lower()
        dst = os.path.join(self.out, "images", split, stem + ext)
        if not os.path.exists(dst):
            if self.link:
                os.symlink(os.path.abspath(img_path), dst)
            else:
                shutil.copy2(img_path, dst)
        with open(os.path.join(self.out, "labels", split, stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        self.rows.append([f"images/{split}/{stem}{ext}", source, split, group, len(lines)])
        self.counts[split]["images"] += 1
        for ln in lines:
            self.counts[split][int(ln.split()[0])] += 1


def remap_lines(lines: List[str], cmap: Dict[int, int]) -> List[str]:
    out = []
    for ln in lines:
        p = ln.split()
        if len(p) < 5:
            continue
        k = int(float(p[0]))
        if k in cmap:
            cx, cy, w, h = (min(max(float(v), 0.0), 1.0) for v in p[1:5])
            if w > 0 and h > 0:
                out.append(f"{cmap[k]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


# ---------------------------------------------------------------- adapters
def zoom_crop(img_path: str, lines: List[str], zmin: float, zmax: float, rng: random.Random):
    """Crop a window 1/z the size of the image around one labelled object.

    Simulates walking up to the object: the object becomes z times larger
    relative to the frame. Boxes are clipped to the crop; a box is kept if at
    least half of its area is inside. Returns (crop_bgr, new_lines).
    """
    import cv2
    im = cv2.imread(img_path)
    H, W = im.shape[:2]
    boxes = [(int(l.split()[0]), *map(float, l.split()[1:5])) for l in lines]
    k, cx, cy, bw, bh = rng.choice(boxes)
    z = rng.uniform(zmin, zmax)
    cw, ch = W / z, H / z
    # put the object somewhere in the middle 60% of the crop, not always dead centre
    ox = cx * W - cw * rng.uniform(0.2, 0.8)
    oy = cy * H - ch * rng.uniform(0.2, 0.8)
    ox = min(max(ox, 0), W - cw); oy = min(max(oy, 0), H - ch)
    x0, y0, x1, y1 = int(ox), int(oy), int(ox + cw), int(oy + ch)
    crop = im[y0:y1, x0:x1]
    out = []
    for k2, a, b, c, d in boxes:
        bx0, by0 = (a - c / 2) * W, (b - d / 2) * H
        bx1, by1 = (a + c / 2) * W, (b + d / 2) * H
        ix0, iy0 = max(bx0, x0), max(by0, y0)
        ix1, iy1 = min(bx1, x1), min(by1, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (ix1 - ix0) * (iy1 - iy0) < 0.5 * (bx1 - bx0) * (by1 - by0):
            continue
        nw, nh = (ix1 - ix0) / (x1 - x0), (iy1 - iy0) / (y1 - y0)
        ncx = ((ix0 + ix1) / 2 - x0) / (x1 - x0)
        ncy = ((iy0 + iy1) / 2 - y0) / (y1 - y0)
        out.append(f"{k2} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
    return crop, out


def _bucket(img_path: str) -> float:
    """Stable 0..1 hash of the original photo name. Roboflow names augmented
    copies '<orig>_jpg.rf.<hash>.jpg', so everything before '.rf.' identifies
    the source photo."""
    import hashlib
    base = os.path.basename(img_path).split(".rf.")[0]
    return int(hashlib.md5(base.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def yolo_names(root: str) -> List[str]:
    y = yaml.safe_load(open(os.path.join(root, "data.yaml")))
    names = y["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def add_yolo_source(src: dict, root: str, classes, w: Optional[Writer]) -> Counter:
    names = yolo_names(root)
    cmap = build_map(names, src.get("map"), classes)
    stats = Counter()
    print(f"  classes: " + ", ".join(
        f"{n} -> {classes[cmap[i]] if i in cmap else 'DROP'}" for i, n in enumerate(names)))
    if w is None:
        return stats
    carve = float(src.get("carve_val", 0.0))
    rng = random.Random(1234)
    for sd in sorted(os.listdir(root)):
        split = SPLIT_ALIASES.get(sd)
        if not split or not os.path.isdir(os.path.join(root, sd, "images")):
            continue
        for img in sorted(glob.glob(os.path.join(root, sd, "images", "*"))):
            if not img.lower().endswith(IMG_EXT):
                continue
            split = SPLIT_ALIASES[sd]
            if carve and split == "train" and _bucket(img) < carve:
                split = "val"   # carved by ORIGINAL photo, so augmented copies stay together
            lab = os.path.join(root, sd, "labels", os.path.splitext(os.path.basename(img))[0] + ".txt")
            raw = open(lab).read().split("\n") if os.path.exists(lab) else []
            raw = [r for r in raw if r.strip()]
            lines = remap_lines(raw, cmap)
            if raw and not lines:
                stats["skipped_all_dropped"] += 1
                continue
            zoom = src.get("zoom")
            if zoom and lines:
                crop, zl = zoom_crop(img, lines, zoom[0], zoom[1], rng)
                stem = os.path.splitext(os.path.basename(img))[0]
                w.add_array(crop, stem + "_zoom", zl, src["name"], split, sd)
                stats["zoomed"] += 1
            else:
                w.add(img, lines, src["name"], split, sd)
            stats[split] += 1
    return stats


def parse_ampel_sql(sql_path: str):
    s = open(sql_path, encoding="latin1").read()

    def table(name):
        out = []
        for m in re.finditer(rf"INSERT INTO `{name}` VALUES (.*?);\n", s, re.S):
            out += re.findall(r"\(([^()]*)\)", m.group(1))
        return [[v.strip().strip("'") for v in row.split(",")] for row in out]

    classes = {int(r[2]): r[1] for r in table("c_classes")}      # label -> name
    images = {int(r[0]): f"{r[1]}.{r[2]}" for r in table("images")}
    objs = defaultdict(list)
    for r in table("objects"):
        objs[int(r[1])].append((classes[int(r[2])], *map(float, r[3:7])))
    return images, objs


def add_ampel_source(src: dict, root: str, classes, w: Optional[Writer], seed: int) -> Counter:
    sqls = glob.glob(os.path.join(root, "**", "ampelpilot_data.sql"), recursive=True)
    if not sqls:
        raise FileNotFoundError(f"ampelpilot_data.sql not found under {root}")
    images, objs = parse_ampel_sql(sqls[0])
    user_map = src.get("map", {"Red": "ped_dont_walk", "Green": "ped_walk"})
    print("  classes: " + ", ".join(f"{k} -> {v}" for k, v in user_map.items()))
    stats = Counter(db_images=len(images), db_boxes=sum(len(v) for v in objs.values()))
    if w is None:
        return stats
    files = {}
    for f in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if f.lower().endswith(IMG_EXT) and "/preview/" not in f.replace("\\", "/"):
            files[os.path.splitext(os.path.basename(f))[0].lower()] = f

    ids = sorted(images)
    bs = int(src.get("block_size", 50))
    blocks = [ids[i:i + bs] for i in range(0, len(ids), bs)]
    rng = random.Random(seed)
    rng.shuffle(blocks)
    n_test = round(len(blocks) * src.get("test_frac", 0.10))
    n_val = round(len(blocks) * src.get("val_frac", 0.15))
    for bi, block in enumerate(blocks):
        split = "test" if bi < n_test else "val" if bi < n_test + n_val else "train"
        for iid in block:
            path = files.get(os.path.splitext(images[iid])[0].lower())
            if path is None:
                stats["missing_image_file"] += 1
                continue
            lines = []
            for cname, x, y, bw, bh in objs.get(iid, []):
                tgt = user_map.get(cname)
                if tgt in classes:
                    x, y, bw, bh = (min(max(v, 0.0), 1.0) for v in (x, y, bw, bh))
                    lines.append(f"{classes.index(tgt)} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
            w.add(path, lines, src["name"], split, f"block{bi}")
            stats[split] += 1
    return stats


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(CONFIG_DIR / "baseline_sources.yaml"))
    ap.add_argument("--raw", default=str(BASELINE_DIR / "raw"))
    ap.add_argument("--out", default=str(BASELINE_DIR / "merged"))
    ap.add_argument("--link", action="store_true", help="symlink images instead of copying")
    ap.add_argument("--inspect", action="store_true", help="only print class mappings")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.sources))
    classes = cfg["classes"]
    if not a.inspect and os.path.exists(a.out):
        shutil.rmtree(a.out)
    w = None if a.inspect else Writer(a.out, a.link)

    for src in cfg["sources"]:
        if not src.get("enabled", True):
            print(f"[skip] {src['name']} (disabled)")
            continue
        root = src.get("path") or os.path.join(a.raw, src["name"])
        if not os.path.exists(root):
            print(f"[skip] {src['name']}: {root} not found (run data/download/download.py)")
            continue
        print(f"[source] {src['name']}  ({root})")
        if src["type"] in ("roboflow", "yolo"):
            st = add_yolo_source(src, root, classes, w)
        elif src["type"] == "ampel":
            st = add_ampel_source(src, root, classes, w, a.seed)
        else:
            raise ValueError(src["type"])
        if st:
            print("  " + ", ".join(f"{k}={v}" for k, v in sorted(st.items())))

    if w is None:
        return
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["image", "source", "split", "group", "n_boxes"])
        cw.writerows(w.rows)
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        yaml.safe_dump({"path": os.path.abspath(a.out), "train": "images/train",
                        "val": "images/val", "test": "images/test",
                        "names": {i: n for i, n in enumerate(classes)}}, f, sort_keys=False)

    print("\nmerged dataset:", os.path.abspath(a.out))
    print(f"{'split':6} {'images':>7} " + " ".join(f"{c:>14}" for c in classes))
    for s in ("train", "val", "test"):
        c = w.counts[s]
        print(f"{s:6} {c['images']:7d} " + " ".join(f"{c[i]:14d}" for i in range(len(classes))))


if __name__ == "__main__":
    main()
