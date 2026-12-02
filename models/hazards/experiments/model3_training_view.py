#!/usr/bin/env python3
"""Hard-linked training views for the registered Model 3A fine-tuning arms; the frozen source view is only read.

  python models/hazards/experiments/model3_training_view.py --source <prepared>/hazards_3a/yolo_v2 `
      --out <prepared>/hazards_3a/<view> [--exclude-oversized] [--add <exported yolo folder> --repeat 3] `
      --accounting <results json>

**train:**
- **Base:** every source train image.
- **With `--exclude-oversized`:** each image holding a `dog` or `trash_bin` box over 30 % of the image is removed.
  The whole image goes, because dropping only the box would leave a real dog or bin unlabelled, which teaches
  "background".
- **With `--add`:** the verified iPhone images are added, each listed `--repeat` times.

**val:** the source val set, unchanged (GuideCaneOD val, for the forgetting check). test is not linked (not used).

**Files:** images are hard links (no copy, no edit). Label files are copied, so Ultralytics writes its label caches
inside the new view, never beside the frozen labels.
"""
import argparse, collections, csv, hashlib, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.hazards.spatial.classes import CLASSES_3A  # noqa: E402

OVERSIZED = {CLASSES_3A.index("dog"), CLASSES_3A.index("trash_bin")}
AREA = 0.30


def label_of(img):
    s = img.as_posix()
    i = s.rfind("/images/")
    return Path(s[:i] + "/labels/" + s[i + 8:]).with_suffix(".txt")


def boxes(label_file):
    return [(int(r[0]), float(r[3]) * float(r[4])) for r in (l.split() for l in open(label_file)) if r] if label_file.exists() else []


def is_oversized(label_file):
    return any(c in OVERSIZED and area > AREA for c, area in boxes(label_file))


def link(img, out_img_dir, out_lab_dir, name=None, extra=()):
    """Hard-link the image (optionally under a new name, which sets its source prefix) and copy its labels, appending
    `extra` YOLO lines (restored boxes) to the copy only."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)
    dst = out_img_dir / (name or img.name)
    os.link(img, dst)                                        # same file, no copy; never written to
    text = open(label_of(img)).read() if label_of(img).exists() else ""
    # an existing (even empty) label file is always copied: an empty file is an explicit background image
    if label_of(img).exists() or extra:
        if text and not text.endswith("\n"):
            text += "\n"
        (out_lab_dir / dst.with_suffix(".txt").name).write_text(text + "".join(l + "\n" for l in extra))
    return dst


def wotr_provenance(prov_csv, objects_csv=None):
    """{prepared image name: (match stage, restorable WOTR `roadblock` boxes as YOLO `bollard` lines)}."""
    rb = collections.defaultdict(list)
    if objects_csv:
        for r in csv.DictReader(open(objects_csv, encoding="utf-8")):
            if r["cls"] == "roadblock" and r["invalid"] in ("", "False") and r["out_of_bounds"] == "False":
                rb[r["uid"]].append(f"{CLASSES_3A.index('bollard')} {r['cx']} {r['cy']} {r['w']} {r['h']}")
    out = {}
    for r in csv.DictReader(open(prov_csv, encoding="utf-8")):
        q = Path(r["guidecaneod_image"])
        out[f"guidecane__images__{q.parent.name}__{q.name}"] = (r["stage"], rb.get(r["wotr_uid"], []))
    return out


def json_to_yaml(masks):
    """Mask keys for data.yaml, {key: {source: [classes]}}, as YAML lines."""
    out = ""
    for key, by_source in masks.items():
        out += f"{key}:\n" + "".join(f"  {s}: [{', '.join(c)}]\n" for s, c in by_source.items())
    return out


def count(images):
    per_box, per_img = collections.Counter(), collections.Counter()
    for img in images:
        cls = [c for c, _ in boxes(label_of(img))]
        per_box.update(CLASSES_3A[c] for c in cls)
        per_img.update(CLASSES_3A[c] for c in set(cls))
    return {"images": len(images), "boxes": dict(per_box), "images_with_class": dict(per_img)}


def build(source, out, exclude, add, repeat, prov=None, restore=False, masks=None, add_split=None):
    if out.exists():
        sys.exit(f"refused: {out} exists")
    restored = collections.Counter()
    train = sorted({Path(l.strip()) for l in open(source / "train.txt") if l.strip()})
    val = sorted({Path(l.strip()) for l in open(source / "val.txt") if l.strip()})
    removed = [im for im in train if exclude and is_oversized(label_of(im))]
    kept = [im for im in train if im not in set(removed)]
    lines = []
    for im in kept:
        stage, rb = prov.get(im.name, (None, [])) if prov else (None, [])
        name = im.name.replace("guidecane__", "guidecane_wotr__", 1) if stage else None   # WOTR-derived: own source
        extra = rb if (restore and stage == "B_sha256") else []          # byte-identical images only
        restored.update(images=bool(extra), boxes=len(extra))
        lines.append(link(im, out / "images" / "train", out / "labels" / "train", name, extra))
    added = sorted((add / "images").glob("*.jpg")) if add else []
    if add and add_split:     # a curated candidate: only its manifest's `suggested_split == add_split` part (monitor stays out)
        keep = {Path(r["image"]).name for r in csv.DictReader(open(add / "manifest.csv", encoding="utf-8")) if r["suggested_split"] == add_split}
        added = [im for im in added if im.name in keep]
    folder = f"train_{add.name}" if add_split else "train_iphone"
    added_links = [link(im, out / "images" / folder, out / "labels" / folder) for im in added]
    lines += added_links * repeat
    val_lines = [link(im, out / "images" / "val", out / "labels" / "val") for im in val]
    (out / "train.txt").write_text("".join(p.as_posix() + "\n" for p in lines))
    (out / "val.txt").write_text("".join(p.as_posix() + "\n" for p in val_lines))
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES_3A))
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\nnc: {len(CLASSES_3A)}\nnames:\n{names}"
                                   + (json_to_yaml(masks) if masks else ""))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    return {"source_view": source.name, "view": out.name, "rule": {"exclude_oversized": exclude, "classes": ["dog", "trash_bin"],
            "area_gt": AREA, "unit": "whole image"}, "added_iphone": len(added), "repeat": repeat,
            "source_train": count(train), "removed": count(removed), "kept_original": count(kept), "added": count(added),
            "wotr_prefixed_train_images": sum(1 for p in lines if p.name.startswith("guidecane_wotr__")),
            "restored_bollards": dict(restored), "masks": masks,
            "train_list_lines": len(lines), "val": count(val), "train_list_sha256": sha(out / "train.txt"),
            "val_list_sha256": sha(out / "val.txt"), "removed_images": [im.name for im in removed]}


def eval_views(source, out, prov_csv, objects_csv):
    """Versioned corrected evaluation sets from the original val; images linked, labels copied, originals untouched.
    - val_by_source_v1: `val_wotr` (WOTR-derived) and `val_other`; each class is scored where it is exhaustive.
    - val_restored_v1: `val_wotr_restored`, the WOTR-derived val with its stone bollards restored (bollard recall)."""
    if out.exists():
        sys.exit(f"refused: {out} exists")
    pv = wotr_provenance(prov_csv, objects_csv)
    val = sorted({Path(l.strip()) for l in open(source / "val.txt") if l.strip()})
    sets, restored = {"val_wotr": [], "val_other": [], "val_wotr_restored": []}, collections.Counter()
    for im in val:
        stage, rb = pv.get(im.name, (None, []))
        group = "val_wotr" if stage else "val_other"
        sets[group].append(link(im, out / "images" / group, out / "labels" / group))
        if stage:
            extra = rb if stage == "B_sha256" else []
            restored.update(images=bool(extra), boxes=len(extra))
            sets["val_wotr_restored"].append(link(im, out / "images" / "val_wotr_restored",
                                                  out / "labels" / "val_wotr_restored", extra=extra))
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES_3A))
    for k, files in sets.items():
        (out / f"{k}.txt").write_text("".join(p.as_posix() + "\n" for p in files))
        (out / f"data_{k}.yaml").write_text(f"path: {out.as_posix()}\ntrain: {k}.txt\nval: {k}.txt\nnc: {len(CLASSES_3A)}\nnames:\n{names}")
    return {"source_view": source.name, "view": out.name, "sets": {k: count(v) for k, v in sets.items()},
            "restored_bollards_val": dict(restored)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude-oversized", action="store_true")
    ap.add_argument("--add", type=Path)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--add-split", help="with --add <curated candidate>: only its manifest rows of this suggested_split")
    ap.add_argument("--accounting", type=Path, required=True)
    ap.add_argument("--prefix-wotr", type=Path, help="provenance CSV: WOTR-derived train images get the source guidecane_wotr")
    ap.add_argument("--restore-bollards", type=Path, help="WOTR objects.csv: add stone-bollard boxes (byte-identical images)")
    ap.add_argument("--masks", type=Path, help="JSON {mosaic_masks_by_source: ..., exhaustive_classes_by_source: ...}")
    ap.add_argument("--eval-views", action="store_true", help="build the corrected evaluation sets instead")
    a = ap.parse_args()
    if a.eval_views:
        acc = eval_views(a.source, a.out, a.prefix_wotr, a.restore_bollards)
    else:
        prov = wotr_provenance(a.prefix_wotr, a.restore_bollards) if a.prefix_wotr else None
        masks = json.loads(a.masks.read_text()) if a.masks else None
        acc = build(a.source, a.out, a.exclude_oversized, a.add, a.repeat, prov, bool(a.restore_bollards), masks, a.add_split)
    a.accounting.parent.mkdir(parents=True, exist_ok=True)
    a.accounting.write_text(json.dumps(acc, indent=1))
    print(json.dumps({k: v for k, v in acc.items() if k != "removed_images"}, indent=1))
