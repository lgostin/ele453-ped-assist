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
import argparse, collections, hashlib, json, os, shutil, sys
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


def link(img, out_img_dir, out_lab_dir):
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)
    dst = out_img_dir / img.name
    os.link(img, dst)                                        # same file, no copy; never written to
    if label_of(img).exists():
        shutil.copyfile(label_of(img), out_lab_dir / label_of(img).name)
    return dst


def count(images):
    per_box, per_img = collections.Counter(), collections.Counter()
    for img in images:
        cls = [c for c, _ in boxes(label_of(img))]
        per_box.update(CLASSES_3A[c] for c in cls)
        per_img.update(CLASSES_3A[c] for c in set(cls))
    return {"images": len(images), "boxes": dict(per_box), "images_with_class": dict(per_img)}


def build(source, out, exclude, add, repeat):
    if out.exists():
        sys.exit(f"refused: {out} exists")
    train = sorted({Path(l.strip()) for l in open(source / "train.txt") if l.strip()})
    val = sorted({Path(l.strip()) for l in open(source / "val.txt") if l.strip()})
    removed = [im for im in train if exclude and is_oversized(label_of(im))]
    kept = [im for im in train if im not in set(removed)]
    lines = [link(im, out / "images" / "train", out / "labels" / "train") for im in kept]
    added = sorted((add / "images").glob("*.jpg")) if add else []
    added_links = [link(im, out / "images" / "train_iphone", out / "labels" / "train_iphone") for im in added]
    lines += added_links * repeat
    val_lines = [link(im, out / "images" / "val", out / "labels" / "val") for im in val]
    (out / "train.txt").write_text("".join(p.as_posix() + "\n" for p in lines))
    (out / "val.txt").write_text("".join(p.as_posix() + "\n" for p in val_lines))
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES_3A))
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\nnc: {len(CLASSES_3A)}\nnames:\n{names}")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    return {"source_view": source.name, "view": out.name, "rule": {"exclude_oversized": exclude, "classes": ["dog", "trash_bin"],
            "area_gt": AREA, "unit": "whole image"}, "added_iphone": len(added), "repeat": repeat,
            "source_train": count(train), "removed": count(removed), "kept_original": count(kept), "added": count(added),
            "train_list_lines": len(lines), "val": count(val), "train_list_sha256": sha(out / "train.txt"),
            "val_list_sha256": sha(out / "val.txt"), "removed_images": [im.name for im in removed]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude-oversized", action="store_true")
    ap.add_argument("--add", type=Path)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--accounting", type=Path, required=True)
    a = ap.parse_args()
    acc = build(a.source, a.out, a.exclude_oversized, a.add, a.repeat)
    a.accounting.parent.mkdir(parents=True, exist_ok=True)
    a.accounting.write_text(json.dumps(acc, indent=1))
    print(json.dumps({k: v for k, v in acc.items() if k != "removed_images"}, indent=1))
