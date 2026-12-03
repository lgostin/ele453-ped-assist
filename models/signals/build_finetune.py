#!/usr/bin/env python3
"""Build a fine-tuning view of the Model 2 data: signals_aps_v2 plus hard negatives and new positives.

    python models/signals/build_finetune.py --base <prepared>/signals_aps_v2 --out <prepared>/signals_ft_<name> \
        --hard-negatives <dir> [<dir> ...] [--positives <dir>] [--hn-repeat 1] [--pos-repeat 3] [--mask-green-go]

Hard negatives (mine_hard_negatives.py; images/ + empty labels/) become source "hn_iphone", which annotates the
pedestrian-signal classes, so a lit window or a dark region is trained as "no pedestrian signal" (vehicle lights and
aps_button stay masked: they may be in view and unlabelled). Positives (<dir>/images, <dir>/labels in this 9-class order, hand-checked) become source
"pos_iphone" annotating ped_go, ped_stop. Both go to the train split only; val / test stay those of the base.

--mask-green-go: rf_pedtl and roboflow_pedlight show WALK as a green walking figure (non-US); their ped_go boxes are
dropped and ped_go is masked for those sources, so green figures are neither positives nor negatives.
Images are hard links (fall back to copies); the base set is never modified.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import yaml

GREEN_GO_SOURCES = ("rf_pedtl", "roboflow_pedlight")
# Hard negatives annotate the pedestrian-signal classes only: vehicle lights (and pushbuttons) may be in view and
# unlabelled in a street frame, so their loss stays masked.
PED_CLASSES = ["ped_go", "ped_stop", "ped_countdown", "ped_unknown"]


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hard-negatives", type=Path, nargs="*", default=[])
    ap.add_argument("--positives", type=Path, nargs="*", default=[])
    ap.add_argument("--hn-repeat", type=int, default=1)
    ap.add_argument("--pos-repeat", type=int, default=3)
    ap.add_argument("--mask-green-go", action="store_true")
    a = ap.parse_args()
    meta = yaml.safe_load((a.base / "data.yaml").read_text())
    names = meta["names"]
    go_id = [k for k, v in names.items() if v == "ped_go"][0]
    counts = {}
    for split in ("train", "val", "test"):
        for img in (a.base / "images" / split).iterdir():
            src = img.name.split("__", 1)[0]
            lab = a.base / "labels" / split / (img.stem + ".txt")
            link(img, a.out / "images" / split / img.name)
            lines = lab.read_text().splitlines() if lab.exists() else []
            if a.mask_green_go and src in GREEN_GO_SOURCES:
                lines = [ln for ln in lines if ln.split() and int(ln.split()[0]) != go_id]
            (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)
            (a.out / "labels" / split / (img.stem + ".txt")).write_text("".join(ln + "\n" for ln in lines))
            counts[(split, src)] = counts.get((split, src), 0) + 1

    def add(dirs, source, repeat):
        n = 0
        for d in dirs:
            for img in sorted((d / "images").glob("*.jpg")):
                lab = d / "labels" / (img.stem + ".txt")
                if not lab.exists():
                    continue
                for k in range(repeat):
                    stem = f"{source}__{img.stem.split('__', 1)[-1]}" + (f"_r{k}" if k else "")
                    link(img, a.out / "images" / "train" / f"{stem}.jpg")
                    shutil.copy2(lab, a.out / "labels" / "train" / f"{stem}.txt")
                    n += 1
        counts[("train", source)] = n

    add(a.hard_negatives, "hn_iphone", a.hn_repeat)
    add(a.positives, "pos_iphone", a.pos_repeat)
    ann = dict(meta["annotated_classes_by_source"])
    if a.mask_green_go:
        for s in GREEN_GO_SOURCES:
            ann[s] = [c for c in ann[s] if c != "ped_go"]
    if a.hard_negatives:
        ann["hn_iphone"] = PED_CLASSES
    if a.positives:
        ann["pos_iphone"] = ["ped_go", "ped_stop"]
    out_meta = {**meta, "path": a.out.as_posix(), "annotated_classes_by_source": ann,
                "note": f"fine-tune view of {a.base.name}; hard negatives {[str(d) for d in a.hard_negatives]}, "
                        f"positives {[str(d) for d in a.positives]}, mask_green_go={a.mask_green_go}"}
    (a.out / "data.yaml").write_text(yaml.safe_dump(out_meta, sort_keys=False))
    for (split, src), n in sorted(counts.items()):
        print(split, src, n)


if __name__ == "__main__":
    main()
