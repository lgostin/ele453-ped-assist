#!/usr/bin/env python3
"""Build the Model 2 training view: Daniel's 8-class signal set + the baseline pushbuttons as class 8.

Inputs (both already split, leak-aware):
  <data root>/prepared/traffic_signals/yolo_v1/   ped_go ... veh_unknown, sources tlony + roboflow_pedlight
  --aps <baseline merged set>                     the zoom-cropped ped_push_button__* images (class 0 there)
Output: <data root>/prepared/signals_aps_v1/{images,labels}/{train,val,test}, data.yaml, lists/<split>_<source>.txt

Images are hard links (no extra disk space, never edit them). Labels are written fresh; pushbutton
class 0 becomes 8. data.yaml records which classes each source annotates, so the trainer can mask
the loss of classes a source never labels (an unlabelled signal in a pushbutton photo is not background).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import PREPARED_DIR, REPO_ROOT  # noqa: E402

APS_CLASS = 8
APS_SOURCE = "ped_push_button"   # prefix of the baseline file names: ped_push_button__<photo>


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:  # different volume: fall back to a copy
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", type=Path, default=PREPARED_DIR / "traffic_signals" / "yolo_v1")
    ap.add_argument("--aps", type=Path, default=REPO_ROOT / "datasets" / "merged",
                    help="baseline merged set (data/preparation/merge_baseline.py output)")
    ap.add_argument("--out", type=Path, default=PREPARED_DIR / "signals_aps_v1")
    a = ap.parse_args()
    sig = yaml.safe_load((a.signals / "data.yaml").read_text(encoding="utf-8"))
    if a.out.exists():
        shutil.rmtree(a.out)  # generated links and labels only
    lists: dict[tuple[str, str], list[str]] = {}

    for split in ("train", "val", "test"):
        for img in sorted((a.signals / "images" / split).glob("*")):
            dst = a.out / "images" / split / img.name
            link(img, dst)
            lbl = a.signals / "labels" / split / (img.stem + ".txt")
            text = lbl.read_text(encoding="utf-8") if lbl.exists() else ""
            (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)
            (a.out / "labels" / split / (img.stem + ".txt")).write_text(text, encoding="utf-8")
            lists.setdefault((split, img.name.split("__", 1)[0]), []).append(dst.as_posix())

        for img in sorted((a.aps / "images" / split).glob(f"{APS_SOURCE}__*")):
            dst = a.out / "images" / split / img.name
            link(img, dst)
            lines = (a.aps / "labels" / split / (img.stem + ".txt")).read_text(encoding="utf-8").splitlines()
            # baseline class 0 = aps_button; nothing else is labelled in these photos
            out = [f"{APS_CLASS} " + ln.split(maxsplit=1)[1] for ln in lines if ln.split() and ln.split()[0] == "0"]
            (a.out / "labels" / split / (img.stem + ".txt")).write_text("".join(x + "\n" for x in out),
                                                                        encoding="utf-8")
            lists.setdefault((split, APS_SOURCE), []).append(dst.as_posix())

    (a.out / "lists").mkdir(parents=True, exist_ok=True)
    for (split, src), files in sorted(lists.items()):
        (a.out / "lists" / f"{split}_{src}.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
        print(f"{split:5s} {src:18s} {len(files):5d} images")

    names = {**sig["names"], APS_CLASS: "aps_button"}
    annotated = {**sig["annotated_classes_by_source"], APS_SOURCE: ["aps_button"]}
    data = {"path": a.out.resolve().as_posix(), "train": "images/train", "val": "images/val",
            "test": "images/test", "nc": len(names), "names": names,
            "annotated_classes_by_source": annotated,
            "note": "signals = prepared/traffic_signals/yolo_v1; aps_button = baseline zoom-cropped pushbuttons. "
                    "ped_go != safe to cross."}
    (a.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print("wrote", a.out / "data.yaml")


if __name__ == "__main__":
    main()
