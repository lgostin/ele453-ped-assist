"""Materialisation helpers: hard links (no extra disk space), YOLO labels, data.yaml, manifests."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd
import yaml


def link_or_copy(src: Path, dst: Path, mode: str = "hardlink") -> str:
    """Place `src` at `dst` without modifying `src`.

    hardlink: same-volume NTFS hard link (no extra space). NOTE: editing the linked file in place
    would edit the original; training pipelines only read images, and we never write to them.
    Falls back to copy across volumes. Returns the mode actually used.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.path.samefile(src, dst) or (mode == "copy" and dst.stat().st_size == src.stat().st_size):
            return "exists"
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return "symlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def yolo_line(cls_id: int, xc: float, yc: float, w: float, h: float) -> str:
    # clip to the image; boxes that slightly exceed the frame are a known rounding artefact
    x1, y1 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
    x2, y2 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
    return f"{cls_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def write_yolo_label(path: Path, boxes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(yolo_line(b["target_id"], b["xc"], b["yc"], b["w"], b["h"]) + "\n"
                            for b in boxes), encoding="utf-8")


def write_data_yaml(path: Path, root: Path, splits: dict[str, str], names: dict[int, str], extra: dict) -> None:
    """Ultralytics-style data.yaml using absolute forward-slash paths (works on Windows)."""
    d = {"path": root.resolve().as_posix(), **splits, "nc": len(names), "names": names, **extra}
    path.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")


def safe_name(dataset: str, image_rel: str) -> str:
    """Collision-free flat file name that still tells you where the image came from."""
    stem = Path(image_rel).with_suffix("").as_posix().split("/", 1)[1]
    stem = stem.replace("/", "__").replace(" ", "_").replace("(", "").replace(")", "")
    return f"{dataset}__{stem}{Path(image_rel).suffix.lower()}"


def write_manifest(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
