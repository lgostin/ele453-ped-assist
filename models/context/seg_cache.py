"""Letterbox cache for the Model 1 segmentation lists (seg_v1).

Each list file holds absolute image paths under seg_v1/images/<split>/; the matching mask is
seg_v1/masks/<split>/<stem>.png. Images are resized so the longer side equals `size` (aspect ratio kept),
then padded to size x size. Padding gets mask value 255 (ignore), so it never affects loss or metrics.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from data.common import REPO_ROOT

CACHE_DIR = REPO_ROOT / "artifacts" / "cache" / "context"


def source_of(path: str) -> str:
    # prepared file names are "<dataset>__<original path>" (data/preparation/export.py safe_name)
    return Path(path).name.split("__", 1)[0]


def mask_path(img_path: str) -> Path:
    p = Path(img_path)
    return p.parents[2] / "masks" / p.parent.name / (p.stem + ".png")


def letterbox(img: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)  # nearest keeps labels 0/1/255
    out_img = np.zeros((size, size, 3), np.uint8)
    out_mask = np.full((size, size), 255, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out_img[top:top + nh, left:left + nw] = img
    out_mask[top:top + nh, left:left + nw] = mask
    return out_img, out_mask


def _load(item: tuple[str, int]) -> tuple[np.ndarray, np.ndarray]:
    path, size = item
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(mask_path(path)), cv2.IMREAD_UNCHANGED)
    if mask.shape != img.shape[:2]:  # masks are written at image size; guard anyway
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return letterbox(img, mask, size)


def build_cache(list_file: Path, size: int) -> dict:
    """Decode and letterbox every image in a list once; return paths of the .npy caches."""
    files = [ln.strip() for ln in Path(list_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    view = Path(list_file).parents[1].name          # seg_v1, seg_v2, ...
    stem = f"{Path(list_file).stem}_{size}" if view == "seg_v1" else f"{view}_{Path(list_file).stem}_{size}"
    img_npy, mask_npy = CACHE_DIR / f"{stem}_img.npy", CACHE_DIR / f"{stem}_mask.npy"
    if not (img_npy.exists() and mask_npy.exists()) or np.load(mask_npy, mmap_mode="r").shape[0] != len(files):
        print(f"[cache] {list_file.name}: {len(files)} images -> {size}x{size}", flush=True)
        imgs = np.lib.format.open_memmap(img_npy, "w+", np.uint8, (len(files), size, size, 3))
        masks = np.lib.format.open_memmap(mask_npy, "w+", np.uint8, (len(files), size, size))
        with ThreadPoolExecutor(8) as pool:  # OpenCV releases the GIL while decoding
            for i, (im, m) in enumerate(pool.map(_load, [(f, size) for f in files])):
                imgs[i], masks[i] = im, m
        imgs.flush()
        masks.flush()
        del imgs, masks
    return {"files": files, "sources": [source_of(f) for f in files], "img": str(img_npy), "mask": str(mask_npy)}
