"""Full-decode image and mask scanning with on-disk caching.

Every image is fully decoded (catches truncation/corruption), its EXIF orientation is
recorded, and a 64-bit DCT perceptual hash (pHash) is computed on the EXIF-oriented
grayscale image. Masks are decoded and summarised (value histogram / foreground ratio).
Results are cached by (path, size, mtime) so re-running the audit is cheap.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None  # WalkScapes has ~18 MP photos; these are trusted local files
EXIF_ORIENTATION = 0x0112


def phash_from_gray(gray: np.ndarray) -> int:
    """Classic pHash: 32x32 resize -> 2D DCT -> 8x8 low-freq block -> > median (DC excluded)."""
    small = cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(small)[:8, :8].flatten()
    med = np.median(d[1:])
    bits = (d > med).astype(np.uint8)
    return int("".join(map(str, bits)), 2)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_image(path: str) -> dict:
    p = Path(path)
    rec = {"path": path, "readable": False, "error": ""}
    try:
        st = p.stat()
        rec.update(file_bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=_file_sha256(p))
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            rec["format"] = im.format
            rec["mode"] = im.mode
            rec["raw_w"], rec["raw_h"] = im.size
            rec["exif_orientation"] = int(im.getexif().get(EXIF_ORIENTATION, 1) or 1)
            im.load()
            im = ImageOps.exif_transpose(im)
            rec["width"], rec["height"] = im.size
            gray = np.asarray(im.convert("L"))
        rec["mean_luma"] = float(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).mean())
        rec["phash"] = f"{phash_from_gray(gray):016x}"
        rec["readable"] = True
    except Exception as e:  # noqa: BLE001 - we record every failure mode
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def scan_mask(args: tuple[str, str]) -> dict:
    """kind = 'walkscapes' or 'index' (value histogram) or 'binary' (0/255 JPEG mask)."""
    path, kind = args
    p = Path(path)
    rec = {"path": path, "kind": kind, "readable": False, "error": ""}
    try:
        st = p.stat()
        rec.update(file_bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        with Image.open(p) as im:
            im.load()
            rec["mode"] = im.mode
            rec["width"], rec["height"] = im.size
            rec["exif_orientation"] = int(im.getexif().get(EXIF_ORIENTATION, 1) or 1)
            arr = np.asarray(im)
        if arr.ndim == 3:
            rec["error"] = f"multichannel mask {arr.shape}"
            arr = arr[..., 0]
        hist = np.bincount(arr.ravel(), minlength=256)
        total = int(hist.sum())
        if kind in ("walkscapes", "index"):
            rec["hist"] = ",".join(f"{v}:{int(c)}" for v, c in enumerate(hist) if c)
        else:
            fg = int(hist[128:].sum())
            rec["fg_frac"] = fg / total
            rec["ambiguous_frac"] = int(hist[32:224].sum()) / total  # neither ~0 nor ~255
            binm = (arr >= 128).astype(np.uint8)
            small = cv2.resize(binm * 255, (16, 16), interpolation=cv2.INTER_AREA) >= 128
            rec["mask_hash"] = f"{int(''.join('1' if b else '0' for b in small.flatten()), 2):064x}"
        rec["pixels"] = total
        rec["readable"] = True
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def _cached_scan(items, func, cache_file: Path, key_of, workers: int, desc: str) -> pd.DataFrame:
    cache = pd.read_csv(cache_file, dtype={"phash": str, "sha256": str, "mask_hash": str}) \
        if cache_file.exists() else pd.DataFrame()
    valid = {}
    if len(cache):
        for r in cache.to_dict("records"):
            valid[r["path"]] = r
    todo, done = [], []
    for it in items:
        path = key_of(it)
        r = valid.get(path)
        try:
            st = os.stat(path)
        except OSError:
            r = None
            st = None
        if r is not None and st is not None and r.get("file_bytes") == st.st_size \
                and int(r.get("mtime_ns", -1)) == st.st_mtime_ns:
            done.append(r)
        else:
            todo.append(it)
    if todo:
        print(f"[scan] {desc}: {len(todo)} to scan, {len(done)} cached", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(func, todo, chunksize=8), 1):
                done.append(r)
                if i % 1000 == 0:
                    print(f"  {i}/{len(todo)}", flush=True)
    df = pd.DataFrame(done)
    # Merge with cache rows for paths not requested this run so the cache only grows.
    if len(cache):
        df_all = pd.concat([cache[~cache["path"].isin(df["path"])], df], ignore_index=True)
    else:
        df_all = df
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(cache_file, index=False)
    return df.set_index("path", drop=False)


def scan_images(paths: list[str], cache_file: Path, workers: int | None = None) -> pd.DataFrame:
    return _cached_scan(paths, scan_image, cache_file, lambda p: p,
                        workers or max(1, (os.cpu_count() or 4) - 2), "images")


def scan_masks(items: list[tuple[str, str]], cache_file: Path, workers: int | None = None) -> pd.DataFrame:
    return _cached_scan(items, scan_mask, cache_file, lambda t: t[0],
                        workers or max(1, (os.cpu_count() or 4) - 2), "masks")


def parse_hist(s: str) -> dict[int, int]:
    if not isinstance(s, str) or not s:
        return {}
    return {int(k): int(v) for k, v in (kv.split(":") for kv in s.split(","))}
