"""Frame sources: a video file, a webcam, or a folder of images.

Timestamps come from the frame index and FPS, not the wall clock, so
running the same video twice always gives the same alerts.
"""
from __future__ import annotations

import glob
import os
from typing import Iterator

import cv2

from ..contracts.types import Frame

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def open_source(src: str, fps_override: float = 0.0) -> Iterator[Frame]:
    if os.path.isdir(src):
        yield from _image_folder(src, fps_override or 10.0)
        return
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {src}")
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield Frame(image=img, t=i / fps, index=i)
            i += 1
    finally:
        cap.release()


def _image_folder(folder: str, fps: float) -> Iterator[Frame]:
    files = sorted(f for f in glob.glob(os.path.join(folder, "*"))
                   if f.lower().endswith(IMG_EXT))
    for i, f in enumerate(files):
        img = cv2.imread(f)
        if img is None:
            continue
        yield Frame(image=img, t=i / fps, index=i)


def source_fps(src: str, fps_override: float = 0.0) -> float:
    if fps_override:
        return fps_override
    if os.path.isdir(src):
        return 10.0
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps
