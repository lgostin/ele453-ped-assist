"""Image-geometry helpers: direction, distance proxy, walking corridor.

For a frame of width W and height H and a box with centre x_c and height h:
    u = x_c / W                       normalised horizontal position, 0..1
    direction = left   if u < left_edge
                ahead  if left_edge <= u <= right_edge
                right  if u > right_edge
    proximity = h / H                 bigger box  -> closer object (rough proxy)
"""
from __future__ import annotations

from ..contracts.types import Detection


def norm_x(det: Detection, frame_w: int) -> float:
    return det.cx / float(frame_w)


def direction(det: Detection, frame_w: int, left_edge: float = 1 / 3,
              right_edge: float = 2 / 3) -> str:
    u = norm_x(det, frame_w)
    if u < left_edge:
        return "left"
    if u > right_edge:
        return "right"
    return "ahead"


def proximity(det: Detection, frame_h: int) -> float:
    return det.h / float(frame_h)


def in_corridor(det: Detection, frame_w: int, frame_h: int,
                left_edge: float = 1 / 3, right_edge: float = 2 / 3,
                min_bottom: float = 0.5) -> bool:
    """Is the object roughly in the user's walking path?

    Centre inside the middle band AND bottom edge in the lower part of the
    frame (objects whose feet are high in the image are far away).
    """
    u = norm_x(det, frame_w)
    bottom = det.xyxy[3] / float(frame_h)
    return left_edge <= u <= right_edge and bottom >= min_bottom
