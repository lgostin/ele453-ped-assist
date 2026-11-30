"""From ARKit recording metadata to FrameInput (provisional: the recording format belongs to the iPhone work).

Only the conversions are fixed here; the loader that reads the recorder's files should call frame_input() with one
record per frame. Record keys (docs/datasets/IPHONE_SPATIAL_CAPTURE.md §1):
  frame_id, t                  frame index and ARFrame.timestamp (seconds, the same clock for every stream)
  width, height                size of the stored image (after any rotation)
  intrinsics                   fx, fy, cx, cy of the captured (sensor) image, ARCamera.intrinsics
  transform                    ARCamera.transform, 4 x 4 camera-to-world, row-major
  tracking                     ARCamera.trackingState: normal | limited | not_available
  rotate_k                     90 deg clockwise rotations from the captured image to the stored image (portrait: 1)

ARKit: world y up (gravity-aligned), camera x right, y up, z backwards (it looks along -z), both relative to the
captured image in the sensor's landscape orientation. This project: camera x right, y down, z forward; world
horizontal (x, z) with yaw increasing to the right. Both changes are a 180 deg rotation about x (flip y and z).
"""
from __future__ import annotations

import math

import numpy as np

from models.hazards.perception.interface import FrameInput, Intrinsics, Pose

FLIP = np.diag([1.0, -1.0, -1.0])


def rotate_camera(v, k):
    """A camera-frame vector after rotating the image k x 90 deg clockwise: x' = -y, y' = x per quarter turn."""
    x, y, z = v
    for _ in range(k % 4):
        x, y = -y, x
    return np.array([x, y, z])


def rotate_intrinsics(fx, fy, cx, cy, width, height, k):
    """Intrinsics of the image rotated k x 90 deg clockwise (width, height: the captured image)."""
    for _ in range(k % 4):
        fx, fy, cx, cy = fy, fx, height - cy, cx
        width, height = height, width
    return fx, fy, cx, cy


def camera_state(transform, k=0):
    """(gravity in camera coordinates, camera yaw, horizontal position (x, z)) from ARCamera.transform."""
    T = np.asarray(transform, float).reshape(4, 4)
    R, p = T[:3, :3], T[:3, 3]
    gravity = rotate_camera(FLIP @ (R.T @ np.array([0.0, -1.0, 0.0])), k)
    forward = R @ np.array([0.0, 0.0, -1.0])           # the camera's viewing direction in the ARKit world
    yaw = math.atan2(forward[0], -forward[2])            # world flipped the same way: z' = -z
    return gravity / np.linalg.norm(gravity), yaw, (float(p[0]), float(-p[2]))


def frame_input(record, results, image=None, depth=None):
    k = record.get("rotate_k", 0)
    fx, fy, cx, cy = record["intrinsics"]
    W, H = record["width"], record["height"]
    # The captured image's size is the stored size before rotation
    cw, ch = (W, H) if k % 2 == 0 else (H, W)
    intr = Intrinsics(*rotate_intrinsics(fx, fy, cx, cy, cw, ch, k))
    gravity, pose = None, None
    if record.get("transform") is not None and record.get("tracking") != "not_available":
        gravity, yaw, position = camera_state(record["transform"], k)
        # Limited tracking: orientation still comes from the IMU, but the position may jump
        pose = Pose(yaw, position, valid=record.get("tracking") == "normal")
    return FrameInput(record["frame_id"], record["t"], results, image=image, width=W, height=H, intrinsics=intr,
                      gravity=tuple(gravity) if gravity is not None else None, pose=pose, depth=depth)
