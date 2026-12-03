"""iPhone recordings -> FrameInput, through the recording tooling of the iPhone work (no second format or reader).

The format and its reader are `docs/datasets/IPHONE_RECORDING_FORMAT.md` and `deployment/ios/replay.py` on the
feat/ios-deployment branch. `ios_tools(path)` imports that reader from a checkout of it; `frame_input(f, results)`
converts one replay frame. Replay already gives the canonical image (sensor image rotated 90 deg clockwise), its
intrinsics, gravity in canonical camera axes and the camera-to-world rotation R_wc for canonical axes.

This project's world convention (interface.py): horizontal position (x, z) and yaw increasing when the camera turns
right. ARKit's world has y up, so with the same x and z' = -z the frame is right-handed with y down, like the camera:
yaw = atan2(f_x, -f_z) for the camera's forward axis f = R_wc e_z.

camera_state / rotate_* do the same conversion from the raw ARKit transform independently; they are kept as a
cross-check of the conventions (model3_recording_check.py, tests).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

from models.hazards.perception.interface import FrameInput, Intrinsics, Pose

FLIP = np.diag([1.0, -1.0, -1.0])


def ios_tools(path=None):
    """(recording, replay) modules of deployment/ios: path to that folder, or the PED_ASSIST_IOS_TOOLS variable."""
    path = Path(path or os.environ.get("PED_ASSIST_IOS_TOOLS", ""))
    if not (path / "replay.py").exists():
        raise FileNotFoundError(f"no deployment/ios replay tooling at '{path}' (feat/ios-deployment checkout)")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import recording as ios_recording
    import replay as ios_replay
    return ios_recording, ios_replay


def yaw_position(R_wc, position):
    """Camera yaw (radians) and horizontal position (x, z) in this project's world convention from ARKit's pose."""
    forward = np.asarray(R_wc)[:, 2]
    return math.atan2(forward[0], -forward[2]), (float(position[0]), float(-position[2]))


def frame_input(f, results, pose=None, use_depth=False):
    """FrameInput of one replay frame. pose: (yaw, position, valid) after any rejection (pose_filter.py), else the
    recorded pose, valid while ARKit tracking is normal. Depth only with use_depth (not in the RGB baseline)."""
    K = f["K"]
    H, W = f["image"].shape[:2] if f.get("image") is not None else (f["height"], f["width"])
    if pose is None:
        yaw, position = yaw_position(f["R_wc"], f["position"])
        pose = (yaw, position, f["tracking"] == "normal")
    depth = f["depth_mm"] / 1000.0 if use_depth and f.get("depth_mm") is not None else None
    return FrameInput(f["frame_id"], f["t"], results, image=f.get("image"), width=W, height=H,
                      intrinsics=Intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2]), gravity=tuple(f["gravity"]),
                      pose=Pose(pose[0], pose[1], pose[2]), depth=depth)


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
