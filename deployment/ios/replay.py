"""Replay a PedAssist iPhone session (or a clip of one) frame by frame, in the project's canonical conventions.

    import sys; sys.path.insert(0, "deployment/ios")
    from replay import replay
    for f in replay("<session folder>", start=120, end=150, depth=True):
        f["image"], f["K"], f["gravity"], f["R_wc"], f["position"], f["t"], f["depth_mm"], f["K_depth"]

Canonical = the upright portrait image (the sensor image rotated 90 degrees clockwise), camera axes as in OpenCV
(x right, y down, z forward). Every quantity below is in that frame, so the detectors, the spatial step and any
geometry see one consistent camera:
  image      canonical BGR uint8 (H x W = 1920 x 1440 for the 1920 x 1440 sensor format)
  K          3 x 3 intrinsics of the canonical image (per frame: focus changes the focal length slightly)
  gravity    unit gravity vector in camera axes (ARKit), e.g. (0, 1, 0) when the phone is upright
  R_wc, position  camera-to-world rotation and camera centre (metres) in ARKit's world frame: gravity aligned,
             y up, x and z horizontal, origin and yaw fixed where the session started (no compass)
  depth_mm, confidence  LiDAR maps rotated to canonical (256 x 192 sensor -> 192 x 256), uint16 mm (0 = invalid) and
             0 / 1 / 2; K_depth their intrinsics (K scaled by the depth / image size ratio). None without LiDAR.
  t          seconds of the uptime clock (frames.csv, motion.csv); frame_id as recorded.
Missing data stays missing: frames dropped by the recorder are not yielded (their rows have video_index -1), and a
frame without depth has depth_mm None. Nothing here fills gaps.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import recording

# Canonical OpenCV camera axes -> ARKit camera axes: canonical (x, y, z) = (-y_s, x_s, z_s) in OpenCV sensor axes,
# and OpenCV sensor axes = ARKit camera axes with y and z flipped, so v_arkit = (y_c, x_c, -z_c)
CANONICAL_TO_ARKIT = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])


def camera_pose(row) -> tuple[np.ndarray, np.ndarray]:
    """Camera-to-world rotation for canonical camera axes, and the camera position, from the ARKit transform."""
    T = row["T"]
    return T[:3, :3] @ CANONICAL_TO_ARKIT, T[:3, 3].copy()


def gravity_from_pose(row) -> np.ndarray:
    """Unit gravity in canonical camera axes from the pose; equals frames.csv gravity (a convention check)."""
    R_wc, _ = camera_pose(row)
    return R_wc.T @ np.array([0.0, -1.0, 0.0])


def depth_canonical(folder, row):
    """LiDAR depth (mm) and confidence of a frame, rotated to canonical, with their intrinsics; Nones if absent."""
    folder = Path(folder)
    d = cv2.imread(str(folder / "depth" / f"{row['frame_id']}.png"), cv2.IMREAD_UNCHANGED)
    c = cv2.imread(str(folder / "confidence" / f"{row['frame_id']}.png"), cv2.IMREAD_UNCHANGED)
    if d is None or c is None:
        return None, None, None
    scale = d.shape[1] / row["sensor_width"]          # e.g. 256 / 1920; the same along both axes for 4:3
    K = recording.canonical_intrinsics(row)
    K_depth = np.diag([scale, scale, 1.0]) @ K
    return cv2.rotate(d, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE), K_depth


def replay(folder, start=None, end=None, step=1, depth=False):
    """Frames of a session as dicts (see the module docstring); start / end in seconds from the first frame."""
    session = recording.load(folder)
    t0 = session["frames"][0]["timestamp"]
    lo = None if start is None else t0 + start
    hi = None if end is None else t0 + end
    for row, image in recording.iter_frames(folder, lo, hi, step):
        R_wc, position = camera_pose(row)
        f = {"frame_id": row["frame_id"], "t": row["timestamp"], "image": image, "K": recording.canonical_intrinsics(row),
             "gravity": row["gravity"], "R_wc": R_wc, "position": position, "tracking": row["tracking"]}
        if depth:
            f["depth_mm"], f["confidence"], f["K_depth"] = (depth_canonical(folder, row) if row["depth"] == "ok"
                                                           else (None, None, None))
        yield f
