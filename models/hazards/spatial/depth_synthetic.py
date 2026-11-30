"""Synthetic LiDAR depth maps of simple terrains, for tests and the Swift equivalence fixtures (not for evaluation).

A camera at height h above the ground at its feet, pitched down by `pitch` degrees, looks along +Z. The terrain is a
height function of the forward distance, terrain(Z) (metres, 0 = the ground under the camera; a step down is
negative). Each depth pixel's ray is marched forward until it falls below the terrain; its depth is the camera-frame
z of that point. Confidence is high everywhere the ray hit within max_range, low elsewhere (depth 0).
"""
from __future__ import annotations

import math

import numpy as np

W, H, F = 192, 256, 200.0          # canonical depth map size and focal length (about the iPhone's 256 x 192 LiDAR map)


def intrinsics():
    return np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def gravity(pitch_deg):
    """Gravity in camera coordinates for a camera pitched down by pitch_deg (no roll)."""
    p = math.radians(pitch_deg)
    return np.array([0.0, math.cos(p), math.sin(p)])


def render(terrain, h=1.3, pitch_deg=35.0, max_range=6.0, step=0.005):
    """(depth in metres, confidence 0 / 2) of the terrain seen from height h."""
    K, p = intrinsics(), math.radians(pitch_deg)
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones_like(u, float)], -1)
    # In the gravity-aligned frame (y up, z forward) the camera's forward axis is (0, -sin p, cos p) and its image-down
    # axis (0, -cos p, -sin p), so a ray (a, b, 1) rises at -b cos p - sin p and advances at -b sin p + cos p
    ry = -rays[..., 1] * math.cos(p) - math.sin(p)
    rz = -rays[..., 1] * math.sin(p) + math.cos(p)
    depth = np.zeros((H, W))
    hit = np.zeros((H, W), bool)
    for s in np.arange(step, max_range * 2, step):
        y, z = h + ry * s, rz * s                       # height above the ground under the camera, forward distance
        new = ~hit & (z > 0) & (z < max_range) & (y <= terrain(z))
        depth[new] = s                                  # s is the camera-frame z (the ray's z component is 1)
        hit |= new
    return depth, np.where(hit, 2, 0).astype(np.uint8)


def step_down(at=2.0, depth=0.15):
    return lambda z: np.where(z < at, 0.0, -depth)


def stairs_down(at=1.5, rise=0.17, run=0.30, steps=6):
    return lambda z: -rise * np.clip(np.ceil((z - at) / run), 0, steps)


def kerb_up(at=1.5, rise=0.12):
    return lambda z: np.where(z < at, 0.0, rise)


def slope(grade=-0.10):
    return lambda z: grade * z


def box(at=1.5, length=0.5, height=0.3):
    return lambda z: np.where((z >= at) & (z < at + length), height, 0.0)


def flat():
    return lambda z: np.zeros_like(z)
