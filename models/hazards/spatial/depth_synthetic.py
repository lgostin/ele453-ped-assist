"""Synthetic LiDAR depth maps of simple terrains, for tests and the Swift equivalence fixtures (not for evaluation).

A camera at height h above the ground at its feet, pitched down by `pitch` degrees, looks along +Z. The terrain is a
height function of the forward distance and the lateral offset, terrain(Z, X) (metres, 0 = the ground under the
camera; a step down is negative; X positive to the right). Each depth pixel's ray is marched forward until it falls
below the terrain; its depth is the camera-frame z of that point. Confidence is high everywhere the ray hit within
max_range, low elsewhere (depth 0). degrade() adds sensor noise, holes and medium-confidence pixels (seeded).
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
    rx = rays[..., 0]                                   # the lateral axis is the camera's x axis (no roll)
    depth = np.zeros((H, W))
    hit = np.zeros((H, W), bool)
    for s in np.arange(step, max_range * 2, step):
        y, z = h + ry * s, rz * s                       # height above the ground under the camera, forward distance
        new = ~hit & (z > 0) & (z < max_range) & (y <= terrain(z, rx * s))
        depth[new] = s                                  # s is the camera-frame z (the ray's z component is 1)
        hit |= new
    return depth, np.where(hit, 2, 0).astype(np.uint8)


def degrade(depth, conf, seed=0, noise_rel=0.01, holes=0.1, medium=0.1, medium_beyond_m=4.0):
    """A copy with Gaussian depth noise (noise_rel x depth), a share `holes` of pixels without a return, a share
    `medium` of medium-confidence pixels, and medium confidence beyond medium_beyond_m (as ARKit far away)."""
    rng = np.random.default_rng(seed)
    d = depth * (1 + noise_rel * rng.standard_normal(depth.shape))
    c = conf.copy()
    c[(rng.random(depth.shape) < medium) | (depth > medium_beyond_m)] = 1
    gone = rng.random(depth.shape) < holes
    d[gone], c[gone] = 0.0, 0
    c[conf == 0] = 0
    return np.where(conf > 0, d, 0.0), c


def _edge(at, angle_deg, x):
    # An edge crossing the path at angle_deg from perpendicular: its forward distance grows with x
    return at + x * math.tan(math.radians(angle_deg))


def step_down(at=2.0, depth=0.15, angle_deg=0.0):
    return lambda z, x: np.where(z < _edge(at, angle_deg, x), 0.0, -depth)


def stairs_down(at=1.5, rise=0.17, run=0.30, steps=6):
    return lambda z, x: -rise * np.clip(np.ceil((z - at) / run), 0, steps)


def stairs_up(at=1.5, rise=0.17, run=0.30, steps=6):
    return lambda z, x: rise * np.clip(np.floor((z - at) / run) + 1, 0, steps)


def kerb_up(at=1.5, rise=0.12, angle_deg=0.0):
    return lambda z, x: np.where(z < _edge(at, angle_deg, x), 0.0, rise)


def slope(grade=-0.10):
    return lambda z, x: grade * z


def ramp(at=1.5, grade=0.08):
    """Level ground, then a ramp of the given grade (up > 0) starting at `at`."""
    return lambda z, x: grade * np.maximum(z - at, 0.0)


def box(at=1.5, length=0.5, height=0.3):
    return lambda z, x: np.where((z >= at) & (z < at + length), height, 0.0)


def parked_car(at=2.0, x_from=-0.3, x_to=1.6, length=4.0):
    """A car's front as a height profile: bumper face to 0.5 m, bumper top 0.5 m for 0.15 m, hood at 0.8 m, roof
    at 1.4 m; between x_from and x_to only."""
    def terrain(z, x):
        u = z - at
        y = np.where(u < 0, 0.0, np.where(u < 0.15, 0.5, np.where(u < 1.2, 0.8, 1.4)))
        return np.where((x >= x_from) & (x < x_to) & (u < length), y, 0.0)
    return terrain


def flat():
    return lambda z, x: np.zeros_like(z)


def combine(*terrains):
    """The sum of several height functions (e.g. a step at the crest of a downhill)."""
    return lambda z, x: sum(t(z, x) for t in terrains)


def slope_until(foot=1.0, grade=-0.20):
    """A slope from under the camera to its foot, then level ground at the foot's height."""
    return lambda z, x: grade * np.minimum(z, foot)
