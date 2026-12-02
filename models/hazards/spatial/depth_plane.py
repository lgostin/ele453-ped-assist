"""Optional depth-assisted ground plane, for a future depth sensor (stereo, ToF or LiDAR on a phone).

A metric depth map Z(x, y) and the intrinsics K back-project each pixel to a 3-D point
P = Z K^-1 [x, y, 1]^T. RANSAC fits the dominant plane n . P + d = 0 (|n| = 1) among the lower part of the
image. Then:
  camera height        h_c = |d|                       (the scale that RGB alone cannot give)
  horizon              l = K^-T n                      (the vanishing line of a plane with normal n)
  depth of a ground pixel  Z = h_c / (n . r)   with r = K^-1 [x, y, 1]^T (r_z = 1)
The horizon feeds the same geometry as the RGB estimate; h_c turns camera heights into metres.
"""
from __future__ import annotations

import math

import numpy as np

from models.hazards.spatial.geometry import Horizon


def back_project(depth, K, rows_from=0.5, step=8):
    """3-D points (camera frame: x right, y down, z forward) from a grid over the lower part of the depth map."""
    H, W = depth.shape
    ys, xs = np.mgrid[int(rows_from * H):H:step, 0:W:step]
    z = depth[ys, xs]
    ok = np.isfinite(z) & (z > 0)
    xs, ys, z = xs[ok], ys[ok], z[ok]
    return np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], 1)


def fit_plane(points, iters=200, tol=0.03, seed=0):
    """RANSAC plane (n, d) with |n| = 1 and n pointing down (+y); returns (n, d, inlier fraction)."""
    if len(points) < 3:
        return None, None, 0.0
    rng = np.random.default_rng(seed)          # fixed seed: the same depth map always gives the same plane
    best = np.zeros(len(points), bool)
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inliers = np.abs(points @ n - n @ a) < tol
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 3:
        return None, None, 0.0
    # Least-squares refinement: the normal is the direction of least variance of the inliers
    centre = points[best].mean(0)
    n = np.linalg.svd(points[best] - centre)[2][-1]
    if n[1] < 0:
        n = -n
    return n, -float(n @ centre), float(best.mean())


def horizon_from_plane(n, K, W) -> Horizon:
    """Horizon as the vanishing line l = K^-T n, expressed as row at the centre column and roll."""
    a, b, c = np.linalg.inv(K).T @ n
    if b < 0:
        a, b, c = -a, -b, -c
    # Line a x + b y + c = 0: direction (b, -a), so its angle is atan2(-a, b)
    return Horizon(float(-(a * W / 2 + c) / b), math.atan2(-a, b), 1.0, "depth")


def ground_from_depth(depth, K, **kw):
    """Horizon and camera height (metres) from one depth map, or (None, None, 0) without a plane."""
    n, d, frac = fit_plane(back_project(depth, K), **kw)
    if n is None:
        return None, None, 0.0
    return horizon_from_plane(n, K, depth.shape[1]), abs(d), frac


def confident_points(depth, confidence, K, min_conf=2, step=2):
    """3-D camera-frame points (N x 3) and their pixels (N x 2, depth-map u, v) of the pixels whose sensor
    confidence is at least min_conf (ARKit: 0 low, 1 medium, 2 high), on a grid of every step-th pixel."""
    H, W = depth.shape
    vs, us = np.mgrid[0:H:step, 0:W:step]
    z, c = depth[vs, us], confidence[vs, us]
    ok = np.isfinite(z) & (z > 0) & (c >= min_conf)
    us, vs, z = us[ok], vs[ok], z[ok]
    P = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
    return P, np.stack([us, vs], 1)


def gravity_frame(gravity):
    """Rows (right, up, forward) of the rotation from camera to a gravity-aligned frame: up = -g, forward = the
    camera's viewing axis projected on the horizontal plane, right = forward x up. A point P then has lateral
    offset X = right . P, height Y = up . P above the camera (ground: Y ~ -camera height) and forward distance Z."""
    up = -np.asarray(gravity, float) / np.linalg.norm(gravity)
    ez = np.array([0.0, 0.0, 1.0])
    forward = ez - (ez @ up) * up
    forward /= np.linalg.norm(forward)
    return np.stack([np.cross(forward, up), up, forward])
