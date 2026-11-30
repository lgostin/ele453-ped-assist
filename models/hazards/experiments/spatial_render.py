"""Render synthetic street scenes (models/hazards/spatial/synthetic.py) to images, for motion compensation, the
vanishing-point horizon and the diagnostic video.

The ground is a textured map in world coordinates (sidewalk with paver joints, curb, road with a lane line, grass).
A ground point (X, 0, Z) has camera coordinates R (P - C) = X r1 + Z r3 - R C (r1, r3: columns of R), so the
ground maps to the image by the homography K [r1 r3 -R C]. Objects are drawn far to near as the filled outline of
their projected corners. The simulated detector does not model occlusion between objects.
"""
from __future__ import annotations

import cv2
import numpy as np

from models.hazards.spatial import geometry as geo
from models.hazards.spatial import synthetic as sy

RES, X0, X1, Z0, Z1 = 0.04, -8.0, 8.0, -3.0, 70.0      # texture: metres per pixel and extent
COLOURS = {"person": (40, 80, 200), "two_wheeler": (150, 50, 150), "vehicle": (170, 110, 40), "dog": (60, 100, 140),
           "pole": (90, 90, 90), "bollard": (50, 50, 50), "cone_barrel": (0, 120, 255), "barrier": (200, 200, 210),
           "trash_bin": (40, 120, 40), "fire_hydrant": (30, 30, 200), "tree": (30, 60, 100),
           "surface_damage": (30, 30, 38)}


def ground_texture(seed=0):
    rng = np.random.default_rng(seed)
    cols, rows = int((X1 - X0) / RES), int((Z1 - Z0) / RES)
    x = X0 + RES * np.arange(cols)
    tex = np.zeros((rows, cols, 3), np.uint8)
    tex[:, x < -2.0] = (60, 120, 60)                      # grass
    tex[:, (x >= -2.0) & (x < 2.0)] = (165, 165, 160)     # sidewalk
    tex[:, (x >= 2.0) & (x < 2.2)] = (210, 210, 210)      # curb
    tex[:, x >= 2.2] = (75, 75, 80)                       # road
    noise = rng.normal(0, 12, (rows // 4, cols // 4, 1))
    tex = np.clip(tex + cv2.resize(noise, (cols, rows))[..., None], 0, 255).astype(np.uint8)
    # Paver joints every 0.5 m on the sidewalk, and a dashed lane line
    side = slice(int((-2.0 - X0) / RES), int((2.0 - X0) / RES))
    tex[::int(0.5 / RES), side] = (110, 110, 105)
    for xj in np.arange(-2.0, 2.0, 0.5):
        tex[:, int((xj - X0) / RES)] = (110, 110, 105)
    lane = int((5.5 - X0) / RES)
    for z in range(0, rows, int(6 / RES)):
        tex[z:z + int(3 / RES), lane - 2:lane + 3] = (230, 230, 230)
    return tex


def ground_homography(R, C):
    K = np.array([[sy.FOCAL, 0, sy.W / 2], [0, sy.FOCAL, sy.H / 2], [0, 0, 1]])
    M = K @ np.column_stack([R[:, 0], R[:, 2], -R @ C])
    # Texture pixel (column j, row i) -> world (X, Z); row 0 is the far end
    T = np.array([[RES, 0, X0], [0, -RES, Z1], [0, 0, 1]])
    return M @ T


def render(scene: sy.Scene, t, texture):
    R, C = sy.camera(scene, t)
    img = cv2.warpPerspective(texture, ground_homography(R, C), (sy.W, sy.H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(150, 150, 150))
    # Sky above the true horizon (the warp folds points behind the camera there)
    hz = sy.truth_horizon(scene, t)
    xs, ys = geo.horizon_to_image([-2 * sy.W, 2 * sy.W], [-3, -3], hz, sy.W, sy.H)
    sky = np.array([[xs[0], ys[0]], [xs[1], ys[1]], [xs[1], -10 * sy.H], [xs[0], -10 * sy.H]], np.int32)
    cv2.fillPoly(img, [sky], (235, 205, 170))
    # Far to near: camera depth of each object's centre
    order = sorted(scene.objects, key=lambda o: -sy.project(sy.corners(o, t).mean(0, keepdims=True), R, C)[1][0])
    for obj in order:
        xy, z = sy.project(sy.corners(obj, t), R, C)
        if (z < 0.3).any() or not np.all(np.isfinite(xy)):
            continue
        hull = cv2.convexHull(np.round(xy).astype(np.int32))
        colour = COLOURS.get(obj.cls, (128, 128, 128))
        cv2.fillConvexPoly(img, hull, colour, cv2.LINE_AA)
        cv2.polylines(img, [hull], True, tuple(int(0.6 * c) for c in colour), 1, cv2.LINE_AA)
    return img

