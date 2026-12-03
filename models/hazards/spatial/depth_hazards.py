"""Elevation changes ahead from one LiDAR depth map: descending steps, kerbs, raised slabs (classical geometry).

1. Points: pixels with high sensor confidence, back-projected (depth_plane.confident_points) and rotated into the
   gravity-aligned frame (depth_plane.gravity_frame): lateral X, height Y above the camera, forward Z, in metres.
2. Ground reference: the lower envelope (25th percentile) of the heights of the nearest ground ahead in the corridor
   (|X| < 0.6 m, within 0.3 m of the nearest visible point, its 2nd percentile of Z, between Z 0.4 and 2.5 m, so on a staircase it is the
   step being stood on, not the steps below), accepted only for a plausible camera height (0.8-2.0 m for a hand-held phone;
   otherwise something else filled the view); points more than max_above above it are obstacles (people, poles,
   walls) and are left out. Chosen on the first walk (development data): the 0.4-1.5 m window and the median left
   38 % of outdoor frames without a reference and sometimes took a nearby object as the ground.
3. Height grid: cells of cell x cell metres over the area ahead; each cell's height is the 25th percentile of its
   points (the lower envelope, so a few obstacle points do not lift a ground cell), cells with < min_points are empty.
4. Edges: along each lateral column, from a cell to the lowest (highest) non-empty cell at most max_gap ahead, the
   height change dh over the distance dz. A level change is dh <= -min_drop (descending) or >= min_rise (ascending)
   with |dh| / dz >= min_grade. A slope of grade g changes the height by g dz only, so ramps and sloping paths (grade
   below min_grade, here 0.35 = 19 deg) never qualify, while a riser does, and so does a whole flight of stairs,
   which at 0.1 m cells looks like a steep descending surface (about 0.05 m per cell on the first walk) rather than one
   jump. A descending edge hides the ground behind it: from height H_c a drop of depth h at distance D hides about
   D h / (H_c - h) of ground (0.75 m for 0.3 m at 2.5 m), so for descending edges the lower surface may lie up to
   max_gap_drop ahead, where its grade only needs to reach min_grade_hidden (the hidden part's slope is not seen). An ascending edge must also have a flat
   top: >= 2 of the next 3 cells beyond it within plateau m of its height. A kerb or a step has one; the legs of a
   person or the foot of a wall rise further instead (development data: without it 10 % of indoor frames had one).
   The walkable side of an edge (the top of a descending edge, the foot of an ascending one) must be connected to the
   ground under the user: along its column, from a first cell within ground_tol of the reference, through changes
   that are gentle (grade below min_grade, or smaller than ground_tol). Sloping paths stay connected; a car bumper or
   the top of a low object, reached only through an abrupt rise, does not, so its "drop" back to the ground is not
   an edge (development data, checked by eye: such drops were the false detections in the parking lot).
5. Components: the edge cells of each kind, closed laterally over gaps up to 0.4 m (one kerb is one hazard),
   connected (cv2.connectedComponentsWithStats);
   a component must span >= min_width laterally (kerbs and stairs are wide; single noisy cells are not).
Each component becomes a "flat" observation in the canonical RGB image (its near edge projected with the RGB
intrinsics), class elevation_drop or elevation_rise, so the spatial step tracks it like any detection.
Missing depth gives no observation at all, never "no hazard".
"""
from __future__ import annotations

import cv2
import numpy as np

from models.hazards.spatial.depth_plane import confident_points, gravity_frame

DEPTH = {"min_conf": 2, "step": 2, "cell": 0.1, "z_range": (0.4, 5.0), "x_half": 1.2, "ref_z": (0.4, 2.5), "camera_height": (0.8, 2.0),
         "ref_x": 0.6, "min_ref_points": 30, "max_above": 0.4, "min_points": 3, "max_gap": 0.6, "min_drop": 0.10,
         "min_rise": 0.06, "max_rise": 0.4, "min_grade": 0.35, "min_width": 0.3, "max_gap_drop": 1.5,
         "min_grade_hidden": 0.2,
         "near_band": 0.3, "plateau": 0.04, "ground_tol": 0.08,
         "close_cells": 5}


def height_grid(Q, p=DEPTH):
    """(heights nz x nx with nan for empty cells, z edges, x edges) from gravity-frame points Q (N x 3)."""
    c = p["cell"]
    z0, z1 = p["z_range"]
    nz, nx = int(round((z1 - z0) / c)), int(round(2 * p["x_half"] / c))
    iz = np.floor((Q[:, 2] - z0) / c).astype(int)
    ix = np.floor((Q[:, 0] + p["x_half"]) / c).astype(int)
    ok = (iz >= 0) & (iz < nz) & (ix >= 0) & (ix < nx)
    cell, y = iz[ok] * nx + ix[ok], Q[ok, 1]
    order = np.argsort(cell, kind="stable")
    cell, y = cell[order], y[order]
    heights = np.full(nz * nx, np.nan)
    starts = np.flatnonzero(np.r_[True, np.diff(cell) > 0])
    counts = np.diff(np.r_[starts, len(cell)])
    for s, n in zip(starts, counts):
        if n >= p["min_points"]:
            heights[cell[s]] = np.percentile(y[s:s + n], 25)
    return heights.reshape(nz, nx), z0 + c * np.arange(nz + 1), -p["x_half"] + c * np.arange(nx + 1)


def edge_cell(column, a, ahead, sign, p=DEPTH):
    """Where the level change starts: the last cell (a, or one of `ahead`) before the first one that is more than
    ground_tol below (sign -1) or above (+1) cell a. Every cell that sees the change ahead points to the same edge."""
    last = a
    for b in ahead:
        if sign * (column[b] - column[a]) > p["ground_tol"]:
            break
        last = b
    return last


def edges(heights, ground_y, p=DEPTH):
    """Masks (nz x nx) of descending and ascending edges, and the height change at each edge cell."""
    nz, nx = heights.shape
    drop, rise, dh_map = np.zeros((nz, nx), np.uint8), np.zeros((nz, nx), np.uint8), np.zeros((nz, nx))
    gap, gap_drop = int(round(p["max_gap"] / p["cell"])), int(round(p["max_gap_drop"] / p["cell"]))
    for x in range(nx):
        col = np.flatnonzero(np.isfinite(heights[:, x]))
        connected = len(col) > 0 and abs(heights[col[0], x] - ground_y) <= p["ground_tol"]
        for k, (a, b) in enumerate(zip(col, col[1:])):
            ahead = col[k + 1:][col[k + 1:] - a <= gap]
            far = col[k + 1:][col[k + 1:] - a <= gap_drop]
            if connected and len(ahead):
                lo, hi = far[np.argmin(heights[far, x])], ahead[np.argmax(heights[ahead, x])]
                d_lo, d_hi = heights[lo, x] - heights[a, x], heights[hi, x] - heights[a, x]
                need = p["min_grade"] if lo - a <= gap else p["min_grade_hidden"]
                if d_lo <= -p["min_drop"] and -d_lo / ((lo - a) * p["cell"]) >= need:
                    e = edge_cell(heights[:, x], a, far, -1, p)
                    drop[e, x], dh_map[e, x] = 1, d_lo
                    break                                  # the first level change of a column is the one ahead
                elif p["min_rise"] <= d_hi <= p["max_rise"] and d_hi / ((hi - a) * p["cell"]) >= p["min_grade"]:
                    beyond = heights[hi + 1:hi + 4, x]
                    if np.sum(np.abs(beyond - heights[hi, x]) <= p["plateau"]) >= 2:
                        e = edge_cell(heights[:, x], a, ahead, 1, p)
                        rise[e, x], dh_map[e, x] = 1, d_hi
                        break
            # The user's surface continues through gentle changes only (a slope, or less than ground_tol)
            dh, dz = heights[b, x] - heights[a, x], (b - a) * p["cell"]
            connected = connected and b - a <= gap and (abs(dh) / dz < p["min_grade"] or abs(dh) < p["ground_tol"])
    return drop, rise, dh_map


def components(mask, dh_map, z_edges, x_edges, ground_y, p=DEPTH):
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, p["close_cells"]), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    out = []
    for k in range(1, n):
        x, z, w, h = stats[k, :4]
        if w * p["cell"] < p["min_width"]:
            continue
        cells = (labels == k) & (mask > 0)
        out.append({"z_near": float(z_edges[z]), "z_far": float(z_edges[z + h]), "x_left": float(x_edges[x]),
                    "x_right": float(x_edges[x + w]), "dh": float(np.median(dh_map[cells])),
                    "width_m": float(w * p["cell"]), "ground_y": ground_y})
    return out


def detect(depth_m, confidence, K_depth, gravity, p=DEPTH):
    """Elevation-change components ahead ({kind, z_near, z_far, x_left, x_right, dh, width_m, ground_y}), or None
    when the depth map does not show enough ground just ahead to compare against (no evidence either way)."""
    P, _ = confident_points(depth_m, confidence, K_depth, p["min_conf"], p["step"])
    R = gravity_frame(gravity)
    Q = P @ R.T
    near = (Q[:, 2] >= p["ref_z"][0]) & (Q[:, 2] < p["ref_z"][1]) & (np.abs(Q[:, 0]) < p["ref_x"])
    if near.sum() < p["min_ref_points"]:
        return None
    nearest = near & (Q[:, 2] < np.percentile(Q[near, 2], 2) + p["near_band"])
    if nearest.sum() < p["min_ref_points"]:
        return None
    ground_y = float(np.percentile(Q[nearest, 1], 25))
    if not p["camera_height"][0] <= -ground_y <= p["camera_height"][1]:
        return None
    Q = Q[Q[:, 1] <= ground_y + p["max_above"]]
    heights, z_edges, x_edges = height_grid(Q, p)
    drop, rise, dh_map = edges(heights, ground_y, p)
    return ([dict(c, kind="elevation_drop") for c in components(drop, dh_map, z_edges, x_edges, ground_y, p)] +
            [dict(c, kind="elevation_rise") for c in components(rise, dh_map, z_edges, x_edges, ground_y, p)])


def to_image_box(hazard, gravity, K, W, H, depth_ahead=0.6):
    """The hazard's near edge as a flat box in the canonical RGB image: the ground quadrilateral from z_near to
    z_near + depth_ahead at the edge's height, projected with the RGB intrinsics K; None if behind the camera."""
    R = gravity_frame(gravity)
    y = hazard["ground_y"]
    corners = np.array([[x, y, z] for x in (hazard["x_left"], hazard["x_right"])
                        for z in (hazard["z_near"], hazard["z_near"] + depth_ahead)])
    P = corners @ R                                       # gravity frame -> camera frame (R is orthonormal)
    if np.any(P[:, 2] <= 0.05):
        return None
    uv = (K @ P.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    x1, y1 = np.clip(uv.min(0), 0, [W - 1, H - 1])
    x2, y2 = np.clip(uv.max(0), 0, [W - 1, H - 1])
    return (float(x1), float(y1), float(x2), float(y2)) if x2 - x1 >= 2 and y2 - y1 >= 2 else None
