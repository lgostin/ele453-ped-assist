"""LiDAR level changes, experimental v3 (lidar_levelchange_dev_v3): iteration 3 of the steep-slope correction.

v1 (depth_hazards.py, frozen) accepts a descending edge whose lower surface lies beyond max_gap at a grade of only
min_grade_hidden (0.2), because a real drop hides the ground behind it, so a continuous downhill of about 20 % gives
false drops. v2 (depth_hazards_v2.py) asks for evidence of a discontinuity, but measures it with an absolute grade
(0.35): it loses a kerb whose occlusion gap falls at 0.26-0.33 and keeps a false drop on a 30 % slope.
v3 measures the fall relative to the surface's own local gradient. For an observed row i, s_i is the least-squares
slope of the observed rows in the previous slope_cells (0.6 m, at least slope_min_cells of them), and the detrended
fall to a later row j is F_ij = h_i + s_i (j - i) c - h_j: about 0 on a slope of any grade, about h behind a drop of
depth h. In the hidden-gap branch only, the relaxed grade needs, between the edge cell a and the lowest cell lo:
  1. an occlusion gap: consecutive observed rows i < j with >= gap_cells empty rows between them and F_ij >= excess_drop,
  2. or a locally steep section: observed rows i and i + steep_cells with F >= excess_drop (a riser over a tread).
Everything else is v1 (its functions are imported, not copied). Registration, criteria and held-out protocol:
docs/decisions/2026-12-01-lidar-v3-registration.md. Not deployed.
"""
from __future__ import annotations

import numpy as np

from models.hazards.spatial import depth_hazards as v1
from models.hazards.spatial.depth_plane import confident_points, gravity_frame

VERSION = "lidar_levelchange_dev_v3"
DEPTH_V3 = {**v1.DEPTH, "gap_cells": 2, "steep_cells": 3, "slope_cells": 6, "slope_min_cells": 3, "excess_drop": 0.10}


def local_gradient(column, i, p=DEPTH_V3):
    """Least-squares slope (height per metre) of the observed rows i - slope_cells < k <= i, or None if too few."""
    start = max(i - p["slope_cells"] + 1, 0)
    rows = np.flatnonzero(np.isfinite(column[start:i + 1])) + start
    if len(rows) < p["slope_min_cells"]:
        return None
    z, h = rows * p["cell"], column[rows]
    return float(np.sum((z - z.mean()) * (h - h.mean())) / np.sum((z - z.mean()) ** 2))


def falls_below_surface(column, i, j, p=DEPTH_V3):
    """True when row j lies at least excess_drop below row i's surface extended at its local gradient s_i:
    F_ij = h_i + s_i (j - i) c - h_j. Without a gradient there is nothing to compare against (False)."""
    s = local_gradient(column, i, p)
    return s is not None and column[i] + s * (j - i) * p["cell"] - column[j] >= p["excess_drop"]


def discontinuity(column, a, lo, p=DEPTH_V3):
    """True when the profile from row a to row lo has an occlusion gap or a steep section that falls below the
    local surface."""
    rows = np.flatnonzero(np.isfinite(column[a:lo + 1])) + a
    for i, j in zip(rows, rows[1:]):            # consecutive observed rows around each empty run
        if j - i - 1 >= p["gap_cells"] and falls_below_surface(column, i, j, p):
            return True
    w = p["steep_cells"]
    return any(np.isfinite(column[i + w]) and falls_below_surface(column, i, i + w, p) for i in rows if i + w <= lo)


def edges(heights, ground_y, p=DEPTH_V3):
    """depth_hazards.edges with the v3 test on the hidden-gap branch (marked below); otherwise line for line v1."""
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
                hidden = lo - a > gap
                need = p["min_grade_hidden"] if hidden else p["min_grade"]
                # v3: the relaxed grade needs a fall below the local surface (hidden gap or steep section)
                if d_lo <= -p["min_drop"] and -d_lo / ((lo - a) * p["cell"]) >= need and \
                        (not hidden or discontinuity(heights[:, x], a, lo, p)):
                    e = v1.edge_cell(heights[:, x], a, far, -1, p)
                    drop[e, x], dh_map[e, x] = 1, d_lo
                    break
                elif p["min_rise"] <= d_hi <= p["max_rise"] and d_hi / ((hi - a) * p["cell"]) >= p["min_grade"]:
                    beyond = heights[hi + 1:hi + 4, x]
                    if np.sum(np.abs(beyond - heights[hi, x]) <= p["plateau"]) >= 2:
                        e = v1.edge_cell(heights[:, x], a, ahead, 1, p)
                        rise[e, x], dh_map[e, x] = 1, d_hi
                        break
            dh, dz = heights[b, x] - heights[a, x], (b - a) * p["cell"]
            connected = connected and b - a <= gap and (abs(dh) / dz < p["min_grade"] or abs(dh) < p["ground_tol"])
    return drop, rise, dh_map


def detect(depth_m, confidence, K_depth, gravity, p=DEPTH_V3):
    """depth_hazards.detect with the v3 edges: components, or None without a ground reference (no evidence)."""
    Q = confident_points(depth_m, confidence, K_depth, p["min_conf"], p["step"])[0] @ gravity_frame(gravity).T
    near = (Q[:, 2] >= p["ref_z"][0]) & (Q[:, 2] < p["ref_z"][1]) & (np.abs(Q[:, 0]) < p["ref_x"])
    if near.sum() < p["min_ref_points"]:
        return None
    nearest = near & (Q[:, 2] < np.percentile(Q[near, 2], 2) + p["near_band"])
    if nearest.sum() < p["min_ref_points"]:
        return None
    ground_y = float(np.percentile(Q[nearest, 1], 25))
    if not p["camera_height"][0] <= -ground_y <= p["camera_height"][1]:
        return None
    heights, z_edges, x_edges = v1.height_grid(Q[Q[:, 1] <= ground_y + p["max_above"]], p)
    drop, rise, dh_map = edges(heights, ground_y, p)
    return ([dict(c, kind="elevation_drop") for c in v1.components(drop, dh_map, z_edges, x_edges, ground_y, p)] +
            [dict(c, kind="elevation_rise") for c in v1.components(rise, dh_map, z_edges, x_edges, ground_y, p)])
