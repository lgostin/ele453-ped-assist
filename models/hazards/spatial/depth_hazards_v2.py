"""LiDAR level changes, experimental v2 (lidar_levelchange_dev_v2): v1 with one targeted correction for steep slopes.

v1 (depth_hazards.py, frozen) accepts a descending edge whose lower surface lies beyond max_gap at a grade of only
min_grade_hidden (0.2), because a real drop hides the ground behind it. It never checks that anything is hidden, so a
continuous downhill of about 20 % qualifies (synthetic fixture slope_down_20pct, and 10 false drops on the night walk).
v2 accepts that relaxed grade only with evidence of a discontinuity between the edge cell a and the lowest cell lo:
  1. an occlusion gap: >= gap_cells consecutive empty rows strictly between a and lo (0.2 m unobserved) across
     which the surface falls at >= steep_grade (iteration 2; sparse far cells of a receding slope also leave
     gaps, but the slope falls gently across them), or
  2. a locally steep section: observed rows i and i + steep_cells (a <= i, i + steep_cells <= lo) with a fall of
     at least steep_grade over steep_cells cells (0.35 over 0.3 m: a riser over a tread, or a kerb's face).
A uniformly gentle, fully observed descent is a slope: no edge, and it stays the user's connected surface.
Everything else is v1: the points, reference, grid, near rule, rises, connectivity, components and the image box
(their functions are imported, not copied). Proposal and pre-registered criteria:
docs/decisions/2026-11-30-lidar-v2-slope-proposal.md. Not deployed.
"""
from __future__ import annotations

import numpy as np

from models.hazards.spatial import depth_hazards as v1
from models.hazards.spatial.depth_plane import confident_points, gravity_frame

VERSION = "lidar_levelchange_dev_v2"
# Iteration 2 (docs/decisions/2026-11-30-lidar-v2-slope-proposal.md section 7): a gap counts only if the fall across
# it is steep; iteration 1 (gap_needs_steep False) failed S1 because sparse far cells look like gaps
DEPTH_V2 = {**v1.DEPTH, "gap_cells": 2, "steep_cells": 3, "steep_grade": 0.35, "gap_needs_steep": True}
DEPTH_V2_ITER1 = {**DEPTH_V2, "gap_needs_steep": False}


def discontinuity(column, a, lo, p=DEPTH_V2):
    """True when the profile from row a to row lo has an occlusion gap or a locally steep section."""
    rows = np.flatnonzero(np.isfinite(column[a:lo + 1])) + a
    for i, j in zip(rows, rows[1:]):            # consecutive observed rows around each empty run
        fall = (column[i] - column[j]) / ((j - i) * p["cell"])
        if j - i - 1 >= p["gap_cells"] and (not p["gap_needs_steep"] or fall >= p["steep_grade"]):
            return True
    w = p["steep_cells"]
    for i in range(a, lo - w + 1):
        if np.isfinite(column[i]) and np.isfinite(column[i + w]) and \
                (column[i] - column[i + w]) / (w * p["cell"]) >= p["steep_grade"]:
            return True
    return False


def edges(heights, ground_y, p=DEPTH_V2):
    """depth_hazards.edges with the v2 test on the hidden-gap branch (marked below); otherwise line for line v1."""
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
                # v2: the relaxed grade needs evidence that something is hidden or abrupt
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


def detect(depth_m, confidence, K_depth, gravity, p=DEPTH_V2):
    """depth_hazards.detect with the v2 edges: components, or None without a ground reference (no evidence)."""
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
