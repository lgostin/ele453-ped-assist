"""LiDAR level changes, experimental v4 (lidar_levelchange_dev_v4): iteration 3 with two targeted corrections.

Iteration 3 (depth_hazards_v3.py) measures the evidence of a discontinuity in the hidden-gap branch as a fall
F_ij = h_i + s_i (j - i) c - h_j below the local surface gradient s_i. Diagnosed on development data
(docs/decisions/2026-12-01-lidar-v4-registration.md section 1), it fails because:
  - at a stair top the accepting cell lies just beyond the grid's start, where fewer than 3 rows are observed, so s_i
    is undefined and the column gives no evidence: components become narrower or move down the flight, the boxes of
    consecutive frames overlap less than the tracker's IoU 0.3 and confirmation comes 0.3 s late (also S2);
  - past a steep crest the downhill is seen at grazing incidence, with 1-2 points per cell, and those sparse cells
    were taken for an occlusion gap (S4).
v4 changes only these two points:
  A. where s_i is undefined and row i lies ref_gradient_reach (0.2-1.5 m) beyond the frame's ground reference, s_i is
     the least-squares slope through the reference point (its median distance, the reference height) and the
     observed rows of the window: the user's own surface continued to the first cells of the column;
  B. an occlusion gap needs >= gap_cells consecutive rows without any confident point (hidden ground returns none).
Everything else is iteration 3, and through it v1. Not deployed.
"""
from __future__ import annotations

import numpy as np

from models.hazards.spatial import depth_hazards as v1
from models.hazards.spatial import depth_hazards_v3 as v3
from models.hazards.spatial.depth_plane import confident_points, gravity_frame

VERSION = "lidar_levelchange_dev_v4"
DEPTH_V4 = {**v3.DEPTH_V3, "ref_gradient_reach": (0.2, 1.5)}


def point_counts(Q, p=DEPTH_V4):
    """Confident points per cell (nz x nx), binned exactly as depth_hazards.height_grid."""
    c, (z0, z1) = p["cell"], p["z_range"]
    nz, nx = int(round((z1 - z0) / c)), int(round(2 * p["x_half"] / c))
    iz = np.floor((Q[:, 2] - z0) / c).astype(int)
    ix = np.floor((Q[:, 0] + p["x_half"]) / c).astype(int)
    ok = (iz >= 0) & (iz < nz) & (ix >= 0) & (ix < nx)
    return np.bincount(iz[ok] * nx + ix[ok], minlength=nz * nx).reshape(nz, nx)


def local_gradient(column, i, ref, p=DEPTH_V4):
    """v3's local gradient, or (correction A) the slope through the reference point and the window's observed rows."""
    s = v3.local_gradient(column, i, p)
    z_ref, y_ref = ref
    z = p["z_range"][0] + (np.arange(len(column)) + 0.5) * p["cell"]       # row centres, metres ahead
    near, far = p["ref_gradient_reach"]
    if s is not None or not near <= z[i] - z_ref <= far:
        return s
    start = max(i - p["slope_cells"] + 1, 0)
    rows = np.flatnonzero(np.isfinite(column[start:i + 1])) + start
    zs, hs = np.r_[z_ref, z[rows]], np.r_[y_ref, column[rows]]
    return float(np.sum((zs - zs.mean()) * (hs - hs.mean())) / np.sum((zs - zs.mean()) ** 2))


def falls_below_surface(column, i, j, ref, p=DEPTH_V4):
    """F_ij >= excess_drop with the v4 gradient; False without one."""
    s = local_gradient(column, i, ref, p)
    return s is not None and column[i] + s * (j - i) * p["cell"] - column[j] >= p["excess_drop"]


def shadowed(counts, i, j, p=DEPTH_V4):
    """True when rows strictly between i and j hold >= gap_cells consecutive rows without any point (correction B)."""
    run = 0
    for n in counts[i + 1:j]:
        run = run + 1 if n == 0 else 0
        if run >= p["gap_cells"]:
            return True
    return False


def discontinuity(column, counts, a, lo, ref, p=DEPTH_V4):
    """Iteration 3's test with corrections A and B: a shadowed gap or a steep window below the local surface."""
    rows = np.flatnonzero(np.isfinite(column[a:lo + 1])) + a
    for i, j in zip(rows, rows[1:]):
        if j - i - 1 >= p["gap_cells"] and shadowed(counts, i, j, p) and falls_below_surface(column, i, j, ref, p):
            return True
    w = p["steep_cells"]
    return any(np.isfinite(column[i + w]) and falls_below_surface(column, i, i + w, ref, p) for i in rows if i + w <= lo)


def edges(heights, counts, ground_y, z_ref, p=DEPTH_V4):
    """depth_hazards.edges with the v4 test on the hidden-gap branch (marked below); otherwise line for line v1."""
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
                # v4: the relaxed grade needs a shadowed gap or a steep window below the local surface
                if d_lo <= -p["min_drop"] and -d_lo / ((lo - a) * p["cell"]) >= need and \
                        (not hidden or discontinuity(heights[:, x], counts[:, x], a, lo, (z_ref, ground_y), p)):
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


def detect(depth_m, confidence, K_depth, gravity, p=DEPTH_V4):
    """depth_hazards.detect with the v4 edges: components, or None without a ground reference (no evidence)."""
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
    z_ref = float(np.median(Q[nearest, 2]))
    Q = Q[Q[:, 1] <= ground_y + p["max_above"]]
    heights, z_edges, x_edges = v1.height_grid(Q, p)
    drop, rise, dh_map = edges(heights, point_counts(Q, p), ground_y, z_ref, p)
    return ([dict(c, kind="elevation_drop") for c in v1.components(drop, dh_map, z_edges, x_edges, ground_y, p)] +
            [dict(c, kind="elevation_rise") for c in v1.components(rise, dh_map, z_edges, x_edges, ground_y, p)])
