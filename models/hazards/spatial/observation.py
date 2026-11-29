"""Observations of single detections: ground contact, distance, footprint, path relevance and their uncertainty.

Uses the ground-plane geometry of geometry.py and the class kinds of classes.py (upright, flat, elevated).
Distances are in camera heights: no metric distance is claimed from RGB alone.

Horizon uncertainty: the horizon row has a 1-sigma error sigma_y ~ f sigma_theta / cos^2 theta pixels, with a
pitch error sigma_theta that depends on the horizon's source. The same box
is placed under the horizon moved up and down by sigma_y; the spread of the three distances and relevances is
reported. Since d ~ f / v (v: rows below the horizon), a near object (large v) is robust and a far one is not:
delta d / d ~ sigma_y / v.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from models.hazards.spatial.geometry import Horizon, SpatialConfig, focal_px, ground_position, image_to_horizon, pitch
from models.hazards.spatial.classes import profile

# 1-sigma pitch error of the horizon by source, degrees. v0 measured 3-8 deg for a fixed horizon under camera motion
# (4-10 % of H at f = 720 px) and 0.5-0.7 deg for the vanishing point in scenes with ground lines; a phone IMU
# gives pitch to about 0.5 deg. A vanishing point's error grows as its confidence falls
HORIZON_SIGMA_DEG = {"prior": 5.0, "fixed": 5.0, "imu": 0.5, "depth": 0.5, "truth": 0.0}


@dataclass
class SpatialObservation:
    cls: str
    contact: str             # visible | truncated | occluded | elevated | above_horizon | off_ground
    distance: float          # camera heights to the contact point; nan if unknown; an upper bound unless visible
    lateral: tuple           # (left, right) edges of the footprint, camera heights, negative is left
    relevance: float         # 1 inside the corridor, falls linearly to 0 across the margin
    side: str                # left | ahead | right
    band: str                # near | mid | far | unknown
    conf: float = 0.0        # detector confidence
    track_id: Optional[int] = None
    kind: str = "upright"    # upright | flat | elevated (classes.py)
    far: float = math.nan    # flat objects: distance of the far edge (box top)
    distance_range: tuple = (math.nan, math.nan)  # distance with the horizon moved by -/+ one sigma
    relevance_range: tuple = (0.0, 1.0)            # relevance over the same horizon interval


def horizon_sigma(hz: Horizon, W, H, cfg: SpatialConfig) -> float:
    """1-sigma error of the horizon row in pixels: the horizon sits f tan(theta) above the image centre, so a pitch
    error delta moves it by f (tan(|theta| + delta) - tan|theta|)."""
    deg = 0.7 + 3.0 * (1 - hz.conf) if hz.source == "vp" else HORIZON_SIGMA_DEG.get(hz.source, 5.0)
    theta = min(abs(pitch(hz, W, H, cfg)), math.radians(80))
    return focal_px(W, H, cfg) * (math.tan(theta + math.radians(deg)) - math.tan(theta))


def contact_state(det, H, cfg: SpatialConfig, others=(), kind="upright") -> str:
    x1, _, x2, y2 = det.xyxy
    if kind == "elevated":
        return "elevated"
    if y2 >= H * (1 - cfg.edge_margin):
        return "truncated"
    for o in others:
        if o is det:
            continue
        ox1, oy1, ox2, oy2 = o.xyxy
        # Another box that covers this box's bottom edge and stands lower may hide its true contact point
        overlap = max(0.0, min(x2, ox2) - max(x1, ox1))
        if oy1 < y2 < oy2 and oy2 > y2 + 0.01 * H and overlap >= 0.3 * (x2 - x1):
            return "occluded"
    return "visible"


def place(det, hz: Horizon, W, H, cfg: SpatialConfig):
    """Distance (bottom centre), lateral footprint (bottom corners) and relevance; nan / 0.5 above the horizon.

    The footprint is taken at the bottom edge for upright and flat boxes alike: a column's lateral offset
    X ~ (x - x_apex) / (y - y_horizon) only grows towards the horizon, so a box is nearest the corridor at its
    bottom row (the far edge of surface damage can never be more relevant than its near edge).
    """
    x1, _, x2, y2 = det.xyxy
    lat, _ = ground_position([x1, x2], [y2, y2], hz, W, H, cfg)
    dist = float(ground_position(det.cx, y2, hz, W, H, cfg)[1])
    if np.isnan(dist):
        return math.nan, (math.nan, math.nan), 0.5, math.nan
    lo, hi = float(np.nanmin(lat)), float(np.nanmax(lat))
    k = cfg.corridor_half_width
    gap = max(0.0, lo - k, -k - hi)
    return dist, (lo, hi), 1.0 - min(gap / cfg.path_margin, 1.0), gap


def observe(det, hz: Horizon, W, H, cfg: SpatialConfig, others=(), track_id=None) -> SpatialObservation:
    kind = profile(det.cls).kind
    contact = contact_state(det, H, cfg, others, kind)
    dist, lateral, relevance, gap = place(det, hz, W, H, cfg)
    # Horizon uncertainty: the same box under a horizon one sigma higher and lower bounds distance and relevance
    sigma = horizon_sigma(hz, W, H, cfg)
    alt = [place(det, hz._replace(y=hz.y + s), W, H, cfg) for s in (-sigma, sigma)] if sigma > 0 else []
    dists = [dist] + [a[0] for a in alt]
    rels = [relevance] + [a[2] for a in alt]
    dist_range = (float(np.nanmin(dists)) if not np.all(np.isnan(dists)) else math.nan,
                  math.inf if np.any(np.isnan(dists)) else float(max(dists)))
    common = dict(conf=det.conf, track_id=track_id, kind=kind, distance_range=dist_range,
                  relevance_range=(min(rels), max(rels)))
    if np.isnan(dist):
        # No ground contact below the horizon: only the bearing is known, so relevance stays undecided
        contact = "above_horizon" if contact != "elevated" else contact
        u, _ = image_to_horizon(det.cx, det.xyxy[3], hz, W, H)
        return SpatialObservation(det.cls, contact, math.nan, lateral, 0.5, "left" if u < 0 else "right",
                                  "unknown", **common)
    far = math.nan
    if kind == "flat":
        far = float(ground_position(det.cx, det.xyxy[1], hz, W, H, cfg)[1])
        if np.isnan(far):
            # A ground patch cannot reach above the horizon: the horizon or the view (top-down photo) is wrong
            contact = "off_ground"
    k = cfg.corridor_half_width
    side = "ahead" if gap == 0 else ("left" if lateral[1] < -k else "right")
    band = "near" if dist < cfg.near else ("mid" if dist < cfg.mid else "far")
    return SpatialObservation(det.cls, contact, dist, lateral, relevance, side, band, far=far, **common)
