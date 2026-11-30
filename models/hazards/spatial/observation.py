"""Observations of single detections: ground contact, distance, footprint, path relevance and their uncertainty.

Uses the ground-plane geometry of geometry.py and the class kinds of classes.py (upright, flat, elevated).
Distances are in camera heights: no metric distance is claimed from RGB alone.

Uncertainty: the horizon row has a 1-sigma error sigma_y ~ f sigma_theta / cos^2 theta pixels, with a pitch error
sigma_theta that depends on the horizon's source, and the walking direction has a 1-sigma error sigma_psi
(Horizon.heading_sd, walking.py). The same box is placed under the horizon moved up and down by sigma_y, and with
the walking direction at both ends of [psi - sigma_psi, psi + sigma_psi] and at the object's own bearing when that
lies inside (the corridor pointing straight at it); the spread of the distances and relevances is reported. Since
d ~ f / v (v: rows below the horizon), a near object (large v) is robust and a far one is not: delta d / d ~ sigma_y / v.

Footprint: by default the lateral interval of the box's bottom corners (conservative: a long object seen at an
angle, such as a railing along the path or a parked car, has its inner box edge from its far end, which the bottom
row pulls inwards). With the ground region, the contact profile is used instead: in every column of the box, the
lowest pixel that does not look like the walkable ground is where the object meets the ground in that column; each
such point gets its own lateral offset. The profile can only move the footprint outwards, never inwards, and the box
value stays the upper end of the relevance range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from models.hazards.spatial.geometry import (Horizon, SpatialConfig, focal_px, ground_position, heading_for,
                                             image_to_horizon, pitch, yaw)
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
    relevance_range: tuple = (0.0, 1.0)            # relevance over the horizon and walking-direction intervals
    footprint: str = "box"   # box | profile (ground-contact profile from the ground region)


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


def contact_profile(box, mask, scale, min_px=6, reach=0.25):
    """Per mask column inside the box, the lowest pixel that is not ground-like: image points (xs, ys), or None
    without usable evidence. The box bottom is the object's lowest point, so the profile must reach it in some column
    (within reach x the box height); otherwise the mask has not resolved the object (a small far object is closed
    into the ground at the mask's 160 px width, or the object looks like the ground) and the box is used instead."""
    Hm, Wm = mask.shape
    c1, r1 = max(int(box[0] * scale), 0), max(int(box[1] * scale), 0)
    c2, r2 = min(int(math.ceil(box[2] * scale)), Wm), min(int(math.ceil(box[3] * scale)), Hm)
    if c2 - c1 < min_px or r2 - r1 < min_px:
        return None
    solid = mask[r1:r2, c1:c2] == 0
    cols = np.nonzero(solid.any(0))[0]
    if len(cols) < 2:
        return None
    lowest = (r2 - r1) - 1 - np.argmax(solid[::-1, cols], 0)
    if lowest.max() < (r2 - r1) - 1 - max(2.0, reach * (r2 - r1)):
        return None
    return (c1 + cols + 0.5) / scale, (r1 + lowest + 1.0) / scale


def place(det, hz: Horizon, W, H, cfg: SpatialConfig, profile_pts=None):
    """Distance (bottom centre), lateral footprint and relevance; nan / 0.5 above the horizon.

    The footprint is the bottom corners of the box, or the contact profile when given. For the box: a column's
    lateral offset X ~ (x - x_apex) / (y - y_horizon) only grows towards the horizon, so a box is nearest the
    corridor at its bottom row (the far edge of surface damage can never be more relevant than its near edge).
    """
    x1, _, x2, y2 = det.xyxy
    xs, ys = ([x1, x2], [y2, y2]) if profile_pts is None else profile_pts
    lat, _ = ground_position(xs, ys, hz, W, H, cfg)
    dist = float(ground_position(det.cx, y2, hz, W, H, cfg)[1])
    if np.isnan(dist) or np.all(np.isnan(lat)):
        return math.nan, (math.nan, math.nan), 0.5, math.nan
    lo, hi = float(np.nanmin(lat)), float(np.nanmax(lat))
    k = cfg.corridor_half_width
    gap = max(0.0, lo - k, -k - hi)
    return dist, (lo, hi), 1.0 - min(gap / cfg.path_margin, 1.0), gap


def observe(det, hz: Horizon, W, H, cfg: SpatialConfig, others=(), track_id=None, ground=None) -> SpatialObservation:
    """ground: optional (mask, scale) of the ground region, for the contact-profile footprint of upright objects."""
    kind = profile(det.cls).kind
    contact = contact_state(det, H, cfg, others, kind)
    pts = contact_profile(det.xyxy, *ground) if ground is not None and kind == "upright" else None
    dist, lateral, relevance, gap = place(det, hz, W, H, cfg, pts)
    # Horizon uncertainty: the same box under a horizon one sigma higher and lower bounds distance and relevance;
    # walking-direction uncertainty: the same box with the walking direction turned by -/+ one sigma
    sigma = horizon_sigma(hz, W, H, cfg)
    variants = [hz._replace(y=hz.y + s) for s in (-sigma, sigma)] if sigma > 0 else []
    if hz.heading_sd > 0:
        # Relevance over the walking-direction interval [psi - sd, psi + sd]: lowest at an end, highest where the
        # corridor points straight at the object (its bearing beta, clipped to the interval)
        psi, sd = yaw(hz, W, H, cfg), hz.heading_sd
        X, Z = ground_position(det.cx, det.xyxy[3], hz._replace(heading=0.0), W, H, cfg)
        beta = math.atan2(float(X), float(Z)) if np.isfinite(X) else psi
        angles = (psi - sd, psi + sd, min(max(beta, psi - sd), psi + sd))
        variants += [hz._replace(heading=heading_for(hz, float(np.clip(a, -1.4, 1.4)), W, H, cfg)) for a in angles]
    alt = [place(det, v, W, H, cfg, pts) for v in variants]
    dists = [dist] + [a[0] for a in alt]
    rels = [relevance] + [a[2] for a in alt]
    if pts is not None:
        rels.append(place(det, hz, W, H, cfg)[2])      # the box footprint stays the upper end
    dist_range = (float(np.nanmin(dists)) if not np.all(np.isnan(dists)) else math.nan,
                  math.inf if np.any(np.isnan(dists)) else float(max(dists)))
    common = dict(conf=det.conf, track_id=track_id, kind=kind, distance_range=dist_range,
                  relevance_range=(min(rels), max(rels)), footprint="box" if pts is None else "profile")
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
