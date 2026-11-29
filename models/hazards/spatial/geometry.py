"""Ground-plane geometry for one frame: horizon, walking corridor, ground contact, proximity, path relevance.

Model: pinhole camera at height h_c above a flat ground, pitched down by theta, rolled by phi, focal length f
(pixels). Image coordinates are rotated so u runs along the horizon and v points down, away from it, with the
origin at the apex (the point of the horizon straight ahead of the camera). A ground point at lateral offset X
and forward distance Z then lies at

    u = f X / Z_c,   v = f h_c / (Z_c cos theta),   with Z_c = Z cos theta + h_c sin theta

so  X / h_c = (u / v) / cos theta  and  Z / h_c = (f / v - sin theta cos theta) / cos^2 theta.

Everything is expressed in camera heights: the scale h_c itself is unknown from RGB alone, so no metric distance
is claimed. The corridor |X| <= k h_c is a triangle with its apex on the horizon whose slope k cos theta does
not depend on f.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional

import cv2
import numpy as np

# The bottom of these boxes is not on the ground (sign or signal heads on poles)
ELEVATED_CLASSES = {"traffic light", "stop sign", "parking meter"}


@dataclass
class SpatialConfig:
    focal_ratio: float = 0.75          # f / long image side: a typical phone main camera (26 mm equivalent)
    corridor_half_width: float = 0.45  # k, in camera heights: 0.6 m at a 1.3 m chest-height camera
    path_margin: float = 0.5           # relevance falls from 1 to 0 over this lateral gap (camera heights)
    lookahead: float = 10.0            # corridor length (camera heights)
    near: float = 3.0                  # distance bands (camera heights): near < 3, mid < 6, far beyond
    mid: float = 6.0
    edge_margin: float = 0.02          # a box bottom this close to the image bottom (fraction of H) is truncated


class Horizon(NamedTuple):
    y: float                # row where the horizon crosses the vertical centre line (pixels)
    roll: float = 0.0       # angle of the horizon line (radians, positive when it descends to the right)
    conf: float = 0.0       # 0 means prior only
    source: str = "prior"   # prior | vp | depth | imu
    heading: float = 0.0    # walking direction: its vanishing point's offset along the horizon from the camera's
                            # straight-ahead point (pixels). 0 when the user walks where the camera points


@dataclass
class SpatialObservation:
    cls: str
    contact: str             # visible | truncated | occluded | elevated | above_horizon
    distance: float          # camera heights to the contact point; nan if unknown; an upper bound unless visible
    lateral: tuple           # (left, right) edges of the footprint, camera heights, negative is left
    relevance: float         # 1 inside the corridor, falls linearly to 0 across the margin
    side: str                # left | ahead | right
    band: str                # near | mid | far | unknown
    conf: float = 0.0        # detector confidence
    track_id: Optional[int] = None


def focal_px(W, H, cfg: SpatialConfig) -> float:
    return cfg.focal_ratio * max(W, H)


def prior_horizon(W, H, cfg: SpatialConfig, pitch_deg: float = 0.0) -> Horizon:
    # A camera pitched down by theta sees the horizon f tan(theta) above the image centre
    return Horizon(H / 2 - focal_px(W, H, cfg) * math.tan(math.radians(pitch_deg)))


def apex(hz: Horizon, W, H):
    """Vanishing point of the walking direction: the foot of the perpendicular from the image centre to the
    horizon (the camera's straight-ahead direction), moved along the horizon by the heading offset."""
    c, s = math.cos(hz.roll), math.sin(hz.roll)
    t = (H / 2 - hz.y) * s + hz.heading
    return W / 2 + t * c, hz.y + t * s


def image_to_horizon(x, y, hz: Horizon, W, H):
    ax, ay = apex(hz, W, H)
    c, s = math.cos(hz.roll), math.sin(hz.roll)
    dx, dy = np.asarray(x, float) - ax, np.asarray(y, float) - ay
    return dx * c + dy * s, -dx * s + dy * c


def horizon_to_image(u, v, hz: Horizon, W, H):
    ax, ay = apex(hz, W, H)
    c, s = math.cos(hz.roll), math.sin(hz.roll)
    u, v = np.asarray(u, float), np.asarray(v, float)
    return ax + u * c - v * s, ay + u * s + v * c


def pitch(hz: Horizon, W, H, cfg: SpatialConfig) -> float:
    # The image centre sits at u = 0, v = f tan(theta) in horizon coordinates
    _, v_centre = image_to_horizon(W / 2, H / 2, hz, W, H)
    return math.atan2(float(v_centre), focal_px(W, H, cfg))


def ground_position(x, y, hz: Horizon, W, H, cfg: SpatialConfig):
    """Lateral offset X and forward distance Z of ground pixels, in camera heights (nan at or above the horizon)."""
    u, v = image_to_horizon(x, y, hz, W, H)
    theta, f = pitch(hz, W, H, cfg), focal_px(W, H, cfg)
    v = np.where(v > 1e-6, v, np.nan)
    lateral = u / v / math.cos(theta)
    distance = (f / v - math.sin(theta) * math.cos(theta)) / math.cos(theta) ** 2
    return lateral, distance


def corridor_polygon(hz: Horizon, W, H, cfg: SpatialConfig, half_width: Optional[float] = None):
    """Corridor |X| <= k out to the lookahead distance, clipped to the image, as an (N, 2) float array."""
    k = cfg.corridor_half_width if half_width is None else half_width
    theta, f = pitch(hz, W, H, cfg), focal_px(W, H, cfg)
    v_min = f / (cfg.lookahead * math.cos(theta) ** 2 + math.sin(theta) * math.cos(theta))
    v_far = 4.0 * (W + H)              # far enough below the image that the clip removes it
    slope = k * math.cos(theta)
    u = [-slope * v_min, slope * v_min, slope * v_far, -slope * v_far]
    xs, ys = horizon_to_image(u, [v_min, v_min, v_far, v_far], hz, W, H)
    quad = np.float32(np.stack([xs, ys], 1))
    rect = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    area, poly = cv2.intersectConvexConvex(quad, rect)
    return poly.reshape(-1, 2) if area > 0 and poly is not None else np.zeros((0, 2), np.float32)


def contact_state(det, H, cfg: SpatialConfig, others=()) -> str:
    x1, _, x2, y2 = det.xyxy
    if det.cls in ELEVATED_CLASSES:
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


def observe(det, hz: Horizon, W, H, cfg: SpatialConfig, others=(), track_id=None) -> SpatialObservation:
    x1, _, x2, y2 = det.xyxy
    # Footprint at the bottom edge. This also holds for flat boxes (surface damage): a column's lateral offset
    # X ~ (x - x_apex) / (y - y_horizon) only grows towards the horizon, so a box edge is nearest the corridor
    # at its bottom row
    lat, _ = ground_position([x1, x2], [y2, y2], hz, W, H, cfg)
    _, dist = ground_position(det.cx, y2, hz, W, H, cfg)
    dist = float(dist)
    contact = contact_state(det, H, cfg, others)
    k = cfg.corridor_half_width
    if np.isnan(dist):
        # No ground contact below the horizon: only the bearing is known, so relevance stays undecided
        contact = "above_horizon" if contact != "elevated" else contact
        u, _ = image_to_horizon(det.cx, y2, hz, W, H)
        side = "left" if u < 0 else "right"
        return SpatialObservation(det.cls, contact, math.nan, (math.nan, math.nan), 0.5, side, "unknown",
                                  det.conf, track_id)
    lo, hi = float(np.nanmin(lat)), float(np.nanmax(lat))
    gap = max(0.0, lo - k, -k - hi)
    relevance = 1.0 - min(gap / cfg.path_margin, 1.0)
    side = "ahead" if gap == 0 else ("left" if hi < -k else "right")
    band = "near" if dist < cfg.near else ("mid" if dist < cfg.mid else "far")
    return SpatialObservation(det.cls, contact, dist, (lo, hi), relevance, side, band, det.conf, track_id)
