"""Ground-plane geometry for one frame: horizon, camera pitch and yaw, ground positions, walking corridor.

Model: pinhole camera at height h_c above a flat ground, pitched down by theta, rolled by phi, focal length f
(pixels). Image coordinates are rotated so u runs along the horizon and v points down, away from it, with the
origin at the apex (the point of the horizon straight ahead of the camera). A ground point at lateral offset X
and forward distance Z (camera's forward frame) then lies at

    u = f X / Z_c,   v = f h_c / (Z_c cos theta),   with Z_c = Z cos theta + h_c sin theta

so  X / h_c = (u / v) / cos theta  and  Z / h_c = (f / v - sin theta cos theta) / cos^2 theta.
When the user walks in a direction at angle psi from the camera's forward direction (Horizon.heading, e.g. from an
IMU), the walking frame is this frame rotated by psi on the ground.

Everything is expressed in camera heights: the scale h_c itself is unknown from RGB alone, so no metric distance
is claimed. Without yaw the corridor |X| <= k h_c is a triangle with its apex on the horizon whose slope
k cos theta does not depend on f.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional

import cv2
import numpy as np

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
    heading_sd: float = 0.0  # 1-sigma uncertainty of the walking direction (radians); 0 = taken as exact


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


def yaw(hz: Horizon, W, H, cfg: SpatialConfig) -> float:
    """Angle psi from the camera's forward direction to the walking direction, on the ground (right positive).

    A ground direction at angle psi has its vanishing point at u = f tan(psi) / cos(theta) along the horizon.
    """
    return math.atan(hz.heading * math.cos(pitch(hz, W, H, cfg)) / focal_px(W, H, cfg))


def heading_for(hz: Horizon, psi, W, H, cfg: SpatialConfig) -> float:
    """Heading offset along the horizon (pixels) of a walking direction at angle psi: the inverse of yaw."""
    return focal_px(W, H, cfg) * math.tan(psi) / math.cos(pitch(hz, W, H, cfg))


def ground_position(x, y, hz: Horizon, W, H, cfg: SpatialConfig):
    """Lateral offset X and forward distance Z of ground pixels in the walking frame, in camera heights.

    nan at or above the horizon. Computed in the camera's forward frame (apex without heading), then rotated by psi.
    """
    u, v = image_to_horizon(x, y, hz._replace(heading=0.0), W, H)
    theta, f, psi = pitch(hz, W, H, cfg), focal_px(W, H, cfg), yaw(hz, W, H, cfg)
    v = np.where(v > 1e-6, v, np.nan)
    lateral = u / v / math.cos(theta)
    distance = (f / v - math.sin(theta) * math.cos(theta)) / math.cos(theta) ** 2
    return (lateral * math.cos(psi) - distance * math.sin(psi),
            lateral * math.sin(psi) + distance * math.cos(psi))


def ground_to_image(X, Z, hz: Horizon, W, H, cfg: SpatialConfig):
    """Pixels of ground points given in the walking frame (camera heights): the inverse of ground_position."""
    theta, f, psi = pitch(hz, W, H, cfg), focal_px(W, H, cfg), yaw(hz, W, H, cfg)
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    x_cam, z_cam = X * math.cos(psi) + Z * math.sin(psi), -X * math.sin(psi) + Z * math.cos(psi)
    depth = z_cam * math.cos(theta) + math.sin(theta)       # camera-axis depth Z_c / h_c
    return horizon_to_image(f * x_cam / depth, f / (depth * math.cos(theta)), hz._replace(heading=0.0), W, H)


def corridor_polygon(hz: Horizon, W, H, cfg: SpatialConfig, half_width: Optional[float] = None):
    """Corridor |X| <= k, 0 <= Z <= lookahead (walking frame), clipped to the image, as an (N, 2) float array.

    The part behind or level with the camera (depth Z_c / h_c below 0.05) is cut off before projecting.
    """
    k = cfg.corridor_half_width if half_width is None else half_width
    theta, psi = pitch(hz, W, H, cfg), yaw(hz, W, H, cfg)
    def depth(p):
        return (-p[0] * math.sin(psi) + p[1] * math.cos(psi)) * math.cos(theta) + math.sin(theta) - 0.05
    quad = [np.array(p, float) for p in ((-k, 0.0), (k, 0.0), (k, cfg.lookahead), (-k, cfg.lookahead))]
    front = []
    for a, b in zip(quad, quad[1:] + quad[:1]):       # Sutherland-Hodgman clip against one line
        da, db = depth(a), depth(b)
        if da >= 0:
            front.append(a)
        if da * db < 0:
            front.append(a + (b - a) * da / (da - db))
    if len(front) < 3:
        return np.zeros((0, 2), np.float32)
    xs, ys = ground_to_image([p[0] for p in front], [p[1] for p in front], hz, W, H, cfg)
    rect = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    area, poly = cv2.intersectConvexConvex(np.float32(np.stack([xs, ys], 1)), rect)
    return poly.reshape(-1, 2) if area > 0 and poly is not None else np.zeros((0, 2), np.float32)
