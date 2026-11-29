"""Horizon estimation from image lines, and its temporal smoothing.

Lines parallel to the ground (curbs, paver joints, facade courses, railings) meet at vanishing points on the
horizon. The strongest vanishing point of the oblique segments fixes the horizon row; near-vertical segments
(poles, building edges) fix the roll. Without enough lines the previous estimate, or the prior, is kept.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from models.hazards.spatial.geometry import Horizon

# Canny / Hough settings chosen on WalkScapes train (spatial_tune_horizon.py): curb and paving edges are long but
# low-contrast, so low thresholds and short segments are needed
PARAMS = {
    "work_width": 320,          # segments are found on a copy this wide
    "canny_low": 30, "canny_high": 90,
    "hough_threshold": 25, "min_length": 0.03, "max_gap": 4,   # min_length: fraction of the work-image diagonal
    "flat_deg": 8.0,            # segments within this of horizontal are parallel to the image (no finite VP)
    "vertical_deg": 20.0,       # segments within this of vertical are used for roll
    "top_segments": 40,         # vanishing-point candidates come from pairs of the longest oblique segments
    "inlier_deg": 2.0,          # a segment supports a VP when it points at it within this angle
    "max_pitch_deg": 40.0,
}


def line_segments(image_bgr, p=PARAMS):
    """Segments (x1, y1, x2, y2) in original pixels, found by Canny + probabilistic Hough on a small copy."""
    scale = p["work_width"] / image_bgr.shape[1]
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    edges = cv2.Canny(gray, p["canny_low"], p["canny_high"])
    diag = math.hypot(*gray.shape)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180, p["hough_threshold"],
                            minLineLength=p["min_length"] * diag, maxLineGap=p["max_gap"])
    return np.zeros((0, 4)) if lines is None else lines.reshape(-1, 4) / scale


def _inliers(segs, vps, inlier_deg):
    """(candidates, segments) mask: the segment's direction points at the candidate within inlier_deg."""
    mid = 0.5 * (segs[:, :2] + segs[:, 2:])
    d = segs[:, 2:] - segs[:, :2]
    to_vp = vps[:, None, :] - mid[None]
    cos = np.abs((d[None] * to_vp).sum(-1)) / (np.linalg.norm(d, axis=1)[None] * np.linalg.norm(to_vp, axis=-1) + 1e-9)
    return cos >= math.cos(math.radians(inlier_deg))


def vanishing_point(segs, p=PARAMS):
    """Best-supported finite vanishing point of the segments, from all pairs of the longest ones (deterministic)."""
    lengths = np.linalg.norm(segs[:, 2:] - segs[:, :2], axis=1)
    top = segs[np.argsort(-lengths, kind="stable")[:p["top_segments"]]]
    ones = np.ones((len(top), 1))
    # The homogeneous line through two points is their cross product; two lines meet at their cross product
    lines = np.cross(np.hstack([top[:, :2], ones]), np.hstack([top[:, 2:], ones]))
    i, j = np.triu_indices(len(top), 1)
    points = np.cross(lines[i], lines[j])
    points = points[np.abs(points[:, 2]) > 1e-9]
    if len(points) == 0:
        return None, 0.0, np.zeros(len(segs), bool)
    vps = points[:, :2] / points[:, 2:]
    # Support is the total length of the segments that point at the candidate
    support = _inliers(segs, vps, p["inlier_deg"]) @ lengths
    best = int(np.argmax(support))
    return vps[best], float(support[best]), _inliers(segs, vps[best:best + 1], p["inlier_deg"])[0]


def estimate_horizon(image_bgr, prior: Horizon, focal: float, p=PARAMS) -> Horizon:
    """Horizon from the strongest vanishing point and the vertical segments; the prior when evidence is weak."""
    H, W = image_bgr.shape[:2]
    segs = line_segments(image_bgr, p)
    if len(segs) < 4:
        return prior._replace(conf=0.0)
    d = segs[:, 2:] - segs[:, :2]
    angle = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180     # 0 = horizontal, 90 = vertical
    from_vertical = angle - 90
    vertical = np.abs(from_vertical) < p["vertical_deg"]
    oblique = ~vertical & (np.minimum(angle, 180 - angle) > p["flat_deg"])
    if oblique.sum() < 4:
        return prior._replace(conf=0.0)
    vp, support, inliers = vanishing_point(segs[oblique], p)
    if vp is None or inliers.sum() < 4:
        return prior._replace(conf=0.0)
    # Roll: verticals in the world tilt by the roll angle in the image (length-weighted median)
    roll = prior.roll
    if vertical.sum() >= 3:
        lengths = np.linalg.norm(d[vertical], axis=1)
        order = np.argsort(from_vertical[vertical])
        cum = np.cumsum(lengths[order])
        roll = math.radians(from_vertical[vertical][order][np.searchsorted(cum, cum[-1] / 2)])
    y = vp[1] + (W / 2 - vp[0]) * math.tan(roll)
    # Reject horizons that would need an implausible pitch
    if abs(H / 2 - y) > focal * math.tan(math.radians(p["max_pitch_deg"])):
        return prior._replace(conf=0.0)
    oblique_length = np.linalg.norm(d[oblique], axis=1).sum()
    conf = float(min(1.0, 2.0 * support / oblique_length))
    return Horizon(float(y), float(roll), conf, "vp")


def smooth_horizon(prev: Horizon, meas: Horizon, H, alpha=0.4, max_step=0.03, min_conf=0.2) -> Horizon:
    """Confidence-weighted exponential smoothing with a rate limit (max_step: fraction of H per frame).

    The rate limit bounds the effect of a single wrong vanishing point; a real change of pitch is
    followed within a few frames.
    """
    if meas.conf < min_conf:
        return prev._replace(conf=prev.conf * 0.9)
    if prev.source == "prior":
        return meas
    a = alpha * meas.conf
    step = float(np.clip(a * (meas.y - prev.y), -max_step * H, max_step * H))
    roll = prev.roll + a * (meas.roll - prev.roll)
    return Horizon(prev.y + step, roll, (1 - a) * prev.conf + a * meas.conf, meas.source)
