"""Diagnostic overlay: horizon, corridor and margin, distance rows, ground region, blobs, and observations."""
from __future__ import annotations

import math

import cv2
import numpy as np

from models.hazards.spatial import geometry as geo

RELEVANCE_COLOURS = {"in": (0, 0, 255), "near": (0, 165, 255), "out": (170, 170, 170)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(img, text, org, colour, scale):
    x, y = int(org[0]), int(max(org[1], 12 * scale + 4))
    cv2.putText(img, text, (x, y), FONT, 0.5 * scale, (0, 0, 0), max(1, int(3 * scale)), cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, 0.5 * scale, colour, max(1, int(scale)), cv2.LINE_AA)


def distance_row(hz, W, H, cfg, distance):
    """Image row (at the apex column) of the ground at the given distance in camera heights."""
    theta, f = geo.pitch(hz, W, H, cfg), geo.focal_px(W, H, cfg)
    v = f / (distance * math.cos(theta) ** 2 + math.sin(theta) * math.cos(theta))
    return geo.horizon_to_image([-W, W], [v, v], hz, W, H)


def draw(image, hz, cfg, observations=(), ground=None, blobs=(), title=""):
    """observations: dicts with "obs" (SpatialObservation), "box" (x1, y1, x2, y2), optional "rank" and "certainty"."""
    H, W = image.shape[:2]
    out = image.copy()
    scale = max(W, H) / 960
    if ground is not None:
        tint = cv2.resize(ground, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        out[tint] = (0.75 * out[tint] + 0.25 * np.array([0, 200, 0])).astype(np.uint8)
    # Corridor (filled) and the margin over which relevance falls to zero (outline)
    layer = out.copy()
    corridor = geo.corridor_polygon(hz, W, H, cfg)
    if len(corridor) >= 3:
        cv2.fillPoly(layer, [np.round(corridor).astype(np.int32)], (255, 200, 0))
    out = cv2.addWeighted(layer, 0.25, out, 0.75, 0)
    margin = geo.corridor_polygon(hz, W, H, cfg, cfg.corridor_half_width + cfg.path_margin)
    if len(margin) >= 3:
        cv2.polylines(out, [np.round(margin).astype(np.int32)], True, (255, 200, 0), max(1, int(scale)))
    # Horizon and distance rows
    xs, ys = geo.horizon_to_image([-2 * W, 2 * W], [0, 0], hz, W, H)
    cv2.line(out, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), (255, 0, 255), max(1, int(2 * scale)))
    _label(out, f"horizon ({hz.source}, conf {hz.conf:.2f})", (8, ys.mean() - 6), (255, 0, 255), scale)
    for d in (cfg.near, cfg.mid):
        xs, ys = distance_row(hz, W, H, cfg, d)
        if 0 < ys.mean() < H:
            cv2.line(out, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), (255, 255, 255), 1, cv2.LINE_AA)
            _label(out, f"{d:g} camera heights", (W - 190 * scale, ys.mean() - 4), (255, 255, 255), scale)
    for x1, y1, x2, y2, _ in blobs:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 160), max(1, int(scale)))
        _label(out, "non-ground (uncertain)", (x1, y1 - 4), (255, 0, 160), scale)
    for item in observations:
        obs = item["obs"]
        x1, y1, x2, y2 = (int(v) for v in item["box"])
        key = "in" if obs.side == "ahead" else ("near" if obs.relevance > 0 else "out")
        colour = RELEVANCE_COLOURS[key]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, max(2, int(2 * scale)))
        # Contact point: filled when visible, hollow when it is only a bound or a guess
        centre = (int((x1 + x2) / 2), y2)
        cv2.circle(out, centre, int(6 * scale), colour, -1 if obs.contact == "visible" else max(1, int(2 * scale)))
        dist = "?" if not math.isfinite(obs.distance) else (f"{obs.distance:.1f}h" if obs.distance < 30 else ">30h")
        text = f"{item.get('rank', '')} {obs.cls} d={dist} r={obs.relevance:.1f}"
        if obs.contact != "visible":
            text += f" {obs.contact}"
        if "certainty" in item:
            text += f" c={item['certainty']:.2f}"
        _label(out, text.strip(), (x1, y1 - 6), colour, scale)
    _label(out, title, (8, H - 30 * scale), (255, 255, 255), scale)
    _label(out, "no detection here does not mean no hazard", (8, H - 10 * scale), (255, 255, 255), scale)
    return out
