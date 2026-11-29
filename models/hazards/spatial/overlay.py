"""Diagnostic overlay (developers only, not the user interface): horizon, corridor and margin, distance rows,
ground region, blobs, observations with track ids, contact points, relevance, stale state, priorities, latency."""
from __future__ import annotations

import math

import cv2
import numpy as np

from models.hazards.spatial import geometry as geo

COLOURS = {"in": (0, 0, 255), "near": (0, 165, 255), "out": (170, 170, 170)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(img, text, org, colour, scale):
    x, y = int(org[0]), int(max(org[1], 12 * scale + 4))
    # A shadow offset by one pixel: in OpenCV 5 a thicker outline also widens the glyph spacing
    thickness = max(1, int(scale))
    cv2.putText(img, text, (x + 1, y + 1), FONT, 0.5 * scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, 0.5 * scale, colour, thickness, cv2.LINE_AA)


def _dashed_box(img, box, colour, thickness, dash=8):
    x1, y1, x2, y2 = (int(v) for v in box)
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / dash))
        for i in range(0, n, 2):
            p = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
            q = (int(a[0] + (b[0] - a[0]) * (i + 1) / n), int(a[1] + (b[1] - a[1]) * (i + 1) / n))
            cv2.line(img, p, q, colour, thickness)


SHORT = {"visible": "", "truncated": "trunc", "occluded": "occl", "elevated": "elev", "above_horizon": "above",
         "off_ground": "off-ground"}


def _describe(item, full=True):
    """Label of one observation: rank, source:id, class, distance and flags (stale, contact, uncertain relevance)."""
    obs = item["obs"]
    dist = item.get("state", {}).get("dist", obs.distance)
    d = "?" if not math.isfinite(dist) else (f"{dist:.1f}h" if dist < 30 else ">30h")
    ident = f"{item['source']}:{obs.track_id}" if "source" in item else ""
    if not full:
        return ident or obs.cls
    flags = [SHORT[obs.contact]]
    lo, hi = obs.relevance_range
    if lo < 0.3 <= 0.6 <= hi:
        flags.append("r?")             # horizon or walking-direction uncertainty could move it in or out of the path
    if item.get("status", "observed") != "observed":
        flags.append(f"{item['status']} {item['age_s']:.2f}s")
    return " ".join(x for x in (item.get("rank", ""), ident, obs.cls, d, *flags) if x)


def _colour(item):
    obs = item["obs"]
    in_path = item["state"]["in_path"] if "state" in item else obs.side == "ahead"
    return COLOURS["in" if in_path else ("near" if obs.relevance > 0 else "out")]


def _corridor(out, hz, cfg, scale):
    H, W = out.shape[:2]
    layer = out.copy()
    corridor = geo.corridor_polygon(hz, W, H, cfg)
    if len(corridor) >= 3:
        cv2.fillPoly(layer, [np.round(corridor).astype(np.int32)], (255, 200, 0))
    out[:] = cv2.addWeighted(layer, 0.25, out, 0.75, 0)
    margin = geo.corridor_polygon(hz, W, H, cfg, cfg.corridor_half_width + cfg.path_margin)
    if len(margin) >= 3:
        cv2.polylines(out, [np.round(margin).astype(np.int32)], True, (255, 200, 0), max(1, int(scale)))
    xs, ys = geo.horizon_to_image([-2 * W, 2 * W], [0, 0], hz, W, H)
    cv2.line(out, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), (255, 0, 255), max(1, int(2 * scale)))
    _label(out, f"horizon ({hz.source}, conf {hz.conf:.2f})", (W - 200 * scale, ys.mean() + 14 * scale),
           (255, 0, 255), scale)
    for d in (cfg.near, cfg.mid):
        xs, ys = geo.ground_to_image([-4, 4], [d, d], hz, W, H, cfg)
        if np.all(np.isfinite(ys)) and 0 < ys.mean() < H:
            cv2.line(out, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), (255, 255, 255), 1, cv2.LINE_AA)
            _label(out, f"{d:g} camera heights", (W - 190 * scale, ys.mean() - 4), (255, 255, 255), scale)


def draw(image, hz, cfg, observations=(), ground=None, blobs=(), title="", latency_ms=None, panel=False):
    """observations: dicts with "obs" and "box", optional "rank", "certainty", "state", "source", "status", "age_s"."""
    H, W = image.shape[:2]
    out = image.copy()
    scale = max(W, H) / 960
    if ground is not None:
        tint = cv2.resize(ground, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        out[tint] = (0.85 * out[tint] + 0.15 * np.array([0, 200, 0])).astype(np.uint8)
    _corridor(out, hz, cfg, scale)
    for x1, y1, x2, y2, _ in blobs:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 160), max(1, int(scale)))
        _label(out, "non-ground (uncertain)", (x1, y1 - 4), (255, 0, 160), scale)
    for item in observations:
        x1, y1, x2, y2 = (int(v) for v in item["box"])
        colour = _colour(item)
        if item.get("status", "observed") != "observed":
            _dashed_box(out, item["box"], colour, max(1, int(scale)))
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, max(2, int(2 * scale)))
        # Contact point: filled when visible, hollow when it is only a bound or a guess
        visible = item["obs"].contact == "visible" and item.get("status", "observed") == "observed"
        cv2.circle(out, ((x1 + x2) // 2, y2), int(6 * scale), colour, -1 if visible else max(1, int(2 * scale)))
        # Full labels for ranked or in-path items; the rest only get their id, to keep the view readable
        full = bool(item.get("rank")) or colour == COLOURS["in"] or "source" not in item
        text = _describe(item, full)
        if full and "certainty" in item and "source" not in item:
            text += f" c={item['certainty']:.2f}"
        _label(out, text, (x1, y1 - 6), colour, scale)
    lines = []
    if panel:
        top = [it for it in observations if it.get("score", 0) > 0][:3]
        lines += [f"{_describe(it)}  r={it['state']['rel']:.2f} c={it['certainty']:.2f} score={it['score']:.2f}"
                  for it in top] or ["no prioritized observation"]
    if latency_ms:
        parts = ", ".join(f"{k} {v:.1f}" for k, v in latency_ms.items() if k != "total")
        lines.append(f"spatial {latency_ms.get('total', 0):.1f} ms ({parts})")
    if lines:
        # Dark band behind the panel so it stays readable over the scene
        band = out[:int((10 + 18 * len(lines)) * scale) + 4]
        band[:] = (0.35 * band).astype(np.uint8)
    for i, line in enumerate(lines):
        _label(out, line, (8, (18 + 18 * i) * scale), (255, 255, 255), scale)
    _label(out, title, (8, H - 30 * scale), (255, 255, 255), scale)
    _label(out, "diagnostic view; no detection here does not mean no hazard", (8, H - 10 * scale),
           (255, 255, 255), scale)
    return out


def draw_result(image, result, cfg, title="", latency_ms=None):
    """Overlay of one frame result from frame.step, with ranks, the priority panel and latency."""
    items = [dict(it, rank=f"#{i + 1}" if it["score"] > 0 and i < 5 else "") for i, it in enumerate(result["hazards"])]
    return draw(image, result["horizon"], cfg, items, result.get("ground"), result.get("blobs", ()), title,
                latency_ms, panel=True)
