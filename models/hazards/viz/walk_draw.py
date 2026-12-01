"""Drawing of one annotated frame: every layer can be switched off, and two LiDAR versions can be shown side by side.

The visual conventions follow the Mac renderer (deployment/ios/render_overlay.py on feat/ios-deployment): 3A orange,
3B magenta, LiDAR cyan and dashed, text on dark label boxes, LiDAR labels with the signed height change (negative =
down) and the distance to the near edge. The corridor and horizon use the same geometry as the spatial overlay
(models/hazards/spatial/overlay.py). This is a diagnostic view: nothing drawn here is spoken, and no detection does
not mean no hazard.
"""
from __future__ import annotations

import cv2
import numpy as np

from models.hazards.spatial import geometry as geo

LAYERS = ("corridor", "horizon", "3a", "3b", "lidar", "tracks", "eligibility", "hud", "legend")
DEFAULT_OFF = ("3a", "3b")      # raw detections; the tracks already carry the matched detection boxes
SOURCE = {"3a": (0, 165, 255), "3b": (255, 0, 255), "lidar": (255, 255, 0)}          # BGR
PATH = {"in": (40, 40, 230), "uncertain": (0, 200, 255), "out": (170, 170, 170)}
ELIGIBLE, WHITE, CORRIDOR, HORIZON = (0, 0, 255), (255, 255, 255), (255, 200, 0), (255, 120, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX
HUD_H = 62                      # height of the top status band at a 720 px wide panel
LIDAR_NAME = {"v1": "LiDAR v1 (frozen)", "v2": "LiDAR v2 (experimental, not deployed)",
              "v3": "LiDAR v3 (experimental, not deployed)", "v4": "LiDAR v4 (final candidate, not deployed)"}
SCHEDULE_NAME = {"all_frames": "3A, 3B every frame", "rate_15_5_lidar30": "3A 15 Hz, 3B 5 Hz, LiDAR 30 Hz",
                 "rate_15_5_lidar15": "3A 15 Hz, 3B 5 Hz, LiDAR 15 Hz", "rate_15_5": "3A 15 Hz, 3B 5 Hz"}
CLASS_NAME = {"elevation_drop": "level drop", "elevation_rise": "level rise"}


def label(img, text, x, y, colour, s, bg=(0, 0, 0), min_y=0):
    """Text on a filled box whose bottom-left corner is (x, y), kept inside the image and below min_y."""
    (tw, th), base = cv2.getTextSize(text, FONT, 0.5 * s, max(1, round(s)))
    x = int(min(max(x, 0), img.shape[1] - tw - 6 * s))
    y = int(max(y, min_y + th + 6 * s))
    cv2.rectangle(img, (x, int(y - th - 6 * s)), (int(x + tw + 6 * s), int(y + base)), bg, -1)
    cv2.putText(img, text, (int(x + 3 * s), int(y - 3 * s)), FONT, 0.5 * s, colour, max(1, round(s)), cv2.LINE_AA)
    return int(y - th - 6 * s)


def dashed_rect(img, p, q, colour, thickness, dash=12):
    (x1, y1), (x2, y2) = p, q
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / dash))
        for i in range(0, n, 2):
            s, e = i / n, (i + 1) / n
            cv2.line(img, (int(a[0] + (b[0] - a[0]) * s), int(a[1] + (b[1] - a[1]) * s)),
                     (int(a[0] + (b[0] - a[0]) * e), int(a[1] + (b[1] - a[1]) * e)), colour, thickness, cv2.LINE_AA)


def box_px(box, k):
    return (int(box[0] * k), int(box[1] * k)), (int(box[2] * k), int(box[3] * k))


def draw_geometry(out, fr, k, s, on):
    """Walking corridor (filled), its relevance margin (outline), distance rows, and the horizon from gravity."""
    hz, cfg, W, H = fr["horizon"], fr["cfg"], 1440, 1920
    if "corridor" in on:
        poly = geo.corridor_polygon(hz, W, H, cfg)
        if len(poly) >= 3:
            layer = out.copy()
            cv2.fillPoly(layer, [np.round(poly * k).astype(np.int32)], CORRIDOR)
            out[:] = cv2.addWeighted(layer, 0.22, out, 0.78, 0)
        margin = geo.corridor_polygon(hz, W, H, cfg, cfg.corridor_half_width + cfg.path_margin)
        if len(margin) >= 3:
            cv2.polylines(out, [np.round(margin * k).astype(np.int32)], True, CORRIDOR, max(1, round(s)), cv2.LINE_AA)
        for d in (cfg.near, cfg.mid):
            xs, ys = geo.ground_to_image([-cfg.corridor_half_width - cfg.path_margin,
                                          cfg.corridor_half_width + cfg.path_margin], [d, d], hz, W, H, cfg)
            if np.all(np.isfinite(ys)) and 0 < ys.mean() < H:
                p, q = (int(xs[0] * k), int(ys[0] * k)), (int(xs[1] * k), int(ys[1] * k))
                cv2.line(out, p, q, WHITE, 1, cv2.LINE_AA)
                label(out, f"{d:g} camera heights", q[0] + 4 * s, q[1] + 6 * s, WHITE, 0.8 * s)
    if "horizon" in on:
        xs, ys = geo.horizon_to_image([-2 * W, 2 * W], [0, 0], hz, W, H)
        cv2.line(out, (int(xs[0] * k), int(ys[0] * k)), (int(xs[1] * k), int(ys[1] * k)), HORIZON,
                 max(1, round(2 * s)), cv2.LINE_AA)
        label(out, "horizon (gravity)", 8 * s, ys.mean() * k - 4 * s, HORIZON, 0.8 * s)


def draw_raw(out, fr, version, k, s, on):
    """Raw detections as delivered by the schedule (thin), and the LiDAR level changes of one version (dashed)."""
    for src in ("3a", "3b"):
        if src in on:
            dets, _ = fr["dets"][src]
            for cls, conf, box in dets:
                p, q = box_px(box, k)
                cv2.rectangle(out, p, q, SOURCE[src], max(1, round(s)), cv2.LINE_AA)
                label(out, f"{src.upper()} {cls} {conf:.2f}", p[0], p[1] - 2, SOURCE[src], 0.8 * s)
    if "lidar" in on:
        for h in fr["lidar"][version]["hazards"]:
            p, q = box_px(h["box"], k)
            dashed_rect(out, p, q, SOURCE["lidar"], max(2, round(2 * s)))
            kind = "drop" if h["kind"] == "elevation_drop" else "rise"
            label(out, f"LiDAR {kind} {h['dh']:+.2f} m @ {h['z_near']:.1f} m", p[0], q[1] + 22 * s,
                  SOURCE["lidar"], 0.9 * s)


def track_text(h):
    src, tid = h["id"].split(":")
    name = {"3a": "3A", "3b": "3B", "lidar": "LiDAR"}.get(src, src)
    text = f"{name} #{tid} {CLASS_NAME.get(h['cls'], h['cls'].replace('_', ' '))} {h['conf']:.2f} | path: {h['path']}"
    return text if h["status"] == "observed" else f"{text} ({h['status']})"


def draw_tracks(out, fr, version, k, s, on):
    """Tracks with id, class, confidence and path relevance; eligibility for an announcement as a red badge.
    Out-of-path tracks get a thin box only, so the view stays readable in busy scenes."""
    for h in sorted(fr["tracks"][version], key=lambda h: (h["eligible"], h["path"] == "in")):
        p, q = box_px(h["box"], k)
        if q[0] <= 0 or p[0] >= out.shape[1] or q[1] <= 0 or p[1] >= out.shape[0]:
            continue                   # predicted beyond the image edge
        if "tracks" not in on and not (h["eligible"] and "eligibility" in on):
            continue
        colour = PATH.get(h["path"], PATH["out"])
        thick = max(1, round({"in": 3, "uncertain": 2}.get(h["path"], 1) * s))
        if h["status"] == "observed":
            cv2.rectangle(out, p, q, colour, thick, cv2.LINE_AA)
        else:
            dashed_rect(out, p, q, colour, thick)
        eligible = h["eligible"] and "eligibility" in on
        since = fr["t"] - (h["eligible_since"] if h["eligible_since"] is not None else fr["t"])
        if eligible and since < 1.0:   # the first second after becoming eligible: a fading ring that draws the eye
            cv2.rectangle(out, (p[0] - int(6 * s), p[1] - int(6 * s)), (q[0] + int(6 * s), q[1] + int(6 * s)),
                          ELIGIBLE, max(2, round(4 * s * (1 - since))), cv2.LINE_AA)
        top = p[1] - int(8 * s)
        if "tracks" in on and (h["path"] in ("in", "uncertain") or h["eligible"]):
            ink = WHITE if h["path"] == "in" else (0, 0, 0)
            top = label(out, track_text(h), p[0], top, ink, 0.85 * s, bg=colour, min_y=HUD_H * s)
        if eligible:
            # Above the track label, or below it when the box reaches the top band
            (_, th), base = cv2.getTextSize("E", FONT, 0.425 * s, max(1, round(0.85 * s)))
            chip = th + base + 6 * 0.85 * s
            y = top - 2 if top - 2 - chip >= HUD_H * s else top + 2 * chip + 2
            label(out, "ELIGIBLE FOR ANNOUNCEMENT", p[0], y, WHITE, 0.85 * s, bg=(0, 0, 150), min_y=HUD_H * s)


def draw_hud(out, fr, data, version, s, caption, on):
    W = out.shape[1]
    if "hud" in on:
        band = out[:int(HUD_H * s)]
        band[:] = (0.3 * band).astype(np.uint8)
        lid = fr["lidar"][version]
        n = len(lid["hazards"])
        lidar_text = lid["status"] if lid["status"] != "ok" else f"{n} level change{'s' * (n != 1)}"
        line1 = f"{data['walk']} walk  {fr['t']:7.2f} s  frame {fr['frame_id']}  scene: {fr['segment']}"
        line2 = (f"walking direction: {fr['walk']} (sd {fr['sd']:.0f} deg)   "
                 f"{SCHEDULE_NAME.get(data['options']['schedule'], data['options']['schedule'])}  "
                 f"LiDAR {version}: {lidar_text}")
        cv2.putText(out, line1, (int(8 * s), int(24 * s)), FONT, 0.6 * s, WHITE, max(1, round(s)), cv2.LINE_AA)
        cv2.putText(out, line2, (int(8 * s), int(50 * s)), FONT, 0.45 * s, WHITE, max(1, round(s)), cv2.LINE_AA)
    if caption:
        label(out, caption, 8 * s, out.shape[0] - 34 * s, WHITE, 1.1 * s, bg=(60, 40, 0))
    if "legend" in on:
        items = [("3A", SOURCE["3a"]), ("3B", SOURCE["3b"]), ("LiDAR", SOURCE["lidar"]), ("in path", PATH["in"]),
                 ("uncertain", PATH["uncertain"]), ("out", PATH["out"]), ("eligible", ELIGIBLE)]
        x = W - 8 * s
        for text, colour in reversed(items):
            (tw, _), _ = cv2.getTextSize(text, FONT, 0.4 * s, 1)
            x -= tw + 12 * s
            label(out, text, x, out.shape[0] - 10 * s, colour, 0.8 * s)
    label(out, "diagnostic view: no detection does not mean no hazard", 8 * s, out.shape[0] - 6 * s, WHITE, 0.7 * s)


def draw_frame(image, fr, data, version="v1", on=None, caption="", anonymize=True):
    """image: the canonical frame already resized to the output scale. Returns a new annotated image."""
    on = set(LAYERS) - set(DEFAULT_OFF) if on is None else set(on)
    out = image.copy()
    k = out.shape[1] / 1440
    s = out.shape[1] / 720
    if anonymize:
        blur_people(out, fr, k)
    draw_geometry(out, fr, k, s, on)
    draw_raw(out, fr, version, k, s, on)
    draw_tracks(out, fr, version, k, s, on)
    draw_hud(out, fr, data, version, s, caption, on)
    return out


def draw_compare(image, fr, data, on=None, caption="", anonymize=True, versions=("v1", "v2")):
    """Two LiDAR versions (left, right) on the same frame, each with its own LiDAR boxes, tracks and eligibility."""
    panels = [draw_frame(image, fr, data, v, on, caption if v == versions[0] else "", anonymize) for v in versions]
    for panel, v in zip(panels, versions):
        s = panel.shape[1] / 720
        label(panel, LIDAR_NAME[v], 8 * s, 92 * s, SOURCE["lidar"], 1.1 * s)
    return np.hstack([panels[0], np.full((image.shape[0], 4, 3), 255, np.uint8), panels[1]])


def blur_people(out, fr, k):
    """Best-effort anonymisation from every frame's 3A boxes: pixelate the head of each person and the lower part of
    each vehicle (number plates). Missed detections stay visible, so exported clips still need a review by eye."""
    for cls, _, *box in fr["dets_all"]["3a"]:
        x1, y1, x2, y2 = (int(v * k) for v in box)
        if cls == "person":
            y2 = y1 + max(4, int(0.3 * (y2 - y1)))
        elif cls == "vehicle":
            y1 = y1 + int(0.45 * (y2 - y1))
        else:
            continue
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, out.shape[1]), min(y2, out.shape[0])
        if x2 - x1 > 2 and y2 - y1 > 2:
            roi = out[y1:y2, x1:x2]
            small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)), interpolation=cv2.INTER_AREA)
            roi[:] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
