"""Experimental post-detection verification for Model 2 signal boxes (exp/m2-verification; not part of PR #7).

Three independent checks of a candidate ped_go / ped_stop box, applied after the frozen detector and before the
interpretation (models/signals/signal_state.py, unchanged):

  geometry  normalized box width, height, area and aspect ratio (h / w) inside the range seen on training labels
  color     the lit pixels of a ped_go box must not be dominated by saturated green / cyan / blue (a US WALK
            symbol is lunar white); a ped_stop box is never rejected by colour (it only adds caution)
  context   (run level, in replay / app) WALK needs a recent, independent Model 1 crosswalk observation, and
            Model 2 evidence alone may not enter crossing mode

Thresholds are module constants with their derivation in docs/experiments/2026-12-01-m2-verification.md. Every
check returns (ok, reason, features) so a replay can log which mechanism rejected which detection.
"""
from __future__ import annotations

import cv2
import numpy as np

SIGNAL = ("ped_go", "ped_stop")

# Geometry: normalized by the frame size (canonical portrait frame on the phone)
GEO_MAX_W = 0.12          # box width / frame width
GEO_MAX_H = 0.12          # box height / frame height
GEO_MAX_AREA = 0.006      # (w * h) / (W * H)
GEO_ASPECT = (0.6, 3.5)   # h / w

# Colour: lit pixels and hue classes (OpenCV HSV: H 0..179, S and V 0..255)
LIT_REL = 0.55            # lit = V >= LIT_REL x (95th percentile of V in the box) ...
LIT_ABS = 70              # ... and V >= LIT_ABS
MIN_LIT = 6               # fewer lit pixels: colour undecidable, the check abstains (keeps the box)
SAT_COLOURED = 90         # S above this: a coloured (not white) lit pixel
GREEN_BLUE_H = (35, 135)  # hue band green .. cyan .. blue (70..270 degrees)
COLOUR_REJECT = 0.60      # reject ped_go when this share of the lit pixels is saturated green/cyan/blue


def geometry(cls, xyxy, W, H):
    x1, y1, x2, y2 = xyxy
    w, h = max(x2 - x1, 1.0) / W, max(y2 - y1, 1.0) / H
    f = {"w": round(w, 4), "h": round(h, 4), "area": round(w * h, 6), "aspect": round((h * H) / (w * W), 3)}
    if cls not in SIGNAL:
        return True, "", f
    if w > GEO_MAX_W or h > GEO_MAX_H or w * h > GEO_MAX_AREA:
        return False, "geometry: too large", f
    if not GEO_ASPECT[0] <= f["aspect"] <= GEO_ASPECT[1]:
        return False, "geometry: aspect", f
    return True, "", f


def colour_features(img, xyxy):
    """Share of lit pixels that are white / saturated green-cyan-blue / orange-red inside the box."""
    Hh, Ww = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, Ww), min(y2, Hh)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return {"lit": 0}
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    v = hsv[:, 2]
    lit = hsv[v >= max(LIT_ABS, LIT_REL * np.percentile(v, 95))]
    n = len(lit)
    if n == 0:
        return {"lit": 0}
    coloured = lit[:, 1] > SAT_COLOURED
    hue = lit[:, 0]
    gb = coloured & (hue >= GREEN_BLUE_H[0]) & (hue <= GREEN_BLUE_H[1])
    orange = coloured & ((hue < 25) | (hue > 165))
    return {"lit": int(n), "white": round(float(np.mean(~coloured)), 3), "green_blue": round(float(np.mean(gb)), 3),
            "orange_red": round(float(np.mean(orange)), 3), "v95": int(np.percentile(v, 95))}


def colour(cls, img, xyxy):
    f = colour_features(img, xyxy)
    if cls != "ped_go" or f["lit"] < MIN_LIT:
        return True, "", f
    if f["green_blue"] >= COLOUR_REJECT:
        return False, "colour: green/blue lit pixels", f
    return True, "", f


def verify(dets, img, W, H, use_geometry=True, use_colour=True):
    """Split detections into kept and rejected; every signal box gets the verdicts of both checks for logging."""
    kept, log = [], []
    for d in dets:
        g_ok, g_why, g_f = geometry(d.cls, d.xyxy, W, H)
        c_ok, c_why, c_f = colour(d.cls, img, d.xyxy) if d.cls in SIGNAL else (True, "", {})
        reject = (use_geometry and not g_ok) or (use_colour and not c_ok)
        if d.cls in SIGNAL:
            log.append({"cls": d.cls, "conf": round(d.conf, 3), "xyxy": [round(v) for v in d.xyxy],
                        "geometry": g_why or "ok", "colour": c_why or "ok", "rejected": reject, **g_f, **c_f})
        if not reject:
            kept.append(d)
    return kept, log
