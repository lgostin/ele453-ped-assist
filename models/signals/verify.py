"""Experimental post-detection verification for Model 2 signal boxes (exp/m2-verification; not part of PR #7).

Three independent checks of a candidate ped_go / ped_stop box, applied after the frozen detector and before the
interpretation (models/signals/signal_state.py, unchanged):

  geometry  ped_go: normalized width, height, area and aspect ratio (h / w) of a plausible signal head;
            ped_stop: rejected only when larger than half the frame
  color     the lit pixels of a ped_go box must not be dominated by saturated green / cyan / blue (a US WALK
            symbol is lunar white); a ped_stop box is never rejected by colour (it only adds caution)
  context   (run level, in replay / app) WALK needs a recent, independent Model 1 crosswalk observation, and
            Model 2 evidence alone may not enter crossing mode

Thresholds are module constants with their derivation in docs/experiments/2026-12-01-m2-verification.md. Every
check returns (ok, reason, features) so a replay can log which mechanism rejected which detection.
"""
from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

SIGNAL = ("ped_go", "ped_stop")

# Geometry: normalized by the frame size (canonical 1440 x 1920 portrait frame on the phone). Training labels cannot
# bound the size (half the sources are close-up crops: UCI median box width 0.28 of the image, p95 1.0), so the bound
# is physical: a pedestrian signal head is at most about 0.45 m across; seen from 3 m (closer than a kerb-to-signal
# distance) with fx ~ 1440 px that is 1440 x 0.45 / 3 = 216 px = 0.15 of the 1440 px width. Height allows the
# taller countdown / hand housings (aspect up to ~1.5): 216 x 1.5 = 324 px = 0.17 of 1920.
GEO_MAX_W = 0.15          # box width / frame width
GEO_MAX_H = 0.17          # box height / frame height
GEO_MAX_AREA = 0.02       # (w * h) / (W * H): 0.15 x 0.17 = 0.026, rounded down
GEO_ASPECT = (0.5, 4.0)   # h / w in pixels; training ped_go / ped_stop p1 .. p99 is 0.51 .. 3.65 (4.71 one source)
# ped_stop only adds caution, so it is rejected only when it cannot be a head at all (half the frame or more); a
# close head cut off by the frame edge (night replay 120.9 s: a real hand at the top edge, w 0.16, aspect 0.54)
# must survive. The aspect test is skipped for any box touching the frame edge (its aspect is not the head's).
GEO_STOP_MAX = 0.5
EDGE_PX = 2

# Colour: lit pixels and hue classes (OpenCV HSV: H 0..179, S and V 0..255)
LIT_REL = 0.55            # lit = V >= LIT_REL x (95th percentile of V in the box) ...
LIT_ABS = 70              # ... and V >= LIT_ABS
MIN_LIT = 6               # fewer lit pixels: colour undecidable, the check abstains (keeps the box)
SAT_COLOURED = 90         # S above this: a coloured (not white) lit pixel
GREEN_BLUE_H = (35, 135)  # hue band green .. cyan .. blue (70..270 degrees)
COLOUR_REJECT = 0.60      # reject ped_go when this share of the lit pixels is saturated green/cyan/blue
# Calibration (training + val ped_go boxes): US lunar-white WALK symbols reach 0.60 in 0.4 % (UCI, n = 814) and 2 %
# (TLoNY, n = 49) of boxes; the green walking figures of the non-US sources in 44-54 % (rf_pedtl, roboflow_pedlight).


# Context: WALK needs a present Model 1 crosswalk observation at most CONTEXT_S before the time it is reported (the
# agreed crossing-mode hold). Enforced on every read of the signal state, also between Model 2 runs.
CONTEXT_S = 3.0


class CrossingContextGate:
    """Crosswalk context for WALK. Feed every completed Model 1 observation; apply gate() to the SignalObservation
    of each completed Model 2 run AND to every SignalInterpreter.state_at(t) read between runs, so a WALK whose
    crosswalk evidence expired after the run is not repeated."""

    def __init__(self, hold_s: float = CONTEXT_S):
        self.hold_s = hold_s
        self.last_crosswalk_t = -math.inf

    def add_model1(self, obs) -> None:
        if obs.present:
            self.last_crosswalk_t = max(self.last_crosswalk_t, obs.t)

    def active(self, t: float) -> bool:
        return t - self.last_crosswalk_t <= self.hold_s

    def gate(self, signal_obs, t: float):
        if signal_obs.state == "walk" and not self.active(t):
            return replace(signal_obs, state="unknown", flashing=False, reason="no recent Model 1 crosswalk")
        return signal_obs


def geometry(cls, xyxy, W, H):
    x1, y1, x2, y2 = xyxy
    w, h = max(x2 - x1, 1.0) / W, max(y2 - y1, 1.0) / H
    f = {"w": round(w, 4), "h": round(h, 4), "area": round(w * h, 6), "aspect": round((h * H) / (w * W), 3),
         "edge": bool(x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= W - EDGE_PX or y2 >= H - EDGE_PX)}
    if cls == "ped_stop":
        return (False, "geometry: too large", f) if (w > GEO_STOP_MAX or h > GEO_STOP_MAX) else (True, "", f)
    if cls != "ped_go":
        return True, "", f
    if w > GEO_MAX_W or h > GEO_MAX_H or w * h > GEO_MAX_AREA:
        return False, "geometry: too large", f
    if not f["edge"] and not GEO_ASPECT[0] <= f["aspect"] <= GEO_ASPECT[1]:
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
