"""Post-detection verification (models/signals/verify.py): geometry, colour and crossing-context checks."""
import math

import cv2
import numpy as np
import pytest

from models.context.crossing import CrossingObservation
from models.signals import verify as V
from models.signals.scenarios import H, W, det, x_for_bearing
from models.signals.signal_state import SignalInterpreter, SignalObservation
from models.signals.verify import CrossingContextGate, colour, colour_features, geometry, verify
from ped_assist.contracts.types import Detection

FW, FH = 1440, 1920


def box(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


# --------------------------------------------------------------------------- geometry
@pytest.mark.parametrize("w,h", [(40, 50), (120, 160), (0.15 * FW - 1, 0.13 * FH)])
def test_geometry_keeps_plausible_go_heads(w, h):
    assert geometry("ped_go", box(700, 600, w, h), FW, FH)[0]


@pytest.mark.parametrize("xyxy,why", [
    ((0, 0, 1436, 588), "too large"),            # night 326.7 s: dark pavement, a third of the frame
    ((300, 100, 1300, 360), "too large"),        # sky / parking garage, wide and flat
    ((600, 600, 800, 640), "aspect"),            # 200 x 40: aspect 0.2, no head is that flat
    ((700, 400, 712, 470), "aspect"),            # 12 x 70: aspect 5.8
])
def test_geometry_rejects_implausible_go_boxes(xyxy, why):
    ok, reason, _ = geometry("ped_go", xyxy, FW, FH)
    assert not ok and why in reason


def test_geometry_skips_aspect_at_the_frame_edge():
    # a head cut off by the top edge: its box aspect is not the head's
    ok, _, f = geometry("ped_go", (700, 0, 800, 30), FW, FH)
    assert ok and f["edge"]


def test_geometry_keeps_a_close_stop_cut_off_by_the_edge():
    # night 120.9 s: a real hand at the top edge, w 0.16, aspect 0.54
    assert geometry("ped_stop", (736, 0, 970, 127), FW, FH)[0]


def test_geometry_rejects_only_huge_stops():
    assert not geometry("ped_stop", (0, 0, 1440, 1024), FW, FH)[0]      # day 734.5 s: building and sky
    assert geometry("ped_stop", (600, 600, 800, 640), FW, FH)[0]        # flat, but a stop only adds caution


def test_geometry_ignores_other_classes():
    assert geometry("aps_button", (0, 0, 1440, 1920), FW, FH)[0]
    assert geometry("veh_red", (0, 0, 1440, 1920), FW, FH)[0]


# --------------------------------------------------------------------------- colour
def scene(bgr, size=60, lit_frac=0.3, background=(8, 8, 8), exposure=1.0):
    """A dark signal housing with a lit blob of the given colour; returns (image, box)."""
    img = np.full((400, 400, 3), background, np.uint8)
    x1, y1 = 170, 170
    cv2.rectangle(img, (x1, y1), (x1 + size, y1 + size), (20, 20, 20), -1)
    r = int(size * math.sqrt(lit_frac) / 2)
    colour_ = tuple(int(min(255, c * exposure)) for c in bgr)
    cv2.circle(img, (x1 + size // 2, y1 + size // 2), r, colour_, -1)
    return img, (x1, y1, x1 + size, y1 + size)


@pytest.mark.parametrize("bgr,name", [((60, 255, 60), "green"), ((230, 230, 40), "cyan"), ((255, 90, 30), "blue")])
def test_colour_rejects_green_cyan_blue_go(bgr, name):
    img, b = scene(bgr)
    ok, reason, f = colour("ped_go", img, b)
    assert not ok and "green/blue" in reason and f["green_blue"] >= 0.9, name


@pytest.mark.parametrize("bgr", [(245, 245, 245), (255, 235, 215), (200, 220, 235)])
def test_colour_keeps_white_walk_symbols(bgr):
    # lunar white, and white with a bluish or warm white balance (low saturation)
    img, b = scene(bgr)
    ok, _, f = colour("ped_go", img, b)
    assert ok and f["white"] >= 0.9


def test_colour_ignores_the_dark_housing_and_exposure():
    # a dim white symbol (V about 120) in a large dark box: only the lit pixels count
    img, b = scene((245, 245, 245), size=120, lit_frac=0.05, exposure=0.5)
    ok, _, f = colour("ped_go", img, b)
    assert ok and f["lit"] >= V.MIN_LIT and f["white"] >= 0.9


def test_colour_abstains_on_tiny_or_unlit_boxes():
    img, _ = scene((60, 255, 60))
    assert colour("ped_go", img, (5, 5, 8, 8))[0]            # 3 x 3 px of background: < MIN_LIT lit pixels
    dark = np.full((100, 100, 3), 10, np.uint8)
    assert colour("ped_go", dark, (10, 10, 60, 60))[0]       # nothing lit


def test_colour_never_rejects_stop():
    for bgr in ((40, 120, 255), (60, 255, 60), (255, 90, 30)):   # orange hand, and colours that would reject a go
        img, b = scene(bgr)
        assert colour("ped_stop", img, b)[0]


def test_colour_features_shares():
    img, b = scene((40, 120, 255))     # orange
    f = colour_features(img, b)
    assert f["orange_red"] > 0.9 and f["green_blue"] == 0.0


# --------------------------------------------------------------------------- verify(): both checks, logging
def test_verify_rejects_and_logs():
    img = np.zeros((FH, FW, 3), np.uint8)
    win, wb = scene((60, 255, 60))
    img[0:400, 0:400] = win
    dets = [Detection("ped_go", 0.7, wb, "signals"),                    # green window
            Detection("ped_go", 0.6, (0, 800, 1436, 1388), "signals"),  # huge box over dark pavement
            Detection("ped_stop", 0.8, (900, 900, 940, 950), "signals"),
            Detection("aps_button", 0.5, (100, 1500, 140, 1560), "signals")]
    kept, log = verify(dets, img, FW, FH)
    assert [d.cls for d in kept] == ["ped_stop", "aps_button"]
    assert [(v["geometry"], v["colour"], v["rejected"]) for v in log] == [
        ("ok", "colour: green/blue lit pixels", True), ("geometry: too large", "ok", True), ("ok", "ok", False)]


def test_verify_with_checks_off_keeps_everything_but_still_logs():
    img = np.zeros((FH, FW, 3), np.uint8)
    dets = [Detection("ped_go", 0.6, (0, 0, 1436, 588), "signals")]
    kept, log = verify(dets, img, FW, FH, use_geometry=False, use_colour=False)
    assert kept == dets and log[0]["geometry"] == "geometry: too large" and not log[0]["rejected"]


# --------------------------------------------------------------------------- crossing context
def crosswalk(t, present=True):
    return CrossingObservation(t, present, 0.02 if present else 0.0)


def walk_obs(t):
    return SignalObservation(t, state="walk", head_id=1)


def test_context_allows_walk_with_a_recent_crosswalk():
    g = CrossingContextGate()
    g.add_model1(crosswalk(8.0))
    assert g.gate(walk_obs(10.0), 10.0).state == "walk"
    assert g.gate(walk_obs(11.0), 11.0).state == "walk"          # exactly CONTEXT_S later


def test_context_blocks_walk_without_a_crosswalk():
    g = CrossingContextGate()
    assert g.gate(walk_obs(5.0), 5.0).state == "unknown"
    g.add_model1(crosswalk(6.0, present=False))                  # a Model 1 run that saw no crosswalk is no evidence
    out = g.gate(walk_obs(6.5), 6.5)
    assert out.state == "unknown" and out.reason == "no recent Model 1 crosswalk"


def test_context_expiry_is_enforced_between_model2_runs():
    # Model 2 decided WALK at 10.0 s with the crosswalk last seen at 8.0 s. Between runs the alert loop reads
    # state_at(): at 11.2 s the run is not stale yet (MAX_RUN_AGE_S 1.5 s), but the crosswalk evidence is 3.2 s old.
    g, si = CrossingContextGate(), SignalInterpreter()
    g.add_model1(crosswalk(8.0))
    x = x_for_bearing(0)
    for t in (9.2, 9.6, 10.0):
        obs = si.update([det("ped_go", x)], t, W, H)
    assert g.gate(obs, 10.0).state == "walk"
    between = si.state_at(11.2)
    assert between.state == "walk"                       # the interpreter alone would still repeat it
    assert g.gate(between, 11.2).state == "unknown"      # the gate does not
    g.add_model1(crosswalk(11.3))                        # a new crosswalk observation restores the context
    assert g.gate(si.state_at(11.4), 11.4).state == "walk"


def test_context_never_touches_dont_walk_or_unknown():
    g = CrossingContextGate()
    for state in ("dont_walk", "unknown", "none"):
        o = SignalObservation(5.0, state=state)
        assert g.gate(o, 5.0) is o
