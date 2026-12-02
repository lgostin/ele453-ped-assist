"""F2 experiment tooling: held-out refusal, YOLO conversion, interval scoring, unlabelled-object audit."""
import json
from pathlib import Path

import numpy as np
import pytest

from models.signals.audit_training_frames import read_labels, unlabelled
from models.signals.make_positives import HeldOutError, label_for, plan, yolo_line
from models.signals.propose_signal_boxes import lit_state
from models.signals.score_intervals import score_interval, score_session

PART = {"dec2_split": {"held_out_walks": {"walk4": "S4", "walk6": "S6", "walk16": "S16"}}}
REC = {"session": "S2", "width": 1440, "height": 1920, "frames": [
    {"file": "a.jpg", "rel": 248.0, "box": [659, 516, 690, 577]},
    {"file": "b.jpg", "rel": 250.0, "box": [660, 515, 691, 576]},
    {"file": "c.jpg", "rel": 257.0, "box": [661, 515, 692, 576]},
    {"file": "d.jpg", "rel": 251.0, "box": None}]}


def test_plan_labels_only_accepted_ranges():
    rows = plan({"walk2_04m10": {"stop": [[248.0, 249.7]], "go": [[250.0, 256.7]]}}, {"walk2_04m10": REC}, PART)
    assert [(f, line.split()[0]) for _, f, line in rows] == [("a.jpg", "1"), ("b.jpg", "0")]


@pytest.mark.parametrize("key,session", [("walk4_02m10", "S2"), ("walk2_04m10", "S16")])
def test_plan_refuses_held_out_walk_or_session(key, session):
    with pytest.raises(HeldOutError):
        plan({key: {"go": [[0, 999]]}}, {key: {**REC, "session": session}}, PART)


def test_plan_skips_skipped_intervals():
    assert plan({"walk17_03m40": {"skip": "tracker lost"}}, {}, PART) == []


def test_label_for_tolerance_and_yolo_line():
    assert label_for(250.005, {"go": [[250.01, 251]]}) == 0
    assert label_for(249.0, {"go": [[250, 251]]}) is None
    c, cx, cy, w, h = yolo_line(0, [0, 0, 144, 192], 1440, 1920).split()
    assert (c, float(cx), float(cy), float(w), float(h)) == ("0", 0.05, 0.05, 0.1, 0.1)


def r2(rel, state, go=None, rejected=False, reason=None):
    v = [{"cls": "ped_go", "conf": go, "rejected": rejected}] if go is not None else []
    return {"model": 2, "rel": rel, "state": state, "verify": v, "reason": reason}


def test_detection_and_interpretation_are_separate():
    rows = [r2(128, "unknown", 0.8, reason="competing heads disagree"), r2(129, "unknown", 0.9)]
    s = score_interval(rows, 130)
    assert s["detected"] and not s["interpreted"]
    assert s["unknown_reasons"] == {"competing heads disagree": 1, "-": 1}


def test_rejected_or_weak_boxes_do_not_count_as_detected():
    s = score_interval([r2(130, "none", 0.9, rejected=True), r2(131, "none", 0.39)], 130)
    assert not s["detected"]


def test_false_walk_counted_only_outside_intervals():
    rows = [r2(130, "walk", 0.8), r2(300, "walk", 0.8), r2(301, "dont_walk")]
    s = score_session(rows, [130])
    assert (s["false_walk_updates"], s["dont_walk_updates"], s["intervals"][0]["interpreted"]) == (1, 1, True)


def test_lit_state_colours():
    img = np.zeros((40, 40, 3), np.uint8)
    img[10:30, 10:30] = (40, 60, 255)          # BGR orange-red hand
    assert lit_state(img, [0, 0, 40, 40])[0] == "ped_stop"
    img[10:30, 10:30] = (245, 240, 235)        # white figure
    assert lit_state(img, [0, 0, 40, 40])[0] == "ped_go"
    assert lit_state(np.zeros((40, 40, 3), np.uint8), [0, 0, 40, 40])[0] == "unlit"


def test_audit_lists_only_unlabelled_non_vehicle_objects(tmp_path: Path):
    lab = tmp_path / "x.txt"
    lab.write_text("0 0.5 0.5 0.1 0.1\n")
    labels = read_labels(lab, 100, 100)
    dets = [("ped_go", 0.9, [45, 45, 55, 55], 640), ("aps_button", 0.6, [10, 10, 15, 15], 640),
            ("aps_button", 0.5, [10, 10, 15, 15], 1280), ("veh_red", 0.9, [70, 70, 80, 80], 640)]
    assert [d[0] for d in unlabelled(dets, labels)] == ["aps_button"]
