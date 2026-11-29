"""Model 3 spatial pipeline (phase 2): class geometry, uncertainty, persistence, scheduling, association.

Synthetic inputs with exact truth only (no data root, model or GPU needed).
"""
import math
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import yaml

from models.hazards.spatial import classes
from models.hazards.spatial import geometry as geo
from models.hazards.spatial import synthetic as sy
from models.hazards.spatial import tracking as trk
from models.hazards.spatial.frame import merge_duplicates, new_state, step
from models.hazards.spatial.observation import observe
from models.hazards.spatial.temporal import predicted_distance
from ped_assist.contracts.types import Detection
from ped_assist.tracking.iou_tracker import iou

CFG = geo.SpatialConfig()
BLANK = np.zeros((sy.H, sy.W, 3), np.uint8)
ONTOLOGY = Path(__file__).resolve().parents[2] / "configs" / "datasets" / "ontology.yaml"


def scene(objects=(), pose=(15.0, 0.0, 0.0), speed=0.0):
    return sy.Scene("test", list(objects), speed, lambda t: pose)


def det_of(obj, sc, t=0.0, conf=0.8):
    return Detection(obj.cls, conf, sy.truth_box(obj, sc, t), "test")


def run(frames, horizon, **kw):
    """Step through [(t, detections)] with a fixed horizon; returns the last result."""
    state = new_state(sy.W, sy.H, CFG, "external", motion_comp=False, ground=False, **kw)
    state["horizon"] = horizon
    for t, dets in frames:
        result, _ = step(state, BLANK, dets, t)
    return result


def test_every_ontology_class_has_a_geometric_profile():
    onto = yaml.safe_load(ONTOLOGY.read_text())
    names = [*onto["hazards_3a"]["classes"].values(), *onto["hazards_3b"]["classes"].values()]
    assert tuple(names) == classes.UNIFIED_CLASSES
    assert all(classes.profile(n).known for n in names)
    assert classes.profile("surface_damage").kind == "flat" and classes.profile("person").mobile
    assert classes.profile("lamp post") == classes.Profile(known=False)


@pytest.mark.parametrize("pose", [(15, 0, 0), (15, 3, 0), (25, -4, 0), (15, 0, 8), (15, 2, -15), (-5, 0, 10)])
def test_ground_geometry_is_exact_for_pitch_roll_and_known_yaw(pose):
    sc = scene(pose=pose)
    hz = sy.truth_horizon(sc, 0)
    pts = np.array([(x, 0, z) for x in (-1.5, 0, 0.8) for z in (3, 6, 12)])
    xy, _ = sy.project(pts, *sy.camera(sc, 0))
    X, Z = geo.ground_position(xy[:, 0], xy[:, 1], hz, sy.W, sy.H, CFG)
    assert np.allclose(X, pts[:, 0] / sc.h_c, atol=1e-6) and np.allclose(Z, pts[:, 2] / sc.h_c, rtol=1e-6)
    bx, by = geo.ground_to_image(pts[:, 0] / sc.h_c, pts[:, 2] / sc.h_c, hz, sy.W, sy.H, CFG)
    assert np.allclose(bx, xy[:, 0], atol=1e-6) and np.allclose(by, xy[:, 1], atol=1e-6)


def test_flat_damage_has_a_depth_extent_and_cannot_reach_above_the_horizon():
    sc = scene()
    hz = sy.truth_horizon(sc, 0)
    patch = sy.Obj("surface_damage", 0.0, 6.0, 0.8, 1.0, 0.0)
    flat = observe(det_of(patch, sc), hz, sy.W, sy.H, CFG)
    assert flat.kind == "flat" and flat.contact == "visible"
    assert flat.far == pytest.approx(6.5 / 1.4, rel=1e-3) and flat.distance == pytest.approx(5.5 / 1.4, rel=1e-3)
    upright = observe(Detection("pole", 0.8, det_of(patch, sc).xyxy), hz, sy.W, sy.H, CFG)
    assert upright.kind == "upright" and math.isnan(upright.far)
    tall = Detection("surface_damage", 0.8, (300, hz.y - 20, 340, 300))
    assert observe(tall, hz, sy.W, sy.H, CFG).contact == "off_ground"


def test_uncertainty_ranges_contain_the_estimate_and_widen_with_distance():
    sc = scene()
    hz = sy.truth_horizon(sc, 0)._replace(source="imu")
    near, far = (observe(det_of(sy.Obj("pole", 0, z, 0.2, 0.2, 1.5), sc), hz, sy.W, sy.H, CFG) for z in (3, 12))
    for o in (near, far):
        assert o.distance_range[0] < o.distance < o.distance_range[1]
        assert o.relevance_range[0] <= o.relevance <= o.relevance_range[1]
    width = [(o.distance_range[1] - o.distance_range[0]) / o.distance for o in (near, far)]
    assert width[1] > 2 * width[0]          # delta d / d ~ sigma_y / v: far objects are less certain
    exact = observe(det_of(sy.Obj("pole", 0, 3, 0.2, 0.2, 1.5), sc), hz._replace(source="truth"), sy.W, sy.H, CFG)
    assert exact.distance_range == (exact.distance, exact.distance)


def test_missed_object_stays_reported_as_stale_then_expires():
    sc = scene([sy.Obj("bollard", 0.2, 6, 0.2, 0.2, 0.9)])
    hz, d = sy.truth_horizon(sc, 0), det_of(sc.objects[0], sc)
    seen = [(i / 30, [d]) for i in range(10)]
    stale = run(seen + [(10 / 30 + i / 30, []) for i in range(10)], hz)["hazards"]
    assert len(stale) == 1 and stale[0]["status"] == "persisted" and stale[0]["age_s"] == pytest.approx(10 / 30)
    gone = run(seen + [(10 / 30 + i / 30, []) for i in range(40)], hz)["hazards"]
    assert gone == []                        # expired after max_age_s: too old, not evidence of a free path
    v0 = run(seen + [(10 / 30, [])], hz, persistence=False, prediction=False, merge=False)["hazards"]
    assert v0 == []


def test_a_model_that_did_not_run_does_not_count_as_a_miss():
    sc = scene([sy.Obj("pole", 0.0, 6, 0.2, 0.2, 2.0), sy.Obj("surface_damage", 0.3, 5, 0.6, 0.4, 0.0)])
    hz = sy.truth_horizon(sc, 0)
    pole, damage = (det_of(o, sc) for o in sc.objects)
    # 3B runs on frames 0, 3, 6, 9; the last frame is 10
    frames = [(i / 30, {"3a": [pole], "3b": [damage] if i % 3 == 0 else None}) for i in range(11)]
    by_source = {it["source"]: it for it in run(frames, hz)["hazards"]}
    assert by_source["3b"]["status"] == "observed" and by_source["3b"]["track"].misses == 0
    assert by_source["3b"]["age_s"] == pytest.approx(1 / 30)
    assert by_source["3a"]["age_s"] == 0


def test_late_detections_are_moved_by_the_camera_motion_since_their_frame():
    log = deque()
    for i, dx in enumerate([0, 5, 5, 5]):
        trk.log_motion(log, i / 30, dx, -1.0)
    late = trk.align([Detection("pole", 0.9, (100, 100, 120, 200))], 1 / 30, log)
    assert late[0].xyxy == pytest.approx((110, 98, 130, 198))
    assert trk.align(late, 3 / 30, log) == late


def test_relink_continues_a_missed_track_when_iou_fails():
    tracker = trk.new_tracker()
    box = (300, 100, 310, 200)                      # a pole 10 px wide
    for i in range(4):
        tracker.update([Detection("pole", 0.8, box)], i / 30)
    tracker.update([], 4 / 30)
    shifted = Detection("pole", 0.8, (306, 102, 316, 202))   # IoU with the old box < 0.3
    tracker.update([shifted], 5 / 30)
    trk.relink(tracker, 5 / 30)
    assert list(tracker.tracks) == [1] and tracker.tracks[1].misses == 0 and tracker.tracks[1].det is shifted


def test_overlapping_same_class_boxes_are_merged_into_the_older_track():
    sc = scene([sy.Obj("vehicle", 0.5, 8, 1.8, 4.5, 1.5)])
    hz, car = sy.truth_horizon(sc, 0), det_of(sc.objects[0], sc)
    x1, y1, x2, y2 = car.xyxy
    inner = Detection("vehicle", 0.6, (x1 + 4, y1 + 4, x2 - 6, y2 - 2))
    person = Detection("person", 0.6, inner.xyxy)
    frames = [(i / 30, [car] + ([inner, person] if i >= 2 else [])) for i in range(8)]
    result = run(frames, hz)
    assert sorted(it["obs"].cls for it in result["hazards"]) == ["person", "vehicle"]
    assert len(result["duplicates"]) == 1 and result["duplicates"][0]["duplicate_of"] == ("env", 1)
    assert merge_duplicates(result["hazards"])[1] == []      # the kept hazards hold no further duplicates


def test_mobile_objects_are_predicted_through_missed_frames():
    sc = scene([sy.Obj("person", -2.0, 7, 0.5, 0.3, 1.7, vx=1.5)])
    hz, obj = sy.truth_horizon(sc, 0), sc.objects[0]
    frames = [(i / 30, [det_of(obj, sc, i / 30)]) for i in range(15)] + [(i / 30, []) for i in range(15, 25)]
    truth = sy.truth_box(obj, sc, 24 / 30)
    predicted = run(frames, hz)["hazards"][0]
    frozen = run(frames, hz, prediction=False)["hazards"][0]
    assert predicted["status"] == "predicted" and frozen["status"] == "persisted" and iou(predicted["box"], truth) > 0.5 > iou(frozen["box"], truth)


def test_distance_is_predicted_at_constant_speed():
    # Walking at 1.4 m/s towards a pole 7 m ahead: d(t) = (7 - 1.4 t) / 1.4 camera heights
    hist = deque((t, 1.4 / (7 - 1.4 * t)) for t in np.arange(0, 1.0, 1 / 30))
    assert predicted_distance(hist, 1.5) == pytest.approx((7 - 1.4 * 1.5) / 1.4, rel=0.02)


def test_unified_and_separate_models_give_the_same_hazards():
    sc = scene([sy.Obj("pole", 0.0, 6, 0.2, 0.2, 2.0), sy.Obj("surface_damage", 0.3, 5, 0.6, 0.4, 0.0),
                sy.Obj("person", -1.5, 9, 0.5, 0.3, 1.7)])
    hz = sy.truth_horizon(sc, 0)
    dets = [det_of(o, sc) for o in sc.objects]
    unified = run([(i / 30, {"env": dets}) for i in range(6)], hz)["hazards"]
    separate = run([(i / 30, {"3a": dets[::2], "3b": dets[1:2]}) for i in range(6)], hz)["hazards"]
    key = lambda items: sorted((it["obs"].cls, round(it["obs"].distance, 6), it["obs"].relevance) for it in items)
    assert key(unified) == key(separate) and len(unified) == 3
    again = run([(i / 30, {"env": dets}) for i in range(6)], hz)["hazards"]
    assert [(it["obs"].cls, it["score"]) for it in again] == [(it["obs"].cls, it["score"]) for it in unified]


def test_a_late_result_keeps_its_capture_time():
    # Walking at 1.4 m/s towards a pole; every result arrives 0.1 s after its frame was captured
    sc = scene([sy.Obj("pole", 0.0, 8, 0.2, 0.2, 2.0)], speed=1.4)
    hz, pole = sy.truth_horizon(sc, 0), sc.objects[0]
    frames = [(i / 30, {"env": ([det_of(pole, sc, i / 30 - 0.1)], i / 30 - 0.1)}) for i in range(3, 40)]
    result = run(frames, hz)
    it, tracker = result["hazards"][0], result["tracks"][0]
    assert it["status"] == "observed" and it["age_s"] == pytest.approx(0.1)
    assert tracker.first_t == pytest.approx(0.0) and tracker.last_t == pytest.approx(39 / 30 - 0.1)
    # The evidence ages from its capture time: it expires 1 s after capture, not after arrival
    late = run(frames + [(39 / 30 - 0.1 + 1.05, {"env": []})], hz)["hazards"]    # 0.95 s after arrival
    assert late == []
