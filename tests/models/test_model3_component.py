"""Model 3 component semantics: detector run states, freshness, eligibility, scale, motion data, ARKit conversion and
the frozen configuration. Synthetic inputs only (no weights, data root or GPU needed)."""
import math

import numpy as np
import pytest

from models.hazards.perception import detectors, recording
from models.hazards.perception.model3 import Model3Perception
from models.hazards.perception.interface import FAILED, SKIPPED, FrameInput, Pose, SourceResult, detection
from models.hazards.spatial import geometry as geo
from models.hazards.spatial import walking as wk

W, H = 640, 360
CFG = geo.SpatialConfig()
HZ = geo.Horizon(H / 2 - 60, 0.0, 1.0, "imu")
POLE = detection("pole", 0.9, (310, 150, 330, 300))            # ahead, bottom 120 px below the horizon


def frame(i, results, **kw):
    kw.setdefault("horizon", HZ)
    kw.setdefault("walking", (0.0, 0.0))
    return FrameInput(i, i / 30, results, width=W, height=H, image_shift=(0.0, 0.0), **kw)


def run(results_per_frame, comp=None, **kw):
    comp = comp or Model3Perception(W, H, ground=False, footprint="box")
    return comp, [comp.process(frame(i, r, **kw)) for i, r in enumerate(results_per_frame)]


def ran(*dets, **kw):
    return SourceResult(detections=list(dets), **kw)


def test_skipped_and_failed_runs_are_not_misses_but_an_empty_result_is():
    _, outs = run([{"3a": ran(POLE)}] * 3 + [{"3a": SourceResult(SKIPPED)}, {"3a": SourceResult(FAILED)}] * 10)
    assert outs[-1].hazards[0].status == "observed" and outs[-1].hazards[0].age_s == pytest.approx(20 / 30)
    assert outs[-1].sources["3a"]["status"] == FAILED
    _, outs = run([{"3a": ran(POLE)}] * 3 + [{"3a": ran()}])
    assert outs[-1].hazards[0].status == "persisted" and not outs[-1].hazards[0].eligible


def test_a_missing_source_is_the_same_as_skipped():
    _, a = run([{"3a": ran(POLE)}] * 3 + [{}] * 5)
    _, b = run([{"3a": ran(POLE)}] * 3 + [{"3a": SourceResult(SKIPPED)}] * 5)
    assert [(h.track_id, h.status) for h in a[-1].hazards] == [(h.track_id, h.status) for h in b[-1].hazards]


def test_late_results_carry_their_capture_time():
    _, outs = run([{"3a": ran(POLE, t_capture=max(i / 30 - 0.1, 0.0))} for i in range(6)])
    assert outs[-1].hazards[0].age_s == pytest.approx(0.1) and outs[-1].sources["3a"]["delay_s"] == pytest.approx(0.1)


def test_eligibility_once_per_track_and_never_from_stale_or_expired():
    comp, outs = run([{"3a": ran(POLE)}] * 6 + [{"3a": ran()}] * 40)
    events = [h.newly_eligible for o in outs for h in o.hazards]
    assert sum(events) == 1 and outs[2].hazards[0].newly_eligible and outs[3].hazards[0].eligible
    stale = [h for o in outs for h in o.hazards if h.status != "observed"]
    assert stale and not any(h.eligible for h in stale) and all("status" in h.not_eligible for h in stale)
    assert [e["track_id"] for o in outs for e in o.expired] == ["3a:1"] and outs[-1].hazards == []


def test_weak_detections_maintain_tracks_but_do_not_make_them_eligible():
    weak = detection("pole", 0.3, POLE.xyxy)
    _, outs = run([{"3a": ran(weak)}] * 5)
    h = outs[-1].hazards[0]
    assert h.status == "observed" and h.path == "in" and not h.eligible and h.not_eligible == ("confidence",)
    _, outs = run([{"3a": ran(weak)}] * 5, Model3Perception(W, H, params={"track_conf": 0.35}, ground=False))
    assert outs[-1].hazards == []


def test_overlapping_boxes_make_one_track():
    twin = detection("cone_barrel", 0.7, (311, 152, 331, 300))
    comp, outs = run([{"3a": ran(POLE, detection("bollard", 0.8, (100, 200, 120, 260)), twin)}] * 5)
    assert len(comp.state["trackers"]["3a"].tracks) == 3      # pole and cone are different groups: both kept
    comp, outs = run([{"3a": ran(detection("bollard", 0.8, POLE.xyxy), twin)}] * 5)
    assert len(comp.state["trackers"]["3a"].tracks) == 1 and outs[-1].hazards[0].cls == "bollard"


def test_metres_only_with_a_known_camera_height():
    _, outs = run([{"3a": ran(POLE)}] * 3)
    assert outs[-1].hazards[0].distance_m is None and outs[-1].hazards[0].scale_source is None
    comp = Model3Perception(W, H, params={"camera_height_m": 1.4}, ground=False)
    _, outs = run([{"3a": ran(POLE)}] * 3, comp)
    h = outs[-1].hazards[0]
    assert h.distance_m == pytest.approx(1.4 * h.distance) and h.scale_source == "configured"


def motion_run(pose):
    comp = Model3Perception(W, H, ground=False)
    return [comp.process(FrameInput(i, i / 30, {"3a": ran(detection("pole", 0.9, (420, 150, 440, 300)))}, width=W,
                                    height=H, image_shift=(0.0, 0.0), gravity=(0.0, math.cos(0.2), math.sin(0.2)),
                                    pose=pose)) for i in range(5)][-1]


def test_without_motion_tracking_the_walking_direction_is_not_taken_as_known():
    # VIO lost: the camera yaw alone ("assumed", phase 3 gyroscope rule), never "walking"
    out = motion_run(Pose(0.0, (0.0, 0.0), valid=False))
    assert out.walking["state"] == "assumed" and out.horizon["source"] == "imu"
    # No pose at all: unknown, +-25 deg, so an object 12 deg off the camera axis is only possibly in the path
    out = motion_run(None)
    assert out.walking["state"] == "unknown" and out.walking["sd_deg"] == pytest.approx(25)
    assert out.hazards[0].path == "uncertain"


def test_arkit_pose_gives_gravity_yaw_and_position_in_project_conventions():
    pitch, yaw = math.radians(15), math.radians(30)
    Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = lambda a: np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    T = np.eye(4)
    T[:3, :3] = Ry(-yaw) @ Rx(-pitch)                         # turned right, looking down (ARKit: y up, -z forward)
    T[:3, 3] = (0.5, 1.4, -2.0)
    g, y, pos = recording.camera_state(T)
    assert g == pytest.approx([0.0, math.cos(pitch), math.sin(pitch)]) and y == pytest.approx(yaw)
    assert pos == pytest.approx((0.5, 2.0))
    hz = wk.horizon_from_gravity(g, W, H, CFG)
    assert hz.y < H / 2                                       # looking down: the horizon is above the centre
    assert recording.rotate_camera(g, 1) == pytest.approx([-g[1], g[0], g[2]])
    assert recording.rotate_intrinsics(1500, 1490, 960, 700, 1920, 1440, 1) == (1490, 1500, 740, 960)


def test_frozen_configuration_comes_from_the_manifest(tmp_path):
    a, b = detectors.frozen_config("3a"), detectors.frozen_config("3b")
    assert (a["id"], a["imgsz"], a["conf"], a["iou"]) == ("model3a_e7_960", 960, 0.25, 0.7)
    assert (b["id"], b["imgsz"], b["conf"], b["iou"]) == ("model3b_e3_epoch70", 640, 0.25, 0.5)
    assert detectors.frozen_config("3a", alternative=True)["id"] == "model3a_e1_640"
    (tmp_path / a["file"]).write_bytes(b"not the weights")
    with pytest.raises(ValueError):
        detectors.verify(tmp_path, [a])


def test_depth_gives_the_camera_height_and_metres():
    # A level camera 1.4 m above flat ground: ground depth Z = h f / (y - c_y) in a 128 x 72 depth map
    f = geo.focal_px(W, H, CFG) * 128 / W
    ys = np.arange(72, dtype=float)[:, None] + np.zeros((1, 128))
    depth = np.where(ys > 36.5, 1.4 * f / np.maximum(ys - 36, 1e-6), 0.0)
    comp = Model3Perception(W, H, ground=False)
    for i in range(3):
        out = comp.process(frame(i, {"3a": ran(POLE)}, depth=depth))
    h = out.hazards[0]
    assert out.camera_height_m == pytest.approx(1.4, rel=0.02) and h.scale_source == "depth"
    assert h.distance_m == pytest.approx(h.distance * out.camera_height_m)
