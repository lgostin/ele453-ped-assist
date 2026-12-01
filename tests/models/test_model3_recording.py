"""iPhone recording use by Model 3 (Phase 6C.1): pose discontinuity rejection, the replay adapter, scene segments,
the annotation subset rule and the CVAT import. Synthetic inputs only (no recording, no weights)."""
import json
import math

import numpy as np
import pytest

from models.hazards.experiments import model3_annotation as ann
from models.hazards.experiments import model3_segments as segs
from models.hazards.experiments.model3_segments import segment_of
from models.hazards.perception import recording as rec
from models.hazards.perception.interface import SourceResult
from models.hazards.perception.pose_filter import PoseFilter


def walk(n=90, speed=1.2, jumps=()):
    """Positions of a walk along +z at 30 fps, with position steps of (dx, dz) m added from the given frames on."""
    pts, offset = [], np.zeros(2)
    for i in range(n):
        for k, d in jumps:
            if i == k:
                offset = offset + d
        pts.append((i / 30, (offset[0], speed * i / 30 + offset[1])))
    return pts


def test_pose_filter_removes_steps_and_oscillations_but_keeps_the_walk():
    pf = PoseFilter()
    out = [pf.update(t, p) for t, p in walk(jumps=[(30, (0.0, 0.4)), (31, (0.0, -0.35)), (60, (0.3, 0.0))])]
    xs, zs = np.array([q[0] for q, _ in out]), np.array([q[1] for q, _ in out])
    steps = np.hypot(np.diff(xs), np.diff(zs))
    assert [i for i, (_, j) in enumerate(out) if j] == [30, 31, 60] and pf.rejected == 3
    assert steps.max() < 0.06 and abs(zs[-1] - 1.2 * 89 / 30) < 0.05 and abs(xs[-1]) < 0.01
    assert pf.degraded(60 / 30 + 0.5) and not pf.degraded(60 / 30 + 1.5)


def test_normal_walking_is_never_rejected():
    pf = PoseFilter()
    assert not any(j for _, j in (pf.update(t, p) for t, p in walk(speed=2.5)))


def replay_frame(yaw_deg=30.0, pitch_deg=10.0):
    # R_wc for canonical camera axes (x right, y down, z forward) in ARKit's world (y up): yaw right, pitch down
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    forward = np.array([math.cos(pitch) * math.sin(yaw), -math.sin(pitch), -math.cos(pitch) * math.cos(yaw)])
    right = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    down = np.cross(forward, right)
    R_wc = np.stack([right, down, forward], axis=1)
    K = np.array([[1350.0, 0, 722], [0, 1350.0, 961], [0, 0, 1]])
    return {"frame_id": 7, "t": 12.5, "K": K, "gravity": R_wc.T @ np.array([0.0, -1.0, 0.0]), "R_wc": R_wc,
            "position": np.array([1.0, 1.4, -2.0]), "tracking": "normal", "image": None, "width": 1440, "height": 1920,
            "depth_mm": np.full((256, 192), 1500, np.uint16)}


def test_replay_frames_become_frame_inputs_in_project_conventions():
    f = replay_frame()
    fi = rec.frame_input(f, {"3a": SourceResult()})
    assert fi.pose.yaw == pytest.approx(math.radians(30)) and fi.pose.position == pytest.approx((1.0, 2.0))
    assert fi.gravity[1] == pytest.approx(math.cos(math.radians(10))) and fi.gravity[2] > 0     # looking down
    assert (fi.intrinsics.fx, fi.intrinsics.cy, fi.width, fi.height) == (1350.0, 961, 1440, 1920)
    assert fi.depth is None                                     # the RGB baseline never reads depth
    assert rec.frame_input(f, {}, use_depth=True).depth[0, 0] == pytest.approx(1.5)
    assert rec.frame_input({**f, "tracking": "limited:excessiveMotion"}, {}).pose.valid is False


def test_segments_and_the_annotation_subset_rule():
    assert segment_of(600) == "indoor" and segment_of(330) == "stairs" and segment_of(150) == "outdoor"
    rows = [{"frame_id": 1000 + i, "video_index": i, "timestamp": 100.0 + i / 30} for i in range(int(849 * 30))]
    subset = ann.select(rows)
    assert len(subset) == sum(ann.PLAN.values()) and subset == ann.select(rows)            # deterministic
    for s in subset:
        assert len(s["frames"]) == 15 and all(segment_of(f["t"]) == s["segment"] for f in s["frames"])


def test_cvat_video_export_is_imported_by_frame_id(tmp_path):
    (tmp_path / "index.csv").write_text("sequence,task_frame,frame_id,video_index,t\nseq_a,0,501,10,1.0\nseq_a,1,507,16,1.2\n")
    (tmp_path / "seq_a.xml").write_text(
        '<annotations><track id="3" label="bollard"><box frame="0" xtl="1" ytl="2" xbr="30" ybr="90" outside="0" '
        'occluded="1"><attribute name="contact">visible</attribute></box><box frame="1" xtl="1" ytl="2" xbr="30" '
        'ybr="90" outside="1" occluded="0"/></track></annotations>')
    labels = ann.import_cvat(tmp_path)
    assert list(labels) == [501] and labels[501][0]["cls"] == "bollard" and labels[501][0]["occluded"]
    assert labels[501][0]["track"] == "seq_a:3" and labels[501][0]["xyxy"] == [1.0, 2.0, 30.0, 90.0]


def test_pose_filter_is_causal():
    # Appending later frames never changes an earlier output
    pts = walk(n=120, jumps=[(40, (0.0, 0.5)), (41, (0.0, -0.4)), (80, (0.25, 0.1))])
    full = PoseFilter()
    whole = [full.update(t, p) for t, p in pts]
    for n in (10, 41, 42, 81, 120):
        part = PoseFilter()
        assert [part.update(t, p) for t, p in pts[:n]] == whole[:n]


def test_each_session_uses_its_own_segment_table(tmp_path):
    table = {"session": "20261201-000000", "method": "test", "segments": [[10, 20, "crossing", "a note"]],
             "pose_jump_windows": []}
    path = tmp_path / "segments.json"
    path.write_text(json.dumps(table))
    try:
        segs.use("some/folder/20261201-000000", path)
        assert segment_of(15) == "crossing" and segment_of(600) == "outdoor" and segs.cases("stairs_descent") == {}
        with pytest.raises(SystemExit):
            segs.use("20261201-000001")              # an unknown session without a table is an error
        with pytest.raises(AssertionError):
            segs.use("20261201-000001", path)        # a table of another session is refused
    finally:
        segs.use(segs.SESSION)
    assert segment_of(330) == "stairs" and list(segs.cases("stairs_descent")) == ["stairs_descent_01"]
