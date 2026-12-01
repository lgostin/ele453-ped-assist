"""Offline walk viewer: drawing layers, comparison layout, schedule holding and clip list (no data, GPU or video)."""
import numpy as np

from ped_assist.alerts.phrases import BANNED_WORDS
from models.hazards.spatial import geometry as geo
from models.hazards.viz import walk_draw as wd
from models.hazards.viz.walk_data import WALKS, held_detections, lidar_state, load_clips


def fake_frame():
    cfg = geo.SpatialConfig()
    track = {"id": "lidar:7", "cls": "elevation_drop", "status": "observed", "path": "in", "box": [400, 1300, 900, 1500],
             "eligible": 1, "new": 1, "conf": 0.5, "dist": 0.6, "side": "ahead", "age": 0.0, "hits": 4,
             "first_t": 9.9, "eligible_since": 10.0}
    lidar = {"status": "ok", "hazards": [{"kind": "elevation_drop", "dh": -0.15, "z_near": 1.2,
                                          "box": [420, 1310, 880, 1490]}]}
    return {"t": 10.2, "frame_id": 1, "horizon": geo.prior_horizon(1440, 1920, cfg, 20), "cfg": cfg,
            "walk": "walking", "sd": 3.0, "segment": "outdoor",
            "dets": {"3a": ([("person", 0.8, (100, 500, 200, 900))], 0), "3b": ([], 1)},
            "dets_all": {"3a": [["person", 0.8, 100, 500, 200, 900]], "3b": []},
            "lidar": {"v1": lidar, "v2": {"status": "no ground reference", "hazards": []}},
            "tracks": {"v1": [track], "v2": []}}


DATA = {"walk": "day", "options": {"schedule": "rate_15_5_lidar30"}}


def test_layers_toggle_and_size():
    image = np.full((960, 720, 3), 90, np.uint8)
    fr = fake_frame()
    full = wd.draw_frame(image, fr, DATA)
    bare = wd.draw_frame(image, fr, DATA, on=(), anonymize=False)
    assert full.shape == image.shape and (full != image).any()
    # With every layer off only the footer reminder is drawn
    assert (bare[:900] == image[:900]).all() and (bare[900:] != image[900:]).any()


def test_compare_has_two_panels():
    image = np.full((960, 720, 3), 90, np.uint8)
    out = wd.draw_compare(image, fake_frame(), DATA)
    assert out.shape == (960, 2 * 720 + 4, 3)


def test_anonymize_pixelates_head_only():
    image = np.random.default_rng(0).integers(0, 255, (960, 720, 3), dtype=np.uint8)
    out = image.copy()
    wd.blur_people(out, fake_frame(), 720 / 1440)
    head, body = (slice(250, 310), slice(50, 100)), (slice(330, 450), slice(50, 100))
    assert (out[head] != image[head]).any() and (out[body] == image[body]).all()


def test_held_detections_follow_the_schedule():
    header = {"options": {"schedule": "rate_15_5_lidar30", "sources": ["3a", "3b", "lidar"]}}
    lines = [{"t": i / 30, "frame_id": i, "3a": [["person", 0.9, 0, 0, 10, 10]], "3b": []} for i in range(12)]
    held = held_detections(header, lines, [None] * 12)
    # 3A at 15 Hz on 30 fps frames: delivered every other frame and held (age 1) in between
    assert [h["3a"][1] for h in held[:4]] == [0, 1, 0, 1]
    assert held[0]["3b"][1] == 0 and held[3]["3b"][1] == 3


def test_lidar_state():
    assert lidar_state(None)["status"] == "no depth"
    assert lidar_state({"depth": True, "ref": False})["status"] == "no ground reference"
    line = {"depth": True, "ref": True, "hazards": [{"box": None}, {"box": [0, 0, 1, 1]}]}
    assert lidar_state(line) == {"status": "ok", "hazards": [{"box": [0, 0, 1, 1]}]}


def test_clips_are_valid():
    for c in load_clips():
        assert c["walk"] in WALKS and c["start"] < c["end"]
        assert not any(b in c["caption"].lower() for b in BANNED_WORDS), c["caption"]
