"""Model 3 spatial perception on synthetic scenes with exact ground truth (no data root, model or GPU needed)."""
import math
from collections import deque

import cv2
import numpy as np
import pytest

from models.hazards.spatial import geometry as geo
from models.hazards.spatial import observation as obsv
from models.hazards.spatial.depth_plane import ground_from_depth
from models.hazards.spatial.ground_region import corridor_blobs, ground_mask
from models.hazards.spatial.horizon import estimate_horizon, smooth_horizon
from models.hazards.spatial.temporal import hazard_score, rank, time_to_contact, update_track
from models.hazards.spatial.tracking import global_shift
from ped_assist.contracts.types import Detection, Track

W, H = 640, 480
CFG = geo.SpatialConfig()
F = geo.focal_px(W, H, CFG)
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def rotation(pitch_deg, roll_deg):
    """Camera-from-world rotation: pitched down, then rolled (world: x right, y down, z forward)."""
    t, r = math.radians(pitch_deg), math.radians(roll_deg)
    pitch = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    roll = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return roll @ pitch


def project(R, X, Z, height=1.0, Y=None):
    """Pixel of the world point (X, Y, Z); Y defaults to the ground, `height` below the camera."""
    p = K @ R @ np.array([X, height if Y is None else Y, Z])
    return p[0] / p[2], p[1] / p[2]


def true_horizon(R):
    # The horizon passes through the forward vanishing point K R (0, 0, 1) along the image of R (1, 0, 0)
    x, y = project(R, 0, 1e9, Y=0)
    d = R @ np.array([1.0, 0, 0])
    roll = math.atan2(d[1], d[0])
    return geo.Horizon(y + (W / 2 - x) * math.tan(roll), roll, 1.0, "truth")


def box_on_ground(R, X, Z, width=0.4, tall=1.5):
    """Detection box of an upright object standing at (X, Z), all in camera heights."""
    xs, ys = zip(*[project(R, X + dx, Z, Y=1.0 - dy) for dx in (-width / 2, width / 2) for dy in (0, tall)])
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.parametrize("pitch_deg, roll_deg", [(0, 0), (12, 0), (15, 6), (-5, -4)])
def test_ground_position_inverts_the_pinhole_projection(pitch_deg, roll_deg):
    R = rotation(pitch_deg, roll_deg)
    hz = true_horizon(R)
    for X, Z in [(-1.0, 2.0), (0.0, 5.0), (0.5, 9.0), (2.0, 3.0)]:
        x, y = project(R, X, Z)
        lateral, distance = geo.ground_position(x, y, hz, W, H, CFG)
        assert lateral == pytest.approx(X, abs=1e-6) and distance == pytest.approx(Z, rel=1e-6)


def test_points_above_the_horizon_have_no_ground_position():
    lateral, distance = geo.ground_position(W / 2, H / 2 - 10, geo.prior_horizon(W, H, CFG), W, H, CFG)
    assert math.isnan(lateral) and math.isnan(distance)


def test_corridor_is_symmetric_triangle_ending_at_the_lookahead():
    hz = geo.prior_horizon(W, H, CFG, pitch_deg=10)
    poly = geo.corridor_polygon(hz, W, H, CFG)
    assert len(poly) >= 3
    assert poly[:, 0].min() + poly[:, 0].max() == pytest.approx(W, abs=1)      # symmetric about the centre
    top = poly[:, 1].min()
    _, distance = geo.ground_position(W / 2, top, hz, W, H, CFG)
    assert distance == pytest.approx(CFG.lookahead, rel=1e-3)
    # Bottom-centre (just in front of the feet) is inside; a pixel far to the side is not
    assert cv2.pointPolygonTest(poly, (W / 2, H - 2), False) > 0
    assert cv2.pointPolygonTest(poly, (5, H - 2), False) < 0


def test_corridor_is_empty_when_the_camera_looks_up_at_the_sky():
    assert len(geo.corridor_polygon(geo.Horizon(H + 50), W, H, CFG)) == 0


def test_observe_inside_outside_and_margin():
    R = rotation(10, 0)
    hz = true_horizon(R)
    k = CFG.corridor_half_width
    inside = obsv.observe(Detection("pole", 0.9, box_on_ground(R, 0.1, 4)), hz, W, H, CFG)
    outside = obsv.observe(Detection("pole", 0.9, box_on_ground(R, 2.0, 4)), hz, W, H, CFG)
    # Edge of the footprint a quarter of the margin beyond the corridor
    gap = CFG.path_margin / 4
    margin = obsv.observe(Detection("pole", 0.9, box_on_ground(R, k + gap + 0.2, 4)), hz, W, H, CFG)
    assert (inside.side, inside.relevance, inside.contact) == ("ahead", 1.0, "visible")
    assert (outside.side, outside.relevance) == ("right", 0.0)
    assert margin.side == "right" and margin.relevance == pytest.approx(0.75, abs=1e-3)
    assert inside.distance == pytest.approx(4.0, rel=1e-3)


def test_heading_offset_moves_the_corridor_to_the_walking_direction():
    # The camera is turned 15 degrees right of the walking direction; an object 5 camera heights ahead in the
    # walking direction is in the path, although it is far right of the camera's own corridor
    psi = math.radians(15)
    R = rotation(0, 0)
    box = box_on_ground(R, 5 * math.sin(psi), 5 * math.cos(psi))
    camera = obsv.observe(Detection("pole", 0.9, box), true_horizon(R), W, H, CFG)
    walking = obsv.observe(Detection("pole", 0.9, box), true_horizon(R)._replace(heading=F * math.tan(psi)), W, H, CFG)
    assert (camera.side, camera.relevance) == ("right", 0.0)
    assert (walking.side, walking.relevance) == ("ahead", 1.0)


def test_near_and_far_objects_get_ordered_distances_and_bands():
    R = rotation(8, 0)
    hz = true_horizon(R)
    near = obsv.observe(Detection("person", 0.9, box_on_ground(R, 0, 2.0)), hz, W, H, CFG)
    far = obsv.observe(Detection("person", 0.9, box_on_ground(R, 0, 8.0)), hz, W, H, CFG)
    assert near.distance < far.distance and (near.band, far.band) == ("near", "far")


def test_contact_states():
    hz = geo.prior_horizon(W, H, CFG, pitch_deg=10)
    truncated = Detection("person", 0.9, (300, 200, 360, H))
    back = Detection("person", 0.9, (300, 220, 350, 330))
    front = Detection("person", 0.9, (290, 300, 370, 420))
    sign = Detection("stop sign", 0.9, (300, 260, 330, 290))
    assert obsv.observe(truncated, hz, W, H, CFG).contact == "truncated"
    assert obsv.observe(back, hz, W, H, CFG, others=[back, front]).contact == "occluded"
    assert obsv.observe(front, hz, W, H, CFG, others=[back, front]).contact == "visible"
    assert obsv.observe(sign, hz, W, H, CFG).contact == "elevated"
    high = obsv.observe(Detection("pole", 0.9, (100, 20, 120, 60)), hz, W, H, CFG)
    assert high.contact == "above_horizon" and high.band == "unknown" and high.relevance == 0.5


def test_vanishing_point_horizon_on_a_synthetic_street():
    img = np.full((H, W, 3), 90, np.uint8)
    vp = (300, 180)
    for x_bottom in (-400, -150, 60, 520, 780, 1050):       # curbs and paver joints converging on vp
        cv2.line(img, vp, (x_bottom, H), (230, 230, 230), 3)
    for x in (40, 110, 560, 610):                            # verticals: poles, building edges
        cv2.line(img, (x, 20), (x, 170), (20, 20, 20), 3)
    hz = estimate_horizon(img, geo.prior_horizon(W, H, CFG), F)
    assert hz.source == "vp" and hz.y == pytest.approx(180, abs=3) and abs(hz.roll) < math.radians(1)
    rot = cv2.warpAffine(img, cv2.getRotationMatrix2D((W / 2, H / 2), -6, 1.0), (W, H), borderValue=(90, 90, 90))
    assert math.degrees(estimate_horizon(rot, geo.prior_horizon(W, H, CFG), F).roll) == pytest.approx(6, abs=1.5)


def test_vanishing_point_falls_back_to_the_prior_without_lines():
    prior = geo.prior_horizon(W, H, CFG)
    hz = estimate_horizon(np.full((H, W, 3), 128, np.uint8), prior, F)
    assert (hz.y, hz.source, hz.conf) == (prior.y, "prior", 0.0)


def test_smoothing_rate_limits_outliers_and_ignores_weak_measurements():
    prev = geo.Horizon(200, 0, 0.8, "vp")
    jump = smooth_horizon(prev, geo.Horizon(400, 0, 1.0, "vp"), H)
    assert jump.y - prev.y == pytest.approx(0.03 * H)
    assert smooth_horizon(prev, geo.Horizon(400, 0, 0.1, "vp"), H).y == 200


@pytest.mark.parametrize("pitch_deg, roll_deg, height", [(10, 0, 1.3), (18, 5, 1.1)])
def test_depth_plane_recovers_camera_height_and_horizon(pitch_deg, roll_deg, height):
    R = rotation(pitch_deg, roll_deg)
    n = R @ np.array([0, 1.0, 0])                     # ground normal in the camera frame
    ys, xs = np.mgrid[0:H, 0:W]
    rays = np.linalg.inv(K) @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    t = height / (n @ rays)
    depth = np.where(t > 0, t, 0).reshape(H, W)       # sky has no depth
    hz, h_c, inliers = ground_from_depth(depth, K)
    truth = true_horizon(R)
    assert h_c == pytest.approx(height, rel=1e-3) and inliers > 0.95
    assert hz.y == pytest.approx(truth.y, abs=0.5) and hz.roll == pytest.approx(truth.roll, abs=1e-3)


def test_ground_region_finds_a_non_ground_blob_in_the_corridor():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(120, 6, (H, W, 3)), 0, 255).astype(np.uint8)   # textured grey pavement
    img[: H // 2] = (200, 170, 120)                                          # sky / facades above the horizon
    img[300:380, 280:360] = (40, 40, 200)                                    # red obstacle in the corridor
    hz = geo.prior_horizon(W, H, CFG, pitch_deg=8)
    mask, scale, _ = ground_mask(img, hz)
    blobs = corridor_blobs(mask, scale, geo.corridor_polygon(hz, W, H, CFG))
    assert len(blobs) == 1
    x1, y1, x2, y2, _ = blobs[0]
    assert x1 < 300 and x2 > 340 and y1 < 320 and y2 > 360
    plain = np.clip(rng.normal(120, 6, (H, W, 3)), 0, 255).astype(np.uint8)
    mask, scale, _ = ground_mask(plain, hz)
    assert corridor_blobs(mask, scale, geo.corridor_polygon(hz, W, H, CFG)) == []


def test_time_to_contact_is_scale_free():
    # Approach at 1.2 camera heights per second from 6 camera heights, 10 frames per second
    for scale in (1.0, 2.5):                            # an unknown camera height scales q but not tau
        hist = deque([(t, scale / (6.0 - 1.2 * t)) for t in np.arange(0, 1.0, 0.1)])
        assert time_to_contact(hist) == pytest.approx((6.0 - 1.2 * 0.9) / 1.2, rel=0.08)
    assert time_to_contact(deque([(t, 0.2) for t in np.arange(0, 1.0, 0.1)])) == math.inf


def test_hysteresis_keeps_the_path_state_stable():
    track = Track(1, "pole", Detection("pole", 0.9, (0, 0, 1, 1)))
    states = []
    for rel in [1.0, 1.0, 0.4, 0.5, 0.4, 0.5, 0.0, 0.0, 0.0]:
        obs = obsv.SpatialObservation("pole", "visible", 4.0, (0, 0), rel, "ahead", "mid", 0.9)
        states.append(update_track(track, obs, 0.0)["in_path"])
    assert states == [True, True, True, True, True, True, False, False, False]


def test_ranking_prefers_near_relevant_hazards_and_keeps_uncertain_ones():
    def item(tid, distance, rel, cert):
        obs = obsv.SpatialObservation("pole", "visible", distance, (0, 0), rel, "ahead", "", 0.9, tid)
        return {"obs": obs, "score": hazard_score(obs, {"rel": rel, "ttc": math.inf}, cert, CFG)}
    near_in, far_in, near_out, uncertain = item(1, 2, 1, 1), item(2, 9, 1, 1), item(3, 2, 0, 1), item(4, 2, 1, 0)
    order = [it["obs"].track_id for it in rank([near_out, far_in, uncertain, near_in])]
    assert order == [1, 4, 2, 3]
    assert uncertain["score"] == pytest.approx(0.5 * near_in["score"])


def test_phase_correlation_recovers_camera_translation():
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.uniform(0, 255, (240, 320)).astype(np.float32), (7, 7), 2)
    shifted = np.roll(base, (-4, 7), axis=(0, 1))
    dx, dy, response = global_shift(base, shifted)
    assert (dx, dy) == pytest.approx((7, -4), abs=0.3) and response > 0.3
