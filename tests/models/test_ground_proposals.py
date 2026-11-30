"""Model 3B ground proposals on synthetic images (no data, model or GPU needed)."""
import numpy as np

from models.hazards.ground.proposals import pad_and_clip, propose

WIDTH, HEIGHT = 1280, 960  # wider than work_width, so the region is rescaled (scale 0.375)


def gray_image():
    return np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)


def test_uniform_image_gives_no_candidates():
    out = propose(gray_image())
    assert out["boxes"].shape == (0, 4) and out["crop_boxes"].shape == (0, 4)
    assert out["crops"] == []


def test_box_maps_back_to_original_coordinates():
    # Dark patch in the ground region; the region also has a left offset (roi_left = 0.25)
    image = gray_image()
    image[700:820, 600:760] = 40
    out = propose(image, {"roi_left": 0.25})
    assert out["roi"] == (320, 528, 1280, 960)
    assert len(out["boxes"]) == 1
    # One working pixel is 1 / scale = 2 original pixels here, and Canny adds about one pixel
    np.testing.assert_allclose(out["boxes"][0], [600, 700, 760, 820], atol=6)


def test_patch_above_ground_region_is_ignored():
    image = gray_image()
    image[100:220, 600:760] = 40
    assert len(propose(image)["boxes"]) == 0


def test_crops_near_image_corner_are_clipped():
    image = gray_image()
    image[880:, 1180:] = 40  # patch touching the bottom-right corner
    out = propose(image)
    assert len(out["crop_boxes"]) == 1
    x0, y0, x1, y1 = out["crop_boxes"][0]
    assert 0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT
    assert out["crops"][0].shape == (y1 - y0, x1 - x0, 3)


def test_pad_and_clip():
    boxes = np.array([[10.0, 10.0, 110.0, 60.0], [-5.0, 90.0, 40.0, 100.0]])
    padded = pad_and_clip(boxes, 0.1, width=100, height=100)
    # First box grows by 10 px in x and 5 px in y, then is clipped at x = 100
    assert padded[0].tolist() == [0, 5, 100, 65]
    assert padded[1].tolist() == [0, 89, 44, 100]
