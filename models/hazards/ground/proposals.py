"""Model 3B experiment: classical edge-based region proposals for ground hazards.

  ground region -> grayscale -> Gaussian blur -> Canny -> morphological closing
  -> connected components -> size / shape filter -> non-maximum suppression -> padded RGB crops

The output is a set of candidate regions for a later CNN crop classifier, not detections.
Canny responds to intensity discontinuities (paint, shadows, paver joints, stains), not to
changes in surface height, so most candidates are expected to be harmless texture. An image
with no candidates says nothing about whether the path is free of hazards.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_PARAMS = {
    # Ground region as fractions of image width and height (the lower part of a forward-facing frame)
    "roi_top": 0.55, "roi_bottom": 1.0, "roi_left": 0.0, "roi_right": 1.0,
    # The region is resized to this width so the pixel parameters below mean the same for any camera
    "work_width": 480,
    "blur_ksize": 5, "blur_sigma": 1.5,
    "canny_low": 60, "canny_high": 150,
    "morph_ksize": 9,
    # Candidate box area limits as fractions of the ground-region area, and max elongation
    "min_area": 0.004, "max_area": 0.5, "max_aspect": 8.0,
    "nms_iou": 0.3,
    # Crop padding on each side as a fraction of the box width / height
    "pad": 0.15,
}


def ground_region(shape, p) -> tuple[int, int, int, int]:
    """Ground region (x0, y0, x1, y1) in original image pixels."""
    h, w = shape[:2]
    return (int(round(p["roi_left"] * w)), int(round(p["roi_top"] * h)),
            int(round(p["roi_right"] * w)), int(round(p["roi_bottom"] * h)))


def edge_stages(region_bgr, p) -> dict:
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    # Gaussian smoothing suppresses fine texture (asphalt grain, sensor noise) before differentiation
    ksize = int(p["blur_ksize"]) // 2 * 2 + 1
    smooth = cv2.GaussianBlur(gray, (ksize, ksize), p["blur_sigma"])
    # Canny hysteresis: gradient magnitude above canny_high starts an edge, above canny_low extends it
    edges = cv2.Canny(smooth, p["canny_low"], p["canny_high"])
    # Closing (dilate, then erode) bridges small gaps so one object's outline becomes one component
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(p["morph_ksize"]),) * 2)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return {"gray": gray, "smooth": smooth, "edges": edges, "closed": closed}


def candidate_boxes(mask, p):
    """Filtered component boxes (x0, y0, x1, y1) in mask pixels, scored by edge density."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    mask_area = mask.shape[0] * mask.shape[1]
    boxes, scores = [], []
    for x, y, w, h, pixels in stats[1:]:  # label 0 is the background
        if not p["min_area"] <= w * h / mask_area <= p["max_area"]:
            continue
        # Very elongated components are usually paver joints, painted lines or curb edges
        if max(w, h) / max(min(w, h), 1) > p["max_aspect"]:
            continue
        boxes.append([x, y, x + w, y + h])
        scores.append(pixels / (w * h))
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(scores, dtype=float), count - 1


def suppress_overlaps(boxes, scores, iou_threshold) -> list[int]:
    """Indices kept by non-maximum suppression (OpenCV takes boxes as x, y, w, h)."""
    if len(boxes) == 0:
        return []
    xywh = [[x0, y0, x1 - x0, y1 - y0] for x0, y0, x1, y1 in boxes.tolist()]
    return sorted(np.array(cv2.dnn.NMSBoxes(xywh, scores.tolist(), 0.0, iou_threshold)).flatten().tolist())


def to_image_coords(boxes, scale_x, scale_y, x0, y0):
    # Working pixel (u, v) maps back to original pixel (x0 + u / scale_x, y0 + v / scale_y)
    out = boxes.astype(float).copy()
    out[:, [0, 2]] = x0 + out[:, [0, 2]] / scale_x
    out[:, [1, 3]] = y0 + out[:, [1, 3]] / scale_y
    return out


def pad_and_clip(boxes, pad, width, height):
    """Grow each box by pad * its size on every side, then clip it to the image (integer pixels)."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    padded = boxes + np.stack([-pad * w, -pad * h, pad * w, pad * h], axis=1)
    padded = np.round(padded).astype(int).reshape(-1, 4)
    padded[:, [0, 2]] = padded[:, [0, 2]].clip(0, width)
    padded[:, [1, 3]] = padded[:, [1, 3]].clip(0, height)
    return padded


def propose(image_bgr, params: dict | None = None) -> dict:
    """Run the full pipeline. Boxes and crop boxes are in original image pixels."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    height, width = image_bgr.shape[:2]
    x0, y0, x1, y1 = ground_region(image_bgr.shape, p)
    region = image_bgr[y0:y1, x0:x1]
    if region.size == 0:
        raise ValueError(f"empty ground region {(x0, y0, x1, y1)} for image {width}x{height}")

    work_w = int(p["work_width"])
    work_h = max(1, int(round(region.shape[0] * work_w / region.shape[1])))
    interpolation = cv2.INTER_AREA if work_w < region.shape[1] else cv2.INTER_LINEAR
    work = cv2.resize(region, (work_w, work_h), interpolation=interpolation)
    # Separate x and y scales, because rounding work_h makes them differ slightly
    scale_x, scale_y = work_w / region.shape[1], work_h / region.shape[0]

    stages = edge_stages(work, p)
    boxes, scores, n_components = candidate_boxes(stages["closed"], p)
    keep = suppress_overlaps(boxes, scores, p["nms_iou"])
    boxes_image = to_image_coords(boxes[keep], scale_x, scale_y, x0, y0)
    crop_boxes = pad_and_clip(boxes_image, p["pad"], width, height)
    crops = [image_bgr[b[1]:b[3], b[0]:b[2]] for b in crop_boxes]
    return {"roi": (x0, y0, x1, y1), "work": work, **stages, "n_components": n_components,
            "n_filtered": len(boxes), "boxes": boxes_image, "scores": scores[keep],
            "crop_boxes": crop_boxes, "crops": crops}
