"""Image, bounding-box and mask validation. Operates on the parsed tables + scan results."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .imagescan import parse_hist

EPS = 1e-3            # tolerance for normalized coords produced by rounding
TINY_PX = 2.0         # box side < 2 px at native resolution is unusable
WALKSCAPES_VALID = set(range(14)) | {255}


def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two arrays of normalized (xc, yc, w, h)."""
    ax1, ay1, ax2, ay2 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx1, by1, bx2, by2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def box_flags(xc, yc, w, h, img_w, img_h) -> list[str]:
    """Return a list of issue codes for one normalized box."""
    flags = []
    if w <= 0 or h <= 0:
        return ["degenerate_box"]
    if not (-EPS <= xc <= 1 + EPS and -EPS <= yc <= 1 + EPS):
        flags.append("center_outside_image")
    if xc - w / 2 < -EPS or yc - h / 2 < -EPS or xc + w / 2 > 1 + EPS or yc + h / 2 > 1 + EPS:
        flags.append("box_exceeds_image")
    if img_w and img_h and (w * img_w < TINY_PX or h * img_h < TINY_PX):
        flags.append("tiny_box")
    if max(w * (img_w or 1), h * (img_h or 1)) / max(min(w * (img_w or 1), h * (img_h or 1)), 1e-9) > 20:
        flags.append("extreme_aspect")
    return flags


def validate_objects(objects: pd.DataFrame, samples: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Annotate objects with pixel geometry + flags, and emit per-object issues."""
    issues = []
    if objects.empty:
        return objects, issues
    dims = samples.set_index("uid")[["width", "height"]]
    o = objects.join(dims, on="uid")
    o["w_px"] = o["w"] * o["width"]
    o["h_px"] = o["h"] * o["height"]
    scale640 = 640.0 / o[["width", "height"]].max(axis=1)
    o["w_px640"] = o["w_px"] * scale640
    o["h_px640"] = o["h_px"] * scale640
    o["area_frac"] = o["w"] * o["h"]
    flags = [box_flags(r.xc, r.yc, r.w, r.h, r.width, r.height) for r in o.itertuples()]
    o["flags"] = [";".join(f) for f in flags]
    sev = {"degenerate_box": "error", "center_outside_image": "error", "box_exceeds_image": "warning",
           "tiny_box": "warning", "extreme_aspect": "info"}
    for r, fl in zip(o.itertuples(), flags):
        for f in fl:
            issues.append({"dataset": r.dataset, "uid": r.uid, "path": "", "severity": sev[f], "code": f,
                           "detail": f"obj {r.idx} cls={r.cls_name} xc={r.xc:.4f} yc={r.yc:.4f} "
                                     f"w={r.w:.4f} h={r.h:.4f}"})
    # duplicate / overlapping boxes inside each image
    for uid, g in o.groupby("uid"):
        if len(g) < 2:
            continue
        arr = g[["xc", "yc", "w", "h"]].to_numpy()
        m = iou_xywh(arr, arr)
        cls = g["cls_id"].to_numpy()
        names = g["cls_name"].to_numpy()
        ii, jj = np.where(np.triu(m, 1) > 0.9)
        for i, j in zip(ii, jj):
            same = cls[i] == cls[j]
            issues.append({"dataset": g["dataset"].iat[0], "uid": uid, "path": "",
                           "severity": "warning" if same else "info",
                           "code": "duplicate_box" if same else "cross_class_overlap",
                           "detail": f"{names[i]} vs {names[j]} IoU={m[i, j]:.2f}"})
    return o, issues


def validate_images(samples: pd.DataFrame) -> list[dict]:
    issues = []
    for r in samples.itertuples():
        if not r.readable:
            issues.append({"dataset": r.dataset, "uid": r.uid, "path": r.image_rel, "severity": "error",
                           "code": "unreadable_image", "detail": r.error})
            continue
        if r.exif_orientation not in (1, 0) and r.task in ("object_detection", "semantic_segmentation",
                                                            "image_classification+coordinate_regression"):
            issues.append({"dataset": r.dataset, "uid": r.uid, "path": r.image_rel, "severity": "warning",
                           "code": "exif_rotation",
                           "detail": f"orientation={r.exif_orientation}; raw {r.raw_w}x{r.raw_h} -> "
                                     f"oriented {r.width}x{r.height}. Annotation frame must be confirmed."})
    return issues


def validate_masks(samples: pd.DataFrame, masks: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Join mask scan to samples; check size agreement and value sets."""
    issues = []
    seg = samples[samples["task"] == "semantic_segmentation"].copy()
    if seg.empty:
        return seg, issues
    m = masks.rename(columns=lambda c: f"m_{c}")
    seg = seg.join(m, on="mask_abs")
    for r in seg.itertuples():
        if not isinstance(r.mask_abs, str) or not r.mask_abs:
            continue
        if not r.m_readable:
            issues.append(_mi(r, "error", "unreadable_mask", r.m_error))
            continue
        if isinstance(r.m_error, str) and r.m_error:
            issues.append(_mi(r, "warning", "mask_format", r.m_error))
        if (r.m_width, r.m_height) != (r.width, r.height):
            if (r.m_width, r.m_height) == (r.raw_w, r.raw_h):
                code = "mask_matches_unrotated_image"
            else:
                code = "mask_size_mismatch"
            issues.append(_mi(r, "error", code, f"mask {r.m_width}x{r.m_height} vs image "
                                                f"{r.width}x{r.height} (raw {r.raw_w}x{r.raw_h})"))
        if r.dataset == "walkscapes":
            vals = set(parse_hist(r.m_hist))
            bad = vals - WALKSCAPES_VALID
            if bad:
                issues.append(_mi(r, "error", "invalid_mask_values", f"{sorted(bad)}"))
            h = parse_hist(r.m_hist)
            void = h.get(255, 0) / max(r.m_pixels, 1)
            if void > 0.3:
                issues.append(_mi(r, "warning", "high_void_fraction", f"{void:.2f}"))
        elif r.m_kind == "index":
            vals = sorted(parse_hist(r.m_hist))
            if vals not in ([0, 255], [0], [255]):
                issues.append(_mi(r, "warning", "mask_not_binary", f"values {vals[:8]}"))
        else:
            if r.m_ambiguous_frac > 0.005:
                issues.append(_mi(r, "warning", "mask_not_binary", f"{r.m_ambiguous_frac:.4f} of pixels in 32..223"))
            if r.m_fg_frac == 0:
                issues.append(_mi(r, "info", "empty_mask", "no crosswalk pixels"))
    return seg, issues


def _mi(r, sev, code, detail):
    return {"dataset": r.dataset, "uid": r.uid, "path": r.ann_rel, "severity": sev, "code": code, "detail": detail}
