"""Letterbox geometry and detection-set comparison for verify_coreml.py (same rules as the app's Letterbox.swift).

Comparing two detectors A and B on one image. Each is run twice: at the operating confidence (the boxes it would
report) and at 0.001 (its weak boxes, to find what happened to a box the other one reported):
  - class agreement and count difference: the operating sets matched to each other (greedy IoU >= 0.5, any class);
  - every reported box of A is looked up among B's 0.001 boxes (same class, best IoU >= 0.5) and vice versa. Its
    counterpart gives the IoU and the confidence difference; a counterpart below the operating threshold is a
    *threshold crossing* (reported by one, not the other); no counterpart at all is a real disagreement.
"""
from __future__ import annotations

import cv2
import numpy as np


def letterbox(img, in_w, in_h, pad_value, interp):
    """Image in an in_w x in_h input: gain min(in_w / W, in_h / H), sides rounded, centred (smaller half of an odd
    padding left / top). Returns the input image, the per-axis gains and the left / top padding."""
    h, w = img.shape[:2]
    g = min(in_w / w, in_h / h)
    nw, nh = round(w * g), round(h * g)
    left, top = (in_w - nw) // 2, (in_h - nh) // 2
    out = np.full((in_h, in_w, 3), pad_value, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    return out, (nw / w, nh / h), (left, top)


def unletterbox(xyxy, gain, pad, w, h):
    """Model-input box -> original frame: x = (x' - p_x) / g_x, y = (y' - p_y) / g_y, clipped to the frame."""
    b = (np.asarray(xyxy, float).reshape(-1, 4) - [pad[0], pad[1], pad[0], pad[1]]) / [gain[0], gain[1], gain[0], gain[1]]
    return np.clip(b, 0, [w, h, w, h])


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _counterparts(boxes, other_low, thr):
    """For each reported box, its same-class counterpart among the other detector's weak boxes."""
    m = iou_matrix(boxes["xyxy"], other_low["xyxy"])
    out = {"ious": [], "dconf": [], "crossings": [], "no_counterpart": 0}
    for i in range(len(boxes["cls"])):
        same = np.where(other_low["cls"] == boxes["cls"][i], m[i] if m.size else 0, -1)
        j = int(np.argmax(same)) if len(same) else -1
        if j < 0 or same[j] < 0.5:
            out["no_counterpart"] += 1
            continue
        out["ious"].append(float(same[j]))
        out["dconf"].append(float(abs(boxes["conf"][i] - other_low["conf"][j])))
        if other_low["conf"][j] < thr:
            out["crossings"].append([float(boxes["conf"][i]), float(other_low["conf"][j])])
    return out


def compare(a, b, a_low, b_low, thr):
    """A vs B on one image; *_low are the same detectors at confidence 0.001."""
    m = iou_matrix(a["xyxy"], b["xyxy"])
    pairs = []
    while m.size and m.max() >= 0.5:
        i, j = np.unravel_index(m.argmax(), m.shape)
        pairs.append((i, j))
        m[i, :], m[:, j] = -1, -1
    ab, ba = _counterparts(a, b_low, thr), _counterparts(b, a_low, thr)
    return {"n_a": len(a["cls"]), "n_b": len(b["cls"]),
            "class_changes": int(sum(a["cls"][i] != b["cls"][j] for i, j in pairs)), "matched": len(pairs),
            "ious": ab["ious"] + ba["ious"], "dconf": ab["dconf"] + ba["dconf"],
            "crossings_a_only": ab["crossings"], "crossings_b_only": ba["crossings"],
            "no_counterpart": ab["no_counterpart"] + ba["no_counterpart"]}


def summarize(rows, key, tol=None):
    """Totals over images; `pass` only when tolerances are given (conversion checks)."""
    rs = [r[key] for r in rows]
    ious, dconf = sum((r["ious"] for r in rs), []), sum((r["dconf"] for r in rs), [])
    matched = sum(r["matched"] for r in rs)
    s = {"boxes_a": sum(r["n_a"] for r in rs), "boxes_b": sum(r["n_b"] for r in rs), "matched": matched,
         "class_agreement": 1 - sum(r["class_changes"] for r in rs) / matched if matched else None,
         "mean_iou": float(np.mean(ious)) if ious else None, "p05_iou": float(np.percentile(ious, 5)) if ious else None,
         "min_iou": float(np.min(ious)) if ious else None,
         "mean_dconf": float(np.mean(dconf)) if dconf else None,
         "p95_dconf": float(np.percentile(dconf, 95)) if dconf else None, "max_dconf": float(max(dconf, default=0)),
         "threshold_crossings": sum(len(r["crossings_a_only"]) + len(r["crossings_b_only"]) for r in rs),
         "no_counterpart": sum(r["no_counterpart"] for r in rs),
         "images_with_different_reports": sum(bool(r["crossings_a_only"] or r["crossings_b_only"] or r["no_counterpart"])
                                              for r in rs)}
    if tol:
        s["pass"] = bool(matched and s["class_agreement"] == 1.0 and s["mean_iou"] >= tol["mean_iou"]
                         and s["max_dconf"] <= tol["max_dconf"] and s["no_counterpart"] == 0)
    return s
