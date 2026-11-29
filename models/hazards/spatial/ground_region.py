"""Classical appearance-based ground region (after Ulrich and Nourbakhsh, 2000), and non-ground blobs in the corridor.

Assumption: the patch just in front of the user's feet (bottom centre of the frame) is walkable ground. Its
colour is modelled as a Gaussian in CIELAB with mean mu and covariance Sigma. A pixel x is ground-like when its
squared Mahalanobis distance D^2 = (x - mu)^T Sigma^-1 (x - mu) is below the chi-square 99 % quantile for 3
degrees of freedom. Lightness is down-weighted so shadows stay ground. Opening removes speckle, closing bridges
paver joints, and only the connected component touching the seed is kept.

Non-ground blobs inside the corridor are reported as *uncertain* observations: they may be obstacles of any
class, or harmless paint, shadows and manhole covers. Ground-like appearance is never evidence that the
path is free: a hazard can look like the surface around it (a drop, a glass door, a dark hole in shadow).
"""
from __future__ import annotations

import cv2
import numpy as np

from models.hazards.spatial.geometry import image_to_horizon

PARAMS = {
    "work_width": 160,
    "seed_rows": 0.12, "seed_cols": 0.3,   # seed patch: bottom 12 % of rows, middle 30 % of columns
    "lightness_weight": 0.4,               # L is scaled by this before modelling (shadow tolerance)
    "chi2": 11.34,                         # 99 % quantile of chi-square with 3 degrees of freedom
    "open_ksize": 3, "close_ksize": 7,
    "blob_min_area": 0.004,                # blobs smaller than this fraction of the image are dropped
}


def ground_mask(image_bgr, hz, p=PARAMS):
    """Ground-like mask at work resolution (uint8 0/1), the scale factor, and the seed model's spread."""
    H, W = image_bgr.shape[:2]
    scale = p["work_width"] / W
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= p["lightness_weight"]
    h, w = lab.shape[:2]
    r0, c0, c1 = int(h * (1 - p["seed_rows"])), int(w * (0.5 - p["seed_cols"] / 2)), int(w * (0.5 + p["seed_cols"] / 2))
    seed = lab[r0:, c0:c1].reshape(-1, 3)
    mu = seed.mean(0)
    cov = np.cov(seed.T) + np.eye(3) * 4.0        # regularised: a perfectly uniform seed would be singular
    diff = lab.reshape(-1, 3) - mu
    d2 = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff).reshape(h, w)
    mask = (d2 < p["chi2"]).astype(np.uint8)
    # Ground lies below the horizon
    ys, xs = np.mgrid[0:h, 0:w]
    _, v = image_to_horizon(xs / scale, ys / scale, hz, W, H)
    mask[v <= 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((p["open_ksize"],) * 2, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((p["close_ksize"],) * 2, np.uint8))
    # Keep only the components that touch the seed patch
    _, labels = cv2.connectedComponents(mask, connectivity=4)
    keep = np.setdiff1d(np.unique(labels[r0:, c0:c1]), [0])
    mask = np.isin(labels, keep).astype(np.uint8)
    return mask, scale, float(np.sqrt(np.trace(cov) / 3))


def corridor_blobs(mask, scale, corridor, p=PARAMS):
    """Boxes (x1, y1, x2, y2, area fraction) of non-ground components inside the corridor, in original pixels."""
    h, w = mask.shape
    region = np.zeros((h, w), np.uint8)
    if len(corridor) >= 3:
        cv2.fillPoly(region, [np.round(corridor * scale).astype(np.int32)], 1)
    candidate = region & (1 - mask)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    blobs = []
    for x, y, bw, bh, area in stats[1:]:
        if area < p["blob_min_area"] * h * w:
            continue
        blobs.append((x / scale, y / scale, (x + bw) / scale, (y + bh) / scale, area / (h * w)))
    return blobs
