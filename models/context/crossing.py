"""Model 1 interpretation for one run: crosswalk presence and crossing geometry from the segmentation output.

The model sees a square letterbox, so its probability map is first mapped back onto the camera image. Geometry
uses the ground-plane model of models/hazards/spatial/geometry.py (shared with Model 3): a regular grid of ground
points in the walking frame (camera heights) is projected into the image and each point takes the label of its
pixel. The footprint is therefore measured on the ground, not in the perspective image, where a far crosswalk is
squashed into a thin band.

The crossing direction is the long axis of the chosen footprint component (PCA): a crosswalk is longer across the
road than it is wide. When the footprint is nearly round (elongation below MIN_ELONGATION, e.g. a crossing cut off
by the image edges) the direction is reported as unknown rather than guessed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from models.hazards.spatial.geometry import Horizon, SpatialConfig, ground_to_image, prior_horizon

PIXEL_PROB = 0.5             # a pixel is crosswalk when P(crosswalk) >= 0.5 (argmax of the 2-class output)
PRESENCE_THRESHOLD = 0.005   # fraction of valid pixels; at 512 px: WalkScapes recall 0.667 / specificity 0.975
GRID_X = (-6.0, 6.0)         # ground grid, walking frame, camera heights (1 camera height ~ 1.3 m at chest height)
GRID_Z = (0.5, 12.0)
GRID_STEP = 0.1
MIN_CELLS = 30               # a footprint component smaller than 0.3 square camera heights is ignored
MIN_ELONGATION = 1.4         # long / short axis (standard deviations) needed to trust the crossing direction
ALIGNED_DEG = 20.0           # crossing direction within this of the walking direction counts as aligned


@dataclass
class CrossingObservation:
    t: float
    present: bool            # presence test passed (fraction >= threshold)
    fraction: float          # crosswalk pixels / valid pixels
    confidence: float = 0.0  # mean probability over the chosen footprint
    components: int = 0      # separate crosswalk footprints on the ground grid
    near: float = math.nan   # distance to the near edge of the chosen footprint (camera heights)
    far: float = math.nan    # distance to its far edge (camera heights, limited by GRID_Z and the image)
    lateral: float = math.nan  # X of the footprint centroid (camera heights, negative = left)
    side: str = "unknown"    # left | ahead | right of the walking corridor
    on_path: bool = False    # the footprint overlaps the walking corridor
    angle_deg: float = math.nan  # crossing direction relative to the walking direction (right positive, -90..90)
    elongation: float = math.nan
    aligned: bool | None = None  # None when the direction is unknown
    truncated: bool = False  # the footprint reaches the image bottom: the user may already be on it


def unletterbox(prob: np.ndarray, W: int, H: int) -> np.ndarray:
    """Model-input map (S x S, letterboxed as in models/context/seg_cache.py) -> H x W map of the camera image."""
    s = prob.shape[0]
    r = s / max(W, H)
    nw, nh = round(W * r), round(H * r)
    top, left = (s - nh) // 2, (s - nw) // 2
    return cv2.resize(prob[top:top + nh, left:left + nw].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def presence_fraction(prob_image: np.ndarray) -> float:
    return float((prob_image >= PIXEL_PROB).mean())


def ground_grid(prob_image, hz: Horizon, cfg: SpatialConfig):
    """Crosswalk probability on the ground grid (nan where the point is outside the image or above the horizon),
    plus whether each grid point projects into the bottom image row band."""
    H, W = prob_image.shape
    xs = np.arange(GRID_X[0], GRID_X[1] + 1e-6, GRID_STEP)
    zs = np.arange(GRID_Z[0], GRID_Z[1] + 1e-6, GRID_STEP)
    X, Z = np.meshgrid(xs, zs)                       # rows = distance, columns = lateral
    u, v = ground_to_image(X.ravel(), Z.ravel(), hz, W, H, cfg)
    inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    p = np.full(X.size, np.nan, np.float32)
    p[inside] = prob_image[v[inside].astype(int), u[inside].astype(int)]
    bottom = np.zeros(X.size, bool)
    bottom[inside] = v[inside] >= H * (1 - cfg.edge_margin)
    return X, Z, p.reshape(X.shape), bottom.reshape(X.shape)


def choose_component(labels, n, X, Z, k):
    """Prefer the footprint that overlaps the walking corridor and starts nearest; otherwise the largest."""
    best, best_key = 0, None
    for i in range(1, n):
        cells = labels == i
        if cells.sum() < MIN_CELLS:
            continue
        on_path = bool((np.abs(X[cells]) <= k).any())
        key = (on_path, -float(Z[cells].min()) if on_path else float(cells.sum()))
        if best_key is None or key > best_key:
            best, best_key = i, key
    return best


def observe_crossing(prob: np.ndarray, W: int, H: int, t: float, hz: Horizon | None = None,
                     cfg: SpatialConfig | None = None) -> CrossingObservation:
    """prob: the model's S x S crosswalk probability (Core ML output crosswalk_prob, or softmax of the PyTorch
    model). hz: the frame's horizon (IMU on the phone); without it a level-camera prior is used."""
    cfg = cfg or SpatialConfig()
    hz = hz or prior_horizon(W, H, cfg)
    img = unletterbox(prob, W, H)
    frac = presence_fraction(img)
    obs = CrossingObservation(t, frac >= PRESENCE_THRESHOLD, frac)
    X, Z, p, bottom = ground_grid(img, hz, cfg)
    occupied = (np.nan_to_num(p) >= PIXEL_PROB).astype(np.uint8)
    n, labels = cv2.connectedComponents(occupied, connectivity=8)
    k = cfg.corridor_half_width
    obs.components = int(sum((labels == i).sum() >= MIN_CELLS for i in range(1, n)))
    best = choose_component(labels, n, X, Z, k)
    if not obs.present or best == 0:
        return obs
    cells = labels == best
    pts = np.stack([X[cells], Z[cells]], 1)
    obs.confidence = float(p[cells].mean())
    obs.near, obs.far = (float(q) for q in np.percentile(pts[:, 1], [5, 95]))
    obs.lateral = float(pts[:, 0].mean())
    obs.on_path = bool((np.abs(pts[:, 0]) <= k).any())
    obs.side = "ahead" if obs.on_path else ("left" if obs.lateral < 0 else "right")
    obs.truncated = bool(bottom[cells].any())
    # Long axis of the footprint on the ground; the sign of an axis is arbitrary, so fold it into -90..90 degrees
    evals, evecs = np.linalg.eigh(np.cov(pts.T))
    obs.elongation = float(math.sqrt(evals[1] / max(evals[0], 1e-9)))
    dx, dz = evecs[:, 1]
    angle = math.degrees(math.atan2(dx, dz))
    obs.angle_deg = (angle + 90) % 180 - 90
    if obs.elongation >= MIN_ELONGATION:
        obs.aligned = abs(obs.angle_deg) <= ALIGNED_DEG
    else:
        obs.angle_deg = math.nan
    return obs
