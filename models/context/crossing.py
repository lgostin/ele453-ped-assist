"""Model 1 interpretation for one run: crosswalk presence and crossing geometry from the segmentation output.

Input is the model's own S x S output (the letterbox, models/context/seg_cache.py): either the 2-class logits, as the
Core ML export gives them (`prob_from_logits`), or the crosswalk probability. Nothing is resampled to the camera
resolution:
  presence  the fraction of the letterbox's valid (non-padding) pixels with P(crosswalk) >= 0.5, the quantity the
            evaluation measured (results/context/*/eval_presence.json)
  geometry  a regular grid of ground points in the walking frame (camera heights) is projected into the camera image
            with Model 3's ground-plane model (models/hazards/spatial/geometry.py, horizon from gravity, walking
            direction from Model 3's ARKit estimator) and each point samples the probability map bilinearly at its
            letterbox position. The footprint is therefore measured on the ground, not in the perspective image.

The crossing direction is the long axis of the chosen footprint component (PCA): a crosswalk is longer across the
road than it is wide. Below MIN_ELONGATION (a footprint cut off by the image edges) the direction is unknown, not
guessed. Angles are axial (a line, not a heading): they live in -90..90 degrees, relative to the walking direction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from models.hazards.spatial.geometry import Horizon, SpatialConfig, ground_to_image, prior_horizon
from models.hazards.spatial.walking import with_walking

PIXEL_PROB = 0.5             # a pixel is crosswalk when P(crosswalk) >= 0.5 (argmax of the 2-class output)
PRESENCE_THRESHOLD = 0.005   # fraction of valid pixels; at 512 px: WalkScapes recall 0.667 / specificity 0.975
GRID_X = (-6.0, 6.0)         # ground grid, walking frame, camera heights (1 camera height ~ 1.3 m at chest height)
GRID_Z = (0.5, 12.0)
GRID_STEP = 0.1
MIN_CELLS = 30               # a footprint component smaller than 0.3 square camera heights is ignored
MIN_ELONGATION = 1.4         # long / short axis (standard deviations) needed to trust the crossing direction
ALIGNED_DEG = 20.0           # crossing direction within this of the walking direction counts as aligned


@dataclass(frozen=True)
class Walking:
    """Walking direction relative to the camera, from Model 3's estimator (models/hazards/spatial/walking.py
    update_walking; Swift: SpatialTemporal walking + PoseFilter): psi and sd in radians, right positive, and its
    state walking | stationary | assumed | unknown. ARKit's tracking state travels with it."""
    psi: float = 0.0
    sd: float = math.radians(25.0)
    state: str = "unknown"
    tracking: str = "unknown"

    @property
    def known(self) -> bool:
        return self.state in ("walking", "stationary") and math.degrees(self.sd) < ALIGNED_DEG


@dataclass
class CrossingObservation:
    t: float                 # camera capture time of the frame the run used (seconds)
    present: bool            # presence test passed (fraction >= threshold)
    fraction: float          # crosswalk pixels / valid letterbox pixels
    confidence: float = 0.0  # mean probability over the chosen footprint
    components: int = 0      # separate crosswalk footprints on the ground grid
    near: float = math.nan   # distance to the near edge of the chosen footprint (camera heights)
    far: float = math.nan    # distance to its far edge (camera heights, limited by GRID_Z and the image)
    lateral: float = math.nan  # X of the footprint centroid (camera heights, negative = left)
    side: str = "unknown"    # left | ahead | right of the walking corridor
    on_path: bool = False    # the footprint overlaps the walking corridor
    angle_deg: float = math.nan  # crossing direction relative to the walking direction (axial, right positive)
    elongation: float = math.nan
    aligned: bool | None = None  # None when the crossing direction or the walking direction is unknown
    truncated: bool = False  # the footprint reaches the image bottom: the user may already be on it
    walking_state: str = "unknown"


def prob_from_logits(logits: np.ndarray) -> np.ndarray:
    """(2, S, S) or (1, 2, S, S) logits (background, crosswalk) -> P(crosswalk) = 1 / (1 + exp(l0 - l1))."""
    l = np.asarray(logits, np.float32).reshape(2, *np.shape(logits)[-2:])
    return 1.0 / (1.0 + np.exp(np.clip(l[0] - l[1], -60, 60)))


def letterbox_box(S: int, W: int, H: int):
    """(scale, left, top, width, height) of the image inside the S x S letterbox (same rounding as training)."""
    r = S / max(W, H)
    nw, nh = round(W * r), round(H * r)
    return r, (S - nw) // 2, (S - nh) // 2, nw, nh


def presence_fraction(prob: np.ndarray, W: int, H: int) -> float:
    _, left, top, nw, nh = letterbox_box(prob.shape[0], W, H)
    return float((prob[top:top + nh, left:left + nw] >= PIXEL_PROB).mean())


def ground_grid(prob: np.ndarray, W: int, H: int, hz: Horizon, cfg: SpatialConfig):
    """Crosswalk probability on the ground grid, sampled bilinearly in the letterbox map (nan where the ground point
    is outside the image or above the horizon), plus whether each point lies in the bottom image band."""
    xs = np.arange(GRID_X[0], GRID_X[1] + 1e-6, GRID_STEP)
    zs = np.arange(GRID_Z[0], GRID_Z[1] + 1e-6, GRID_STEP)
    X, Z = np.meshgrid(xs, zs)                       # rows = distance, columns = lateral
    u, v = ground_to_image(X, Z, hz, W, H, cfg)      # camera-image pixels
    inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    r, left, top, _, _ = letterbox_box(prob.shape[0], W, H)
    # pixel centres: camera pixel (u, v) covers [u, u+1); its centre maps to letterbox coordinate left + (u+0.5) r - 0.5
    mx = np.where(inside, left + (u + 0.5) * r - 0.5, -10).astype(np.float32)
    my = np.where(inside, top + (v + 0.5) * r - 0.5, -10).astype(np.float32)
    p = cv2.remap(prob.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = np.where(inside, p, np.nan)
    bottom = inside & (v >= H * (1 - cfg.edge_margin))
    return X, Z, p, bottom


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
                     cfg: SpatialConfig | None = None, walking: Walking | None = None) -> CrossingObservation:
    """prob: the S x S crosswalk probability in model-input (letterbox) coordinates. W, H: the canonical camera
    image. t: its capture timestamp. hz: the frame's horizon from gravity (without it a level-camera prior).
    cfg: SpatialConfig with focal_ratio = fx / max(W, H) from the frame's intrinsics. walking: Model 3's estimate."""
    cfg = cfg or SpatialConfig()
    walking = walking or Walking()
    hz = with_walking(hz or prior_horizon(W, H, cfg), walking.psi, walking.sd, W, H, cfg)
    frac = presence_fraction(prob, W, H)
    obs = CrossingObservation(t, frac >= PRESENCE_THRESHOLD, frac, walking_state=walking.state)
    X, Z, p, bottom = ground_grid(prob, W, H, hz, cfg)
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
    # Long axis of the footprint on the ground; an axis has no sign, so fold it into -90..90 degrees
    evals, evecs = np.linalg.eigh(np.cov(pts.T))
    obs.elongation = float(math.sqrt(evals[1] / max(evals[0], 1e-9)))
    dx, dz = evecs[:, 1]
    obs.angle_deg = (math.degrees(math.atan2(dx, dz)) + 90) % 180 - 90
    if obs.elongation < MIN_ELONGATION:
        obs.angle_deg = math.nan
    elif walking.known:
        obs.aligned = abs(obs.angle_deg) <= ALIGNED_DEG
    return obs
