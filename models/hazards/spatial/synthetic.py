"""Synthetic street scenes with exact ground truth, for the tests and the temporal evaluation (not used at runtime).

World frame (metres): X right, Y down, Z forward along the walking direction; the ground is Y = 0. The user walks
along X = 0 at speed s, so the camera centre is C = (0, -h_c, s t). It is turned by pitch theta (down positive),
roll phi and yaw psi: a world point P has camera coordinates P_c = R (P - C) with R = R_z(phi) R_x(theta) R_y(psi),
and pixel coordinates x = f X_c / Z_c + W / 2, y = f Y_c / Z_c + H / 2.

Objects are boxes standing on the ground (width along X, depth along Z, height; flat objects have height 0) that
may move at constant velocity. Truth per object and time: the image box of its projected corners, and the lateral
footprint and forward distance of its near face from the user, in camera heights, with the corridor rule of
geometry.place. The simulated detector adds box jitter (Gaussian, a fraction of the box size), misses in bursts
(a two-state Markov chain) and one-frame false positives.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from models.hazards.spatial import geometry as geo
from ped_assist.contracts.types import Detection

W, H, FOCAL = 640, 360, 480.0          # FOCAL = 0.75 x long side, the SpatialConfig default


@dataclass
class Obj:
    cls: str
    x: float                    # footprint centre at t = 0 (m)
    z: float
    w: float = 0.4              # extent along X, Z and height (m)
    d: float = 0.4
    h: float = 1.0
    vx: float = 0.0             # velocity (m/s)
    vz: float = 0.0


@dataclass
class Scene:
    name: str
    objects: list
    speed: float = 1.2                                  # walking speed (m/s)
    pose: Callable = lambda t: (15.0, 0.0, 0.0)         # pitch, roll, yaw in degrees at time t
    h_c: float = 1.4
    duration: float = 8.0
    fps: float = 30.0
    extras: dict = field(default_factory=dict)


def rotation(pitch, roll, yaw):
    p, r, y = (math.radians(a) for a in (pitch, roll, yaw))
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
    return Rz @ Rx @ Ry


def camera(scene: Scene, t):
    return rotation(*scene.pose(t)), np.array([0.0, -scene.h_c, scene.speed * t])


def project(points, R, C):
    """Pixels (N, 2) and camera depth Z_c (N) of world points (N, 3)."""
    pc = (np.asarray(points, float) - C) @ R.T
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = FOCAL * pc[:, :2] / z[:, None] + [W / 2, H / 2]
    return xy, z


def corners(obj: Obj, t):
    x, z = obj.x + obj.vx * t, obj.z + obj.vz * t
    xs, zs = (x - obj.w / 2, x + obj.w / 2), (z - obj.d / 2, z + obj.d / 2)
    ys = (0.0, -obj.h) if obj.h > 0 else (0.0,)
    return np.array([(a, b, c) for a in xs for b in ys for c in zs])


def truth_box(obj: Obj, scene: Scene, t):
    """Image box of the object, clipped to the frame; None when mostly outside or behind the camera."""
    xy, z = project(corners(obj, t), *camera(scene, t))
    if (z < 0.3).any():
        return None
    x1, y1 = xy.min(0)
    x2, y2 = xy.max(0)
    box = (max(x1, 0.0), max(y1, 0.0), min(x2, W), min(y2, H))
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    if area < 0.3 * (x2 - x1) * (y2 - y1) or box[3] - box[1] < 4 or box[2] - box[0] < 2:
        return None
    return box


def truth_geometry(obj: Obj, scene: Scene, t, cfg: geo.SpatialConfig):
    """True distance of the near face, lateral footprint (camera heights, from the user's path), gap, relevance."""
    x, z = obj.x + obj.vx * t, obj.z + obj.vz * t
    dist = (z - obj.d / 2 - scene.speed * t) / scene.h_c
    lo, hi = (x - obj.w / 2) / scene.h_c, (x + obj.w / 2) / scene.h_c
    k = cfg.corridor_half_width
    gap = max(0.0, lo - k, -k - hi)
    return dist, (lo, hi), gap, 1.0 - min(gap / cfg.path_margin, 1.0)


def truth_horizon(scene: Scene, t) -> geo.Horizon:
    """Horizon and walking direction from the vanishing points of ground directions."""
    R, _ = camera(scene, t)
    def vanishing(direction):
        p = R @ np.asarray(direction, float)
        return FOCAL * p[:2] / p[2] + [W / 2, H / 2]
    (x1, y1), (x2, y2) = vanishing((-0.3, 0, 1)), vanishing((0.3, 0, 1))
    roll = math.atan2(y2 - y1, x2 - x1)
    hz = geo.Horizon(y1 + (W / 2 - x1) * math.tan(roll), roll, 1.0, "truth")
    walk = vanishing((0, 0, 1)) - geo.apex(hz, W, H)
    return hz._replace(heading=float(walk @ [math.cos(roll), math.sin(roll)]))


@dataclass
class DetectorSim:
    miss_rate: float = 0.15     # long-run share of missed frames per visible object
    burst: float = 0.6          # P(miss | missed on the previous frame): misses come in runs of 1 / (1 - burst)
    jitter: float = 0.03        # box corner noise, fraction of the box width / height
    fp_rate: float = 0.05       # one-frame false positives per frame
    seed: int = 0
    missed: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        # Stationary miss probability of the Markov chain: p_enter / (1 - burst + p_enter) = miss_rate
        self.p_enter = self.miss_rate * (1 - self.burst) / max(1 - self.miss_rate, 1e-9)

    def detect(self, boxes, classes):
        """Detections for {object id: true box}; returns the list and the object id of each (-1: false positive)."""
        dets, ids = [], []
        for oid, box in boxes.items():
            p = self.burst if self.missed.get(oid) else self.p_enter
            self.missed[oid] = self.rng.random() < p
            if self.missed[oid]:
                continue
            x1, y1, x2, y2 = box
            noise = self.rng.normal(0, self.jitter, 4) * [x2 - x1, y2 - y1, x2 - x1, y2 - y1]
            b = np.clip(np.array(box) + noise, 0, [W, H, W, H])
            conf = float(np.clip(self.rng.normal(0.7, 0.1), 0.36, 0.99))
            dets.append(Detection(classes[oid], conf, tuple(float(v) for v in b), "sim"))
            ids.append(oid)
        if self.rng.random() < self.fp_rate:
            cx, cy = self.rng.uniform(0.1 * W, 0.9 * W), self.rng.uniform(0.55 * H, 0.95 * H)
            s = self.rng.uniform(15, 50)
            cls = sorted(set(classes.values()))[int(self.rng.integers(len(set(classes.values()))))]
            dets.append(Detection(cls, 0.4, (cx - s / 2, cy - s, cx + s / 2, cy), "sim"))
            ids.append(-1)
        return dets, ids
