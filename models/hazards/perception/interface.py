"""Inputs and outputs of the Model 3 component (a local adapter: the shared contracts are unchanged, see README.md).

Conventions:
  time        seconds on one monotonic clock (the capture clock of the camera frames)
  image       the original frame (BGR uint8, the orientation the detectors saw); boxes are x1, y1, x2, y2 pixels of it
  camera      x right, y down, z forward (OpenCV); ARKit / CoreMotion data are converted in recording.py
  world       gravity-aligned, metres: horizontal position (x, z); yaw = atan2 of the camera's forward direction
              (x, z), increasing when the camera turns right
  distances   in camera heights (the camera's height above the ground) unless a field says metres
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ped_assist.contracts.types import Detection

# A detector run on one frame: did it run, and what did it return
RAN, SKIPPED, FAILED = "ran", "skipped", "failed"


@dataclass
class SourceResult:
    status: str = RAN                      # ran (detections may be empty) | skipped (did not run) | failed
    detections: list = field(default_factory=list)   # Detection, original-frame pixels
    t_capture: Optional[float] = None      # capture time of the frame it ran on; None = this frame
    frame_id: Optional[int] = None         # id of that frame
    error: str = ""


@dataclass
class Intrinsics:
    fx: float                              # focal length, pixels of the original frame
    fy: float
    cx: float                              # principal point
    cy: float


@dataclass
class Pose:
    yaw: float                             # camera yaw in the world frame, radians
    position: Optional[tuple] = None       # horizontal camera position (x, z), metres
    valid: bool = True                     # visual-inertial tracking normal; False: position not used


@dataclass
class FrameInput:
    frame_id: int
    t: float
    results: dict                          # source ("3a", "3b") -> SourceResult; a missing source = skipped
    image: Optional[np.ndarray] = None     # needed for phase correlation, the ground region, vanishing points
    width: int = 0                         # frame size when image is None
    height: int = 0
    intrinsics: Optional[Intrinsics] = None
    gravity: Optional[tuple] = None        # unit gravity vector in camera coordinates
    pose: Optional[Pose] = None
    depth: Optional[np.ndarray] = None     # metres, any resolution covering the same field of view
    image_shift: Optional[tuple] = None    # replay: image motion since the previous frame (dx, dy) pixels
    horizon: Optional[object] = None       # an external horizon (spatial.geometry.Horizon) instead of gravity / image
    walking: Optional[tuple] = None        # an external walking direction (psi, sd) radians relative to the camera


@dataclass
class Hazard:
    """One environmental observation. Never a statement that anything else is absent."""
    track_id: str                          # "<source>:<id>", stable while the track lives
    source: str
    cls: str                               # voted class
    class_share: float                     # share of the class vote
    conf: float                            # confidence of the last matched detection
    box: tuple                             # current box (moved by camera / object motion while missed)
    status: str                            # observed | persisted | predicted
    age_s: float                           # since the capture of the last matched detection
    hits: int
    kind: str                              # upright | flat | elevated
    contact: str                           # visible | truncated | occluded | elevated | above_horizon | off_ground
    footprint: str                         # box | profile
    lateral: tuple                         # footprint (left, right), camera heights
    distance: float                        # camera heights to the near contact point; nan if unknown
    distance_range: tuple                  # over the horizon uncertainty
    far: float                             # flat objects: far edge, camera heights (box top: overstated by 3B)
    distance_m: Optional[float]            # metres only when the camera height is known (scale_source)
    scale_source: Optional[str]            # depth | configured | None
    ttc_s: float                           # time to contact; inf if not approaching or unknown
    band: str                              # near | mid | far | unknown
    side: str                              # left | ahead | right
    relevance: float
    relevance_range: tuple                 # over the horizon and walking-direction uncertainty
    in_path: bool                          # smoothed, with hysteresis
    path: str                              # in | out | uncertain
    certainty: float
    score: float
    duplicate_of: Optional[str] = None     # set in FrameOutput.duplicates: the track this one repeats
    eligible: bool = False                 # meets the announcement criteria now
    newly_eligible: bool = False           # first frame this track meets them
    not_eligible: tuple = ()               # the failed criteria
    detection_tag: str = ""                # Detection.model of the last match (replay and evaluation)
    meta: Optional[dict] = None            # geometric metadata of the last matched observation (GeoDetection), or None


@dataclass
class FrameOutput:
    frame_id: int
    t: float
    hazards: list                          # Hazard, ranked by score (duplicates removed)
    duplicates: list                       # Hazard with duplicate_of set
    expired: list                          # dicts: track_id, source, cls, box, age_s; never "gone", never announced
    sources: dict                          # source -> {"status", "delay_s", "detections", "error"}
    horizon: dict                          # y, roll, conf, source, heading, heading_sd
    walking: dict                          # psi_deg, sd_deg, state
    camera_height_m: Optional[float]
    shift: tuple
    timings_ms: dict
    diagnostics: dict = field(default_factory=dict)


@dataclass
class GeoDetection(Detection):
    """A Detection that carries the geometric metadata of the observation it came from (the LiDAR source:
    height_change_m, footprint_m). Tracking copies detections with dataclasses.replace, which keeps the subclass, so
    the metadata travels with its own detection to the track and to Hazard.meta, never by box overlap."""
    meta: Optional[dict] = None


def detection(cls, conf, xyxy, tag="", meta=None):
    """A Detection; with meta, a GeoDetection (detections without metadata are plain Detections, as before)."""
    box = tuple(float(v) for v in xyxy)
    return Detection(cls, float(conf), box, tag) if meta is None else GeoDetection(cls, float(conf), box, tag, meta)
