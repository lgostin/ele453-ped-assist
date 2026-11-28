"""Shared data types for the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Detection:
    """One bounding box from a detector, in pixel coordinates."""

    cls: str                      # unified class name, e.g. "person", "aps_button"
    conf: float                   # detector confidence, 0..1
    xyxy: Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    model: str = ""               # which model produced it ("hazard" / "infra")

    @property
    def cx(self) -> float:
        return 0.5 * (self.xyxy[0] + self.xyxy[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.xyxy[1] + self.xyxy[3])

    @property
    def w(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def h(self) -> float:
        return self.xyxy[3] - self.xyxy[1]


@dataclass
class Track:
    """A detection that has been followed across frames by the tracker."""

    id: int
    cls: str
    det: Detection                 # most recent matched detection
    hits: int = 1                  # frames matched so far
    misses: int = 0                # consecutive frames without a match
    first_t: float = 0.0
    last_t: float = 0.0
    conf_hist: List[float] = field(default_factory=list)
    # free-form per-track memory used by the alert logic
    meta: dict = field(default_factory=dict)

    @property
    def mean_conf(self) -> float:
        return sum(self.conf_hist) / max(len(self.conf_hist), 1)


@dataclass
class Frame:
    image: "object"               # numpy BGR array
    t: float                      # timestamp in seconds
    index: int


@dataclass
class Alert:
    t: float
    priority: int                  # lower number = more important
    message: str
    key: str                       # dedup key, e.g. "vehicle:left"
    track_id: Optional[int] = None
