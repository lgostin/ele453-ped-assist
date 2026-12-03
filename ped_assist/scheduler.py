"""Deterministic per-frame schedule of the three subsystems (ARCHITECTURE section 5), for replay and evaluation.

Rates are those provisionally agreed for the iPhone (deployment/ios CrossingScheduler, 2026-11-30), written as
camera-frame intervals at 30 fps so a run is always on a real frame and the schedule is repeatable:
  Model 1   3 Hz (every 10th frame),  5 Hz (every 6th) in crossing mode
  Model 2   1 Hz (every 30th frame),  7.5 Hz (every 4th) in crossing mode
  Model 3A  15 Hz (every 2nd), 3B 5 Hz (every 6th), LiDAR every frame: not affected by crossing mode
Crossing mode itself comes from models/context/context_state.py. Proposal for the shared runtime: needs agreement.
"""
from __future__ import annotations

INTERVALS = {          # name: (normal, crossing mode), in camera frames
    "model1": (10, 6),
    "model2": (30, 4),
    "model3a": (2, 2),
    "model3b": (6, 6),
    "lidar": (1, 1),
}


class Scheduler:
    def __init__(self, intervals=None):
        self.intervals = intervals or INTERVALS
        self.last_run = {name: None for name in self.intervals}

    def due(self, frame_index: int, crossing_mode: bool) -> list[str]:
        """Subsystems to run on this frame. Counting from each subsystem's last run (not frame_index % n) means a
        switch into crossing mode shortens the wait at once instead of waiting for the next multiple."""
        out = []
        for name, (normal, crossing) in self.intervals.items():
            step = crossing if crossing_mode else normal
            last = self.last_run[name]
            if last is None or frame_index - last >= step:
                out.append(name)
                self.last_run[name] = frame_index
        return out
