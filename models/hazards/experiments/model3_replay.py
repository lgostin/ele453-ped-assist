"""Replay of per-frame detections through the Model 3 component under a detector schedule (no network runs).

A schedule says, per source, on which frames the detector starts, how long its result takes and how often it
fails. Detections are always those computed on the frame the run started on (its capture time); the result is
delivered on the first frame at or after capture + latency. Between deliveries the source is "skipped" (no
evidence). skip_as_empty reproduces the wrong handling, a skipped run reported as an empty list (counted as misses).

  {"every": n}                         run on every n-th frame (frame based)
  {"rate": hz}                         run when the timestamp reaches the next slot of a hz clock (time based)
  {"latency_s": s, "fail": p}          result delay, failure probability (failed = no evidence, like skipped)
A source whose detections on its start frame are None had no input there (LiDAR without depth or ground reference):
that run delivers skipped, never an empty list.
"""
from __future__ import annotations

import numpy as np

from models.hazards.perception.interface import FAILED, RAN, SKIPPED, FrameInput, SourceResult

SCHEDULES = {
    "all_frames": {"3a": {}, "3b": {}},
    "3b_every3": {"3a": {}, "3b": {"every": 3}},
    "3b_every3_skip_as_empty": {"3a": {}, "3b": {"every": 3, "skip_as_empty": True}},
    "rate_15_5": {"3a": {"rate": 15}, "3b": {"rate": 5}},
    "rate_10_3": {"3a": {"rate": 10}, "3b": {"rate": 3}},
    # Assumed on-device latencies (not measured on an iPhone): 3A at 960 px slower than 3B at 640 px
    "rate_10_3_late": {"3a": {"rate": 10, "latency_s": 0.07}, "3b": {"rate": 3, "latency_s": 0.12}},
    "rate_10_3_late_fail10": {"3a": {"rate": 10, "latency_s": 0.07, "fail": 0.1},
                              "3b": {"rate": 3, "latency_s": 0.12, "fail": 0.1}},
    # The rates of the integrated iPhone build (3A 15 Hz, 3B 5 Hz), the LiDAR geometry at the proposed 5 Hz
    "rate_15_5_lidar5": {"3a": {"rate": 15}, "3b": {"rate": 5}, "lidar": {"rate": 5}},
    "rate_15_5_lidar10": {"3a": {"rate": 15}, "3b": {"rate": 5}, "lidar": {"rate": 10}},
    "rate_15_5_lidar15": {"3a": {"rate": 15}, "3b": {"rate": 5}, "lidar": {"rate": 15}},
    "rate_15_5_lidar30": {"3a": {"rate": 15}, "3b": {"rate": 5}, "lidar": {"rate": 30}},
}


class Scheduler:
    """Turns per-frame detections into the SourceResults a real asynchronous runtime would deliver."""

    def __init__(self, schedule, seed=0):
        self.schedule, self.rng = schedule, np.random.default_rng(seed)
        self.next_due = {s: 0.0 for s in schedule}
        self.pending = {}            # source -> (deliver_t, SourceResult)
        self.runs = {s: 0 for s in schedule}

    def _starts(self, source, i, t):
        rule = self.schedule[source]
        if source in self.pending:   # the model is still busy with the previous frame
            return False
        if "rate" in rule:
            if t + 1e-9 < self.next_due[source]:
                return False
            # The clock keeps its own slots, so a 15 Hz model on 30 fps frames runs on every other frame
            self.next_due[source] = max(self.next_due[source] + 1 / rule["rate"], t - 0.5 / rule["rate"])
            return True
        return i % rule.get("every", 1) == 0

    def results(self, i, t, frame_id, dets_by_source):
        out = {}
        for source, rule in self.schedule.items():
            if self._starts(source, i, t):
                self.runs[source] += 1
                failed = self.rng.random() < rule.get("fail", 0.0)
                dets = dets_by_source.get(source, [])
                # None: the source had no input on that frame (LiDAR: no depth or no ground reference), no evidence
                r = SourceResult(FAILED, [], t, frame_id, "simulated failure") if failed else \
                    SourceResult(SKIPPED) if dets is None else SourceResult(RAN, list(dets), t, frame_id)
                self.pending[source] = (t + rule.get("latency_s", 0.0), r)
            if source in self.pending and t + 1e-9 >= self.pending[source][0]:
                out[source] = self.pending.pop(source)[1]
            elif rule.get("skip_as_empty"):
                out[source] = SourceResult(RAN, [], t, frame_id)
            else:
                out[source] = SourceResult(SKIPPED)
        return out


def replay(component, frames, dets, t_of, schedule, seed=0, horizon_of=None, walking_of=None, image_of=None):
    """Yields (index, FrameOutput) for every frame. dets[i]: {source: [Detection]} computed on frame i."""
    sched = Scheduler(schedule, seed)
    for i in range(len(dets)):
        t = t_of(i)
        frame = FrameInput(i, t, sched.results(i, t, i, dets[i]),
                           image=image_of(i) if image_of else (frames[i] if frames is not None else None),
                           width=component.W, height=component.H,
                           horizon=horizon_of(i) if horizon_of else None,
                           walking=walking_of(i) if walking_of else None)
        yield i, component.process(frame)
