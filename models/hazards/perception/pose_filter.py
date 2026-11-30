"""Rejection of visual-inertial position discontinuities before the walking direction uses them.

ARKit can report the camera position jumping by tens of centimetres between consecutive frames while tracking stays
"normal" (the first walk: 133 jumps, 127 of them between 390 and 420 s, alternating back and forth along the walking
direction, so the position does not come back as a single-frame spike would). A step between consecutive frames whose
speed |dp| / dt exceeds max_speed (6 m/s: no pedestrian moves 0.2 m in 1 / 30 s) is treated as a discontinuity: its
excess over the expected motion v dt is added to an offset, and the position used is p - offset. The trajectory stays
continuous through relocalisations and oscillations alike. The recorded pose is never changed; only the copy passed
to the walking-direction estimate is.

Degraded: within hold_s of a rejected step the corrected position is still not trusted (on the first walk the
position oscillated between the jumps too), so frame inputs mark the pose invalid and the walking direction falls
back to the camera-yaw rule (walking.py "assumed") instead of the displacement.

Live: uses only the past (v is a smoothed velocity of accepted steps). Gaps longer than max_gap_s restart it.
"""
from __future__ import annotations

import math


class PoseFilter:
    def __init__(self, max_speed=6.0, alpha=0.2, max_gap_s=0.5, hold_s=1.0):
        self.max_speed, self.alpha, self.max_gap_s, self.hold_s = max_speed, alpha, max_gap_s, hold_s
        self.last_reject_t = -1e9
        self.last, self.last_t, self.offset, self.v = None, None, (0.0, 0.0), (0.0, 0.0)
        self.rejected = 0

    def update(self, t, position):
        """position: horizontal (x, z) in metres. Returns (corrected position, True if this step was rejected)."""
        x, z = position
        if self.last is None or t - self.last_t > self.max_gap_s:
            self.last, self.last_t, self.v = (x, z), t, (0.0, 0.0)
            return (x - self.offset[0], z - self.offset[1]), False
        dt = max(t - self.last_t, 1e-6)
        dx, dz = x - self.last[0], z - self.last[1]
        jump = math.hypot(dx, dz) / dt > self.max_speed
        if jump:
            # The expected motion stays in the trajectory, the rest of the step goes into the offset
            self.offset = (self.offset[0] + dx - self.v[0] * dt, self.offset[1] + dz - self.v[1] * dt)
            self.rejected += 1
            self.last_reject_t = t
        else:
            a = self.alpha
            self.v = (self.v[0] + a * (dx / dt - self.v[0]), self.v[1] + a * (dz / dt - self.v[1]))
        self.last, self.last_t = (x, z), t
        return (x - self.offset[0], z - self.offset[1]), jump

    def degraded(self, t):
        """True within hold_s of the last rejected step."""
        return t - self.last_reject_t <= self.hold_s
