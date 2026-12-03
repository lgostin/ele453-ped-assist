import Foundation

/// Swift port of models/hazards/perception/pose_filter.py (Windows Phase 6C.1, commit 7710b4e): causal rejection of
/// visual-inertial position discontinuities before the walking direction uses them.
///
/// ARKit can report the camera position jumping by tens of centimetres between frames while tracking stays "normal"
/// (first walk: 133 jumps, 127 within 30 s). A step faster than maxSpeed (6 m/s: no pedestrian moves 0.2 m in 1/30 s)
/// is a discontinuity: its excess over the expected motion v dt goes into an offset, and the position used is
/// p - offset, so the trajectory stays continuous. Within holdS of a rejected step the pose counts as degraded: its
/// position is not used and the walking direction falls back to the camera yaw. Uses only the past; a gap longer than
/// maxGapS restarts it. The recorded ARKit pose is never changed; only the copy given to the walking estimate is.
/// Validated against PedAssistTests/Fixtures/pose_filter (generated from the Python reference).
final class PoseFilter {
    let maxSpeed: Double, alpha: Double, maxGapS: Double, holdS: Double
    private(set) var rejected = 0
    private var lastRejectT = -1e9
    private var last: (Double, Double)?
    private var lastT = 0.0
    private(set) var offset = (0.0, 0.0)
    private var v = (0.0, 0.0)

    init(maxSpeed: Double = 6.0, alpha: Double = 0.2, maxGapS: Double = 0.5, holdS: Double = 1.0) {
        (self.maxSpeed, self.alpha, self.maxGapS, self.holdS) = (maxSpeed, alpha, maxGapS, holdS)
    }

    /// position: horizontal (x, z) in metres. Returns the corrected position and whether this step was rejected.
    func update(t: Double, position: (Double, Double)) -> ((Double, Double), Bool) {
        let (x, z) = position
        guard let prev = last, t - lastT <= maxGapS else {
            last = (x, z)
            lastT = t
            v = (0, 0)
            return ((x - offset.0, z - offset.1), false)
        }
        let dt = max(t - lastT, 1e-6)
        let dx = x - prev.0, dz = z - prev.1
        let jump = hypot(dx, dz) / dt > maxSpeed
        if jump {
            // The expected motion stays in the trajectory, the rest of the step goes into the offset
            offset = (offset.0 + dx - v.0 * dt, offset.1 + dz - v.1 * dt)
            rejected += 1
            lastRejectT = t
        } else {
            v = (v.0 + alpha * (dx / dt - v.0), v.1 + alpha * (dz / dt - v.1))
        }
        last = (x, z)
        lastT = t
        return ((x - offset.0, z - offset.1), jump)
    }

    /// True within holdS of the last rejected step.
    func degraded(t: Double) -> Bool { t - lastRejectT <= holdS }
}
