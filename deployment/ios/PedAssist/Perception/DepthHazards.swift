import Foundation
import simd

/// Swift port of models/hazards/spatial/depth_hazards.py detect() with depth_plane.confident_points / gravity_frame
/// (Windows Phase 6C, frozen development baseline lidar_levelchange_dev_v1 at 450bf90). Specification:
/// models/hazards/spatial/DEPTH_HAZARDS_SPEC.md; section numbers below refer to it. Level changes ahead (descending
/// and ascending edges: kerbs, steps, stair tops) from one LiDAR depth map, by classical geometry. The thresholds were
/// set on one development walk and are frozen: never tune them here. Double precision from the points on, because
/// every decision is a threshold comparison. Validated on PedAssistTests/DepthHazardsFixtureTests (23 cases).
enum DepthHazards {
    /// DEPTH in depth_hazards.py (the fixtures repeat it).
    static let minConf: UInt8 = 2, step = 2, cell = 0.1, z0 = 0.4, z1 = 5.0, xHalf = 1.2, refZ = (0.4, 2.5),
               cameraHeight = (0.8, 2.0), refX = 0.6, minRefPoints = 30, maxAbove = 0.4, minPoints = 3, maxGap = 0.6,
               minDrop = 0.10, minRise = 0.06, maxRise = 0.4, minGrade = 0.35, minWidth = 0.3, maxGapDrop = 1.5,
               minGradeHidden = 0.2, nearBand = 0.3, plateau = 0.04, groundTol = 0.08, closeCells = 5
    static let nz = 46, nx = 24, gap = 6, gapDrop = 15        // round((z1 - z0) / cell), round(2 xHalf / cell), ...

    /// Depth (metres, 0 or non-finite = no return) and ARKit confidence in the canonical (upright) orientation.
    struct DepthMap {
        let width: Int, height: Int
        var depth: [Double]                    // row-major, width x height
        var confidence: [UInt8]
    }

    struct Component {
        var kind: String                       // elevation_drop | elevation_rise
        var zNear, zFar, xLeft, xRight, dh, widthM, groundY: Double
    }

    /// Every stage, for the fixtures; `components` nil = no evidence (no ground reference).
    struct Result {
        var points = 0
        var groundY: Double?
        var grid: [Double] = []                // nz x nx, row-major, NaN = empty cell
        var drop: [Bool] = [], rise: [Bool] = []
        var components: [Component]?
    }

    /// Section 3: rows (right, up, forward) of the camera -> gravity-aligned rotation.
    static func gravityFrame(_ g: SIMD3<Double>) -> (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>) {
        let up = -g / simd_length(g)
        let ez = SIMD3<Double>(0, 0, 1)
        var forward = ez - simd_dot(ez, up) * up
        forward /= simd_length(forward)
        return (simd_cross(forward, up), up, forward)
    }

    /// NumPy's default (linear) percentile of unsorted values.
    static func percentile(_ values: [Double], _ q: Double) -> Double {
        let s = values.sorted()
        let r = q / 100 * Double(s.count - 1)
        let lo = Int(r.rounded(.down)), hi = Int(r.rounded(.up))
        return s[lo] + (r - Double(lo)) * (s[hi] - s[lo])
    }

    /// kDepth: [fx, fy, cx, cy] of the canonical depth map; gravity: unit vector in canonical camera axes.
    static func detect(_ map: DepthMap, kDepth: [Double], gravity: SIMD3<Double>) -> Result {
        var out = Result()
        // Section 2: confident points on every step-th pixel, back-projected (z along the optical axis)
        let (right, up, forward) = gravityFrame(gravity)
        var Q: [SIMD3<Double>] = []
        Q.reserveCapacity(map.width * map.height / (step * step))
        for v in stride(from: 0, to: map.height, by: step) {
            for u in stride(from: 0, to: map.width, by: step) {
                let i = v * map.width + u, z = map.depth[i]
                guard z.isFinite, z > 0, map.confidence[i] >= minConf else { continue }
                let P = SIMD3((Double(u) - kDepth[2]) * z / kDepth[0], (Double(v) - kDepth[3]) * z / kDepth[1], z)
                Q.append(SIMD3(simd_dot(right, P), simd_dot(up, P), simd_dot(forward, P)))
            }
        }
        out.points = Q.count
        // Section 4: ground reference from the nearest ground ahead in the corridor
        let near = Q.filter { $0.z >= refZ.0 && $0.z < refZ.1 && abs($0.x) < refX }
        guard near.count >= minRefPoints else { return out }
        let zCut = percentile(near.map(\.z), 2) + nearBand
        let nearest = near.filter { $0.z < zCut }
        guard nearest.count >= minRefPoints else { return out }
        let groundY = percentile(nearest.map(\.y), 25)
        guard cameraHeight.0 <= -groundY, -groundY <= cameraHeight.1 else { return out }
        out.groundY = groundY
        // Section 5: height grid (25th percentile per cell) after removing obstacles
        var cells = [[Double]](repeating: [], count: nz * nx)
        for q in Q where q.y <= groundY + maxAbove {
            let iz = Int(((q.z - z0) / cell).rounded(.down)), ix = Int(((q.x + xHalf) / cell).rounded(.down))
            if iz >= 0, iz < nz, ix >= 0, ix < nx { cells[iz * nx + ix].append(q.y) }
        }
        out.grid = cells.map { $0.count >= minPoints ? percentile($0, 25) : .nan }
        (out.drop, out.rise, out.components) = levelChanges(out.grid, groundY)
        return out
    }
}
