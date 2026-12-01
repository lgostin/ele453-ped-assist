import CoreVideo
import Foundation
import simd

/// Swift port of models/hazards/perception/lidar.py (450bf90): DepthHazards components as observations and as the
/// SourceResult of the Model 3 component's independent source "lidar" (section 8 of DEPTH_HAZARDS_SPEC.md). A frame
/// without depth, without tracking or without a ground reference is skipped: no evidence, never "no hazard".
enum LidarSource {
    static let source = "lidar", version = "lidar_levelchange_dev_v1"
    static let depthAheadM = 0.6           // ground beyond the near edge in regionPx (a kerb's boxes overlap over frames)

    struct Observation {
        var kind: String
        var distanceM, heightChangeM, widthM: Double
        var footprintM: [(Double, Double)]  // the edge band (x right, z forward), gravity-aligned, metres
        var regionPx: Box?                  // canonical RGB pixels; nil when not in front of the camera
        var confidence: Double
    }

    /// A heuristic that grows with the edge's width, not a probability.
    static func confidence(_ widthM: Double) -> Double { min(1, 0.3 + widthM / 2) }

    /// The near edge plus depthAheadM of ground beyond it, projected with the canonical RGB intrinsics k [fx, fy, cx, cy].
    static func imageBox(_ c: DepthHazards.Component, gravity: SIMD3<Double>, k: [Double], width: Double,
                         height: Double) -> Box? {
        let (r, up, f) = DepthHazards.gravityFrame(gravity)
        var us: [Double] = [], vs: [Double] = []
        for x in [c.xLeft, c.xRight] {
            for z in [c.zNear, c.zNear + depthAheadM] {
                let P = x * r + c.groundY * up + z * f       // R^T Q: gravity frame -> camera
                guard P.z > 0.05 else { return nil }
                us.append((k[0] * P.x + k[2] * P.z) / P.z)
                vs.append((k[1] * P.y + k[3] * P.z) / P.z)
            }
        }
        let x1 = min(max(us.min()!, 0), width - 1), x2 = min(max(us.max()!, 0), width - 1)
        let y1 = min(max(vs.min()!, 0), height - 1), y2 = min(max(vs.max()!, 0), height - 1)
        return x2 - x1 >= 2 && y2 - y1 >= 2 ? Box(x1: x1, y1: y1, x2: x2, y2: y2) : nil
    }

    /// Observations of one canonical depth map, or nil (no evidence).
    static func observe(_ map: DepthHazards.DepthMap, kDepth: [Double], gravity: SIMD3<Double>, k: [Double],
                        width: Double, height: Double) -> [Observation]? {
        guard let found = DepthHazards.detect(map, kDepth: kDepth, gravity: gravity).components else { return nil }
        return found.map { c in
            Observation(kind: c.kind, distanceM: c.zNear, heightChangeM: c.dh, widthM: c.widthM,
                        footprintM: [(c.xLeft, c.zNear), (c.xRight, c.zNear), (c.xRight, c.zFar), (c.xLeft, c.zFar)],
                        regionPx: imageBox(c, gravity: gravity, k: k, width: width, height: height),
                        confidence: confidence(c.widthM))
        }
    }

    /// Skipped without evidence; else the observations that have an image region, as flat detections.
    static func sourceResult(_ observations: [Observation]?, tCapture: Double? = nil) -> SourceResult {
        guard let observations else { return SourceResult(status: .skipped) }
        let dets = observations.compactMap { o in
            o.regionPx.map { SpatialDetection(cls: o.kind, conf: o.confidence, box: $0, tag: source,
                                              meta: GeoMeta(heightChangeM: o.heightChangeM, footprintM: o.footprintM)) }
        }
        return SourceResult(status: .ran, detections: dets, tCapture: tCapture)
    }

    /// One live frame: ARKit sceneDepth rotated to canonical, K_depth = (depth width / sensor width) K_canonical.
    static func run(_ frame: CameraFrame) -> (SourceResult, [Observation]?) {
        guard frame.tracking != "not_available", let map = canonicalDepth(frame) else { return (SourceResult(status: .skipped), nil) }
        let k = frame.canonicalIntrinsics, s = Double(map.height) / Double(frame.sensorWidth)
        let obs = observe(map, kDepth: [s * k.fx, s * k.fy, s * k.cx, s * k.cy], gravity: frame.gravity,
                          k: [k.fx, k.fy, k.cx, k.cy], width: Double(frame.canonicalWidth),
                          height: Double(frame.canonicalHeight))
        return (sourceResult(obs), obs)
    }

    /// Depth (Float32 metres) and confidence (UInt8) of the sensor orientation, rotated to canonical.
    static func canonicalDepth(_ frame: CameraFrame) -> DepthHazards.DepthMap? {
        guard let d = frame.depth, let c = frame.depthConfidence else { return nil }
        CVPixelBufferLockBaseAddress(d, .readOnly)
        CVPixelBufferLockBaseAddress(c, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(d, .readOnly)
            CVPixelBufferUnlockBaseAddress(c, .readOnly)
        }
        let sw = CVPixelBufferGetWidth(d), sh = CVPixelBufferGetHeight(d)
        guard CVPixelBufferGetWidth(c) == sw, CVPixelBufferGetHeight(c) == sh,
              let dBase = CVPixelBufferGetBaseAddress(d), let cBase = CVPixelBufferGetBaseAddress(c) else { return nil }
        let dRow = CVPixelBufferGetBytesPerRow(d), cRow = CVPixelBufferGetBytesPerRow(c)
        return rotated(sensorWidth: sw, sensorHeight: sh,
                       depth: { x, y in Double((dBase + y * dRow).assumingMemoryBound(to: Float32.self)[x]) },
                       confidence: { x, y in (cBase + y * cRow).assumingMemoryBound(to: UInt8.self)[x] })
    }

    /// The sensor map rotated 90 degrees clockwise like the RGB image (cv2.ROTATE_90_CLOCKWISE in replay.py):
    /// canonical (u, v) = sensor (x = v, y = sensorHeight - 1 - u); canonical size sensorHeight x sensorWidth.
    static func rotated(sensorWidth sw: Int, sensorHeight sh: Int, depth: (Int, Int) -> Double,
                        confidence: (Int, Int) -> UInt8) -> DepthHazards.DepthMap {
        var map = DepthHazards.DepthMap(width: sh, height: sw, depth: [Double](repeating: 0, count: sw * sh),
                                        confidence: [UInt8](repeating: 0, count: sw * sh))
        for y in 0..<sh {
            for x in 0..<sw {
                let i = x * sh + (sh - 1 - y)
                map.depth[i] = depth(x, y)
                map.confidence[i] = confidence(x, y)
            }
        }
        return map
    }
}
