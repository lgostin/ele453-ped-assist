import Foundation
import simd

/// Feeds the live camera and the 3A / 3B detectors into Model3Perception, one call per frame the inference worker
/// processed. Conversions follow models/hazards/perception/recording.py: ARKit's world turned 180 degrees about x, so
/// yaw = atan2(forward.x, -forward.z) (increasing to the right) and position (x, -z); the pose is valid only while
/// tracking is normal, and absent (no gravity either) when tracking is not available.
/// Positions pass through PoseFilter (Phase 6C.1) first: discontinuities are integrated out, and within 1 s of one the
/// pose is degraded: its position is not used (walking direction from the device heading, the reference composition)
/// and, beyond the reference, the walking-direction sigma is raised to at least `degradedSigma`, so the heading
/// fallback is never presented as reliable. The ARKit pose in the frame (recording, diagnostics) is never changed.
/// The image motion between processed frames comes from ARKit's camera rotation (the gyroscope route the component
/// allows for image_shift): the image centre of the previous frame is projected into the current one. Rotation only;
/// translation is ignored, which is accurate for distant points.
final class Model3Live {
    private var component: Model3Perception?
    private var previousRotation: simd_double3x3?
    private var lastSize = (0, 0)
    private var poseFilter = PoseFilter()
    /// 25 degrees: the reference's sigma for "no direction sensor" (walking.py unknown_sd_deg)
    static let degradedSigma = 25.0 * .pi / 180

    struct PoseStatus {
        var degraded = false
        var rejections = 0
        var offsetM = 0.0                  // total position correction so far (metres)
    }
    /// Catalog model id -> Model 3 source ("3a" / "3b"); set once, before frames arrive.
    let sources: [String: String]

    init(sources: [String: String]) {
        self.sources = sources
    }

    func reset() {
        component = nil
        previousRotation = nil
        poseFilter = PoseFilter()
    }

    /// outputs: the models that ran on this frame (a model that did not run is "skipped", never an empty result);
    /// lidar: the LiDAR source on this frame, nil while LiDAR is off (then the source is absent, as in the reference).
    func process(_ frame: CameraFrame, outputs: [String: ModelOutput], lidar: SourceResult? = nil) -> (Model3Output, PoseStatus) {
        let W = frame.canonicalWidth, H = frame.canonicalHeight
        if component == nil || lastSize != (W, H) {
            component = Model3Perception(width: Double(W), height: Double(H))
            previousRotation = nil
            lastSize = (W, H)
        }
        var results: [(String, SourceResult)] = []
        // One model per source at a time: the output of whichever 3A / 3B model ran on this frame
        for source in ["3a", "3b"] {
            if case .detections(let dets)? = outputs.first(where: { sources[$0.key] == source })?.value {
                results.append((source, SourceResult(status: .ran, detections: dets.map {
                    SpatialDetection(cls: $0.cls, conf: Double($0.conf),
                                     box: Box(x1: Double($0.box.minX), y1: Double($0.box.minY),
                                              x2: Double($0.box.maxX), y2: Double($0.box.maxY)))
                })))
            } else {
                results.append((source, SourceResult(status: .skipped)))
            }
        }
        // Source order 3a, 3b, lidar, as model3_ios_eval.py builds it
        if let lidar { results.append((LidarSource.source, lidar)) }
        let k = frame.canonicalIntrinsics
        let available = frame.tracking != "not_available"
        let rotation = Self.canonicalRotation(frame.cameraTransform)
        var shift = (0.0, 0.0)
        if available, let prev = previousRotation { shift = Self.imageShift(from: prev, to: rotation, k) }
        previousRotation = available ? rotation : nil
        var pose: Pose?
        var status = PoseStatus()
        if available {
            let t = frame.cameraTransform
            let raw = (Double(t.columns.3.x), -Double(t.columns.3.z))
            let (corrected, _) = poseFilter.update(t: frame.timestamp, position: raw)
            status = PoseStatus(degraded: poseFilter.degraded(t: frame.timestamp), rejections: poseFilter.rejected,
                                offsetM: hypot(poseFilter.offset.0, poseFilter.offset.1))
            pose = Pose(yaw: Self.cameraYaw(t), position: corrected,
                        valid: frame.tracking == "normal" && !status.degraded)
        }
        let input = Model3Input(frameID: Int(frame.id), t: frame.timestamp, results: results, width: Double(W),
                                height: Double(H), intrinsics: [k.fx, k.fy, k.cx, k.cy],
                                gravity: available ? [frame.gravity.x, frame.gravity.y, frame.gravity.z] : nil,
                                pose: pose, imageShift: shift,
                                walkingSigmaFloor: status.degraded ? Self.degradedSigma : 0)
        return (component!.process(input), status)
    }

    /// ARKit camera yaw (radians, increasing to the right), as recording.py converts it: the world turned 180 degrees
    /// about x, yaw = atan2(forward.x, -forward.z). Also the signal interpreter's pan compensation input.
    static func cameraYaw(_ t: simd_float4x4) -> Double {
        let forward = -SIMD3(Double(t.columns.2.x), Double(t.columns.2.y), Double(t.columns.2.z))
        return atan2(forward.x, -forward.z)
    }

    /// Image motion of a distant point between two camera rotations: the previous frame's centre ray, in world
    /// coordinates, projected into the current camera (relative to the principal point).
    static func imageShift(from prev: simd_double3x3, to cur: simd_double3x3, _ k: CameraIntrinsics) -> (Double, Double) {
        let c = cur.transpose * (prev * SIMD3(0, 0, 1))
        return c.z > 0.1 ? (k.fx * c.x / c.z, k.fy * c.y / c.z) : (0, 0)
    }

    /// Canonical camera (OpenCV axes of the upright image) to ARKit world rotation: R_arkit * M with
    /// canonical (x, y, z) = ARKit camera (y, x, -z), i.e. M maps canonical axes into ARKit camera axes.
    static func canonicalRotation(_ t: simd_float4x4) -> simd_double3x3 {
        let r = simd_double3x3(SIMD3(Double(t.columns.0.x), Double(t.columns.0.y), Double(t.columns.0.z)),
                               SIMD3(Double(t.columns.1.x), Double(t.columns.1.y), Double(t.columns.1.z)),
                               SIMD3(Double(t.columns.2.x), Double(t.columns.2.y), Double(t.columns.2.z)))
        let m = simd_double3x3(SIMD3(0, 1, 0), SIMD3(1, 0, 0), SIMD3(0, 0, -1))   // columns: images of canonical x, y, z
        return r * m
    }
}
