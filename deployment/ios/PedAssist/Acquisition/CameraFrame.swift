import ARKit
import CoreImage

/// One camera frame with its synchronised metadata, built from an ARFrame without keeping the ARFrame itself
/// (ARKit stalls when frames are retained). Only the pixel buffers are kept, and only by bounded consumers:
/// the preview (1), the inference mailbox (1 waiting + 1 running) and the video encoder.
struct CameraFrame {
    let id: UInt64                  // monotonic, assigned on arrival, never reused within an app run
    let timestamp: TimeInterval     // ARFrame.timestamp: seconds of system uptime, the clock CoreMotion also uses
    let pixelBuffer: CVPixelBuffer  // sensor image (landscape, YCbCr 4:2:0)
    let sensorWidth: Int
    let sensorHeight: Int
    let sensorIntrinsics: CameraIntrinsics
    let cameraTransform: simd_float4x4   // ARKit camera-to-world, world y up (gravity aligned), metres
    let tracking: String                 // "normal", "limited:<reason>" or "not_available"
    let gravity: SIMD3<Double>           // unit gravity in canonical OpenCV camera axes
    let exposureDuration: TimeInterval
    let depth: CVPixelBuffer?            // ARFrame.sceneDepth (LiDAR only), Float32 metres, sensor orientation
    let depthConfidence: CVPixelBuffer?  // 0 low, 1 medium, 2 high

    var canonicalWidth: Int { sensorHeight }
    var canonicalHeight: Int { sensorWidth }
    var canonicalIntrinsics: CameraIntrinsics {
        FrameGeometry.canonicalIntrinsics(sensorIntrinsics, sensorHeight: sensorHeight)
    }

    /// The canonical (upright portrait) image. `.right` rotates the sensor image 90° clockwise for display.
    func canonicalImage() -> CIImage {
        CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
    }
}

// In an extension, so the memberwise initialiser stays available (tests build frames without ARKit)
extension CameraFrame {
    init(id: UInt64, arFrame: ARFrame) {
        let camera = arFrame.camera
        self.id = id
        timestamp = arFrame.timestamp
        pixelBuffer = arFrame.capturedImage
        sensorWidth = CVPixelBufferGetWidth(arFrame.capturedImage)
        sensorHeight = CVPixelBufferGetHeight(arFrame.capturedImage)
        sensorIntrinsics = CameraIntrinsics(camera.intrinsics)
        cameraTransform = camera.transform
        tracking = Self.describe(camera.trackingState)
        gravity = FrameGeometry.gravityCanonical(cameraTransform: camera.transform)
        exposureDuration = camera.exposureDuration
        depth = arFrame.sceneDepth?.depthMap
        depthConfidence = arFrame.sceneDepth?.confidenceMap
    }

    static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal: return "normal"
        case .notAvailable: return "not_available"
        case .limited(let reason):
            switch reason {
            case .initializing: return "limited:initializing"
            case .excessiveMotion: return "limited:excessive_motion"
            case .insufficientFeatures: return "limited:insufficient_features"
            case .relocalizing: return "limited:relocalizing"
            @unknown default: return "limited:unknown"
            }
        }
    }
}
