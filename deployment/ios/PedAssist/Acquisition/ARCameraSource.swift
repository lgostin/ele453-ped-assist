import ARKit
import AVFoundation

/// The app's only camera session: ARKit world tracking on the rear wide camera. Frames arrive on `queue`
/// and are handed to `onFrame`, which must return quickly (it never runs inference itself).
final class ARCameraSource: NSObject, ARSessionDelegate {
    let session = ARSession()
    let queue = DispatchQueue(label: "camera", qos: .userInitiated)
    var onFrame: ((CameraFrame) -> Void)?
    var onStatus: ((String) -> Void)?

    // Counters, touched only on `queue`
    private(set) var framesReceived: UInt64 = 0
    private(set) var framesMissedByARKit: UInt64 = 0   // inferred from timestamp gaps
    private(set) var nonMonotonicTimestamps: UInt64 = 0
    private var lastTimestamp: TimeInterval?
    private(set) var videoFormat: ARConfiguration.VideoFormat?
    private(set) var depthEnabled = false
    private var depthWanted = true

    static var isSupported: Bool { ARWorldTrackingConfiguration.isSupported }

    /// "1920x1440@30" style descriptions of the rear camera formats ARKit offers on this device.
    static var availableFormats: [String] {
        ARWorldTrackingConfiguration.supportedVideoFormats.filter { $0.captureDevicePosition == .back }.map(describe)
    }

    static func describe(_ f: ARConfiguration.VideoFormat) -> String {
        "\(Int(f.imageResolution.width))x\(Int(f.imageResolution.height))@\(f.framesPerSecond)"
    }

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = queue
    }

    /// Asks for camera access if needed, then runs the session. Reports problems through `onStatus`.
    func start() {
        guard Self.isSupported else {
            onStatus?("ARKit world tracking is not available on this device (simulator or unsupported hardware)")
            return
        }
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else {
                self.onStatus?("Camera access denied: enable it in Settings > PedAssist")
                return
            }
            // A pause is not a camera drop: restart the gap count
            self.queue.async { self.lastTimestamp = nil }
            self.session.run(self.makeConfiguration())
        }
    }

    func pause() {
        session.pause()
    }

    /// Turns LiDAR scene depth on or off without resetting tracking (benchmarks compare both).
    func setDepth(_ on: Bool) {
        depthWanted = on
        guard Self.isSupported else { return }
        session.run(makeConfiguration())
    }

    private func makeConfiguration() -> ARWorldTrackingConfiguration {
        let config = ARWorldTrackingConfiguration()
        // 30 fps, 4:3 and at most 1920 x 1440: the recording specification, and no lens-switching 4K formats
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats.filter {
            $0.captureDevicePosition == .back && $0.framesPerSecond == 30 && $0.imageResolution.width <= 1920
                && abs($0.imageResolution.width / $0.imageResolution.height - 4.0 / 3.0) < 0.01
        }
        if let best = formats.max(by: { $0.imageResolution.width < $1.imageResolution.width }) {
            config.videoFormat = best
        }
        config.isAutoFocusEnabled = true   // intrinsics are recorded per frame, so focus changes are accounted for
        if depthWanted && ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        }
        queue.async {
            self.videoFormat = config.videoFormat
            self.depthEnabled = config.frameSemantics.contains(.sceneDepth)
        }
        return config
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        framesReceived += 1
        if let last = lastTimestamp {
            let period = 1.0 / Double(videoFormat?.framesPerSecond ?? 30)
            let gap = frame.timestamp - last
            if gap <= 0 {
                nonMonotonicTimestamps += 1
            } else {
                // A gap of k periods means k - 1 frames that ARKit never delivered
                framesMissedByARKit += UInt64(max(0, (gap / period).rounded() - 1))
            }
        }
        lastTimestamp = frame.timestamp
        onFrame?(CameraFrame(id: framesReceived, arFrame: frame))
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        onStatus?("Camera session failed: \(error.localizedDescription)")
    }

    func sessionWasInterrupted(_ session: ARSession) {
        onStatus?("Camera interrupted")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        onStatus?("Camera resumed (tracking restarts)")
        lastTimestamp = nil
    }
}
