import CoreMotion
import simd

/// One CoreMotion device-motion sample, in CoreMotion's device axes (x right, y to the top, z out of the screen).
/// `timestamp` is seconds of system uptime, the same clock as ARFrame.timestamp.
struct MotionSample {
    let timestamp: TimeInterval
    let gravity: SIMD3<Double>           // g
    let attitude: simd_quatd             // reference frame: x arbitrary, z vertical
    let rotationRate: SIMD3<Double>      // rad/s
    let userAcceleration: SIMD3<Double>  // g
}

/// Device motion at 100 Hz on its own queue, independent of the camera.
final class MotionSource {
    private let manager = CMMotionManager()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInitiated
        return q
    }()
    var onSample: ((MotionSample) -> Void)?
    var isAvailable: Bool { manager.isDeviceMotionAvailable }

    func start(rateHz: Double = 100) {
        guard manager.isDeviceMotionAvailable, !manager.isDeviceMotionActive else { return }
        manager.deviceMotionUpdateInterval = 1 / rateHz
        manager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) { [weak self] motion, _ in
            guard let m = motion else { return }
            let q = m.attitude.quaternion
            self?.onSample?(MotionSample(
                timestamp: m.timestamp,
                gravity: SIMD3(m.gravity.x, m.gravity.y, m.gravity.z),
                attitude: simd_quatd(ix: q.x, iy: q.y, iz: q.z, r: q.w),
                rotationRate: SIMD3(m.rotationRate.x, m.rotationRate.y, m.rotationRate.z),
                userAcceleration: SIMD3(m.userAcceleration.x, m.userAcceleration.y, m.userAcceleration.z)))
        }
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
    }
}
