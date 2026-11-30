import CoreVideo
import simd
import XCTest
@testable import PedAssist

/// The live bridge's conventions (models/hazards/perception/recording.py): yaw increases when the phone turns right,
/// position is (x, -z) of ARKit's world, and turning right moves the image left by about f times the angle.
final class Model3LiveTests: XCTestCase {
    /// Portrait, upright, looking along ARKit's -z, turned right by `alpha` (a rotation of -alpha about world y).
    private func frame(id: UInt64, alpha: Float, position: SIMD3<Float> = SIMD3(0, 1.4, 0)) -> CameraFrame {
        var t = simd_float4x4(columns: (SIMD4(0, -1, 0, 0), SIMD4(1, 0, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(0, 0, 0, 1)))
        t = simd_float4x4(simd_quatf(angle: -alpha, axis: SIMD3(0, 1, 0))) * t
        t.columns.3 = SIMD4(position, 1)
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, 4, 3, kCVPixelFormatType_32BGRA, nil, &buffer)
        return CameraFrame(id: id, timestamp: Double(id) / 30, pixelBuffer: buffer!, sensorWidth: 1920, sensorHeight: 1440,
                           sensorIntrinsics: CameraIntrinsics(fx: 1400, fy: 1400, cx: 960, cy: 720), cameraTransform: t,
                           tracking: "normal", gravity: FrameGeometry.gravityCanonical(cameraTransform: t),
                           exposureDuration: 0.01, depth: nil, depthConfidence: nil)
    }

    func testTurningRightMovesTheImageLeft() {
        let k = CameraIntrinsics(fx: 1400, fy: 1400, cx: 720, cy: 960)
        let r0 = Model3Live.canonicalRotation(frame(id: 1, alpha: 0).cameraTransform)
        let r1 = Model3Live.canonicalRotation(frame(id: 2, alpha: 0.01).cameraTransform)
        let (dx, dy) = Model3Live.imageShift(from: r0, to: r1, k)
        XCTAssertEqual(dx, -1400 * tan(0.01), accuracy: 1e-3)  // the scene moves left by f tan(alpha)
        XCTAssertEqual(dy, 0, accuracy: 1e-6)
        let live = Model3Live(sources: ["a": "3a"])
        _ = live.process(frame(id: 1, alpha: 0), outputs: ["a": .detections([])])
        let out = live.process(frame(id: 2, alpha: 0.01), outputs: [:]).0
        XCTAssertEqual(out.walking.state, "unknown")          // VIO present but the user has not walked yet
        XCTAssertEqual(out.horizon.source, "imu")
        XCTAssertEqual(out.horizon.y, 960, accuracy: 1)      // upright and level: the horizon through the centre
    }

    func testYawIncreasesToTheRightAndWalkingIsFromPosition() {
        let live = Model3Live(sources: ["a": "3a"])
        var last: Model3Output?
        // Walk 1.5 m/s straight ahead (ARKit -z) for 1.2 s while the phone points 20 degrees to the right
        for i in 0..<36 {
            let z = -Float(i) * 0.05
            last = live.process(frame(id: UInt64(i), alpha: 20 * .pi / 180, position: SIMD3(0, 1.4, z)),
                                outputs: ["a": .detections([])]).0
        }
        let out = try! XCTUnwrap(last)
        XCTAssertEqual(out.walking.state, "walking")
        // Walking direction relative to the camera: 20 degrees to the left of where the phone points
        XCTAssertEqual(out.walking.psiDeg, -20, accuracy: 0.5)
    }
}
