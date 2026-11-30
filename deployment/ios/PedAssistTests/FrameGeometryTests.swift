import CoreImage
import simd
import XCTest
@testable import PedAssist

final class FrameGeometryTests: XCTestCase {
    // A 1920 x 1440 sensor image becomes a 1440 x 1920 canonical image
    let W = 1920, H = 1440

    func testCornersRotateClockwise() {
        let map = { (x: CGFloat, y: CGFloat) in FrameGeometry.canonicalPoint(CGPoint(x: x, y: y), sensorHeight: self.H) }
        XCTAssertEqual(map(0, 0), CGPoint(x: 1440, y: 0))            // sensor top-left -> canonical top-right
        XCTAssertEqual(map(1920, 0), CGPoint(x: 1440, y: 1920))      // sensor top-right -> canonical bottom-right
        XCTAssertEqual(map(0, 1440), CGPoint(x: 0, y: 0))            // sensor bottom-left -> canonical top-left
        XCTAssertEqual(map(1920, 1440), CGPoint(x: 0, y: 1920))
    }

    func testRotationMatchesCoreImageOrientation() {
        // A sensor image with one red pixel near its top-left corner: after `.right` it must sit near the top-right
        let size = CGSize(width: 40, height: 30)
        let red = CIImage(color: .red).cropped(to: CGRect(x: 2, y: 27, width: 1, height: 1))   // CI y-up: row 2 from top
        let image = red.composited(over: CIImage(color: .black).cropped(to: CGRect(origin: .zero, size: size)))
        let rotated = image.oriented(.right)
        XCTAssertEqual(rotated.extent.size, CGSize(width: 30, height: 40))
        let expected = FrameGeometry.canonicalPoint(CGPoint(x: 2.5, y: 2.5), sensorHeight: 30)   // pixel centre
        let pixel = TestImages.rgba(of: rotated)
        let (x, y) = (Int(expected.x), Int(expected.y))
        XCTAssertEqual(pixel(x, y).r, 255, "red pixel expected at canonical (\(x), \(y))")
    }

    func testIntrinsicsAgreeWithRotatedProjection() {
        let k = CameraIntrinsics(fx: 1500, fy: 1510, cx: 955, cy: 725)
        let kc = FrameGeometry.canonicalIntrinsics(k, sensorHeight: H)
        XCTAssertEqual(kc, CameraIntrinsics(fx: 1510, fy: 1500, cx: 1440 - 725, cy: 955))
        // Project a 3D point in the sensor camera, rotate the pixel; project the rotated point with K': same pixel
        let p = SIMD3<Double>(0.4, -0.3, 2.0)
        let sensorPixel = CGPoint(x: k.fx * p.x / p.z + k.cx, y: k.fy * p.y / p.z + k.cy)
        let rotated = FrameGeometry.canonicalPoint(sensorPixel, sensorHeight: H)
        let q = FrameGeometry.canonicalVector(fromSensor: p)
        XCTAssertEqual(rotated.x, kc.fx * q.x / q.z + kc.cx, accuracy: 1e-9)
        XCTAssertEqual(rotated.y, kc.fy * q.y / q.z + kc.cy, accuracy: 1e-9)
    }

    /// ARKit camera-to-world transform of a phone held upright in portrait, looking at the horizon (-z world).
    /// The sensor's x axis then points down, z backwards (+z world), and y = z × x = +x world.
    private func portraitTransform(pitchDown theta: Float = 0) -> simd_float4x4 {
        var t = simd_float4x4(columns: (SIMD4(0, -1, 0, 0), SIMD4(1, 0, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(0, 1.4, 0, 1)))
        // Looking down = rotating about world x by -theta
        let r = simd_float4x4(simd_quatf(angle: -theta, axis: SIMD3(1, 0, 0)))
        t = r * t
        return t
    }

    func testGravityFromARKitPortraitUpright() {
        let g = FrameGeometry.gravityCanonical(cameraTransform: portraitTransform())
        XCTAssertEqual(g.x, 0, accuracy: 1e-6)
        XCTAssertEqual(g.y, 1, accuracy: 1e-6)    // straight down in the image
        XCTAssertEqual(g.z, 0, accuracy: 1e-6)
    }

    func testGravityFromARKitPitchedDownAgreesWithCoreMotion() {
        let theta = 0.5
        let g = FrameGeometry.gravityCanonical(cameraTransform: portraitTransform(pitchDown: Float(theta)))
        XCTAssertEqual(g.y, cos(theta), accuracy: 1e-6)
        XCTAssertEqual(g.z, sin(theta), accuracy: 1e-6)   // part of gravity along the viewing direction
        // CoreMotion in the same pose: the screen tilts up, gravity (0, -cos, -sin) in device axes
        let m = FrameGeometry.gravityCanonical(deviceGravity: SIMD3(0, -cos(theta), -sin(theta)))
        XCTAssertEqual(simd_distance(g, m), 0, accuracy: 1e-6)
    }

    func testGravityFromCoreMotionFlatOnTable() {
        // Screen up, rear camera looking at the floor: gravity along the viewing direction
        let g = FrameGeometry.gravityCanonical(deviceGravity: SIMD3(0, 0, -1))
        XCTAssertEqual(g, SIMD3(0, 0, 1))
    }

    func testAspectFillCropsTheLongSide() {
        let fill = FrameGeometry.aspectFill(image: CGSize(width: 1440, height: 1920), view: CGSize(width: 393, height: 852))
        XCTAssertEqual(fill.scale, 852.0 / 1920.0, accuracy: 1e-9)
        XCTAssertEqual(fill.offset.y, 0, accuracy: 1e-9)
        XCTAssertEqual(fill.offset.x, (393 - 1440 * fill.scale) / 2, accuracy: 1e-9)   // negative: sides cropped
    }
}
