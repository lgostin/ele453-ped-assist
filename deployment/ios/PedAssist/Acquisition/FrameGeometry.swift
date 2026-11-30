import CoreGraphics
import simd

// Coordinate conventions (see deployment/ios/README.md, "Coordinates"):
// - Sensor image: ARFrame.capturedImage as delivered, landscape (e.g. 1920 x 1440), origin top-left, x right, y down.
// - Canonical image: the sensor image rotated 90° clockwise, i.e. upright when the phone is held in portrait.
//   Every detector, overlay and observation uses canonical pixels; boxes are xyxy in canonical original-frame pixels.
// - Camera axes follow OpenCV (x right, y down, z forward) in either image. ARKit's camera axes are x right,
//   y up, z backwards in the sensor image; CoreMotion's device axes are x right, y to the top, z out of the screen.
// The app's UI is locked to portrait, so the sensor-to-canonical rotation is fixed.
enum FrameGeometry {
    /// Canonical size of a sensor image: width and height swap.
    static func canonicalSize(sensorWidth: Int, sensorHeight: Int) -> (width: Int, height: Int) {
        (sensorHeight, sensorWidth)
    }

    /// Sensor pixel -> canonical pixel (continuous coordinates): x_c = H_s - y_s, y_c = x_s.
    static func canonicalPoint(_ p: CGPoint, sensorHeight: Int) -> CGPoint {
        CGPoint(x: CGFloat(sensorHeight) - p.y, y: p.x)
    }

    /// Intrinsics of the canonical image from those of the sensor image:
    /// f_x' = f_y, f_y' = f_x, c_x' = H_s - c_y, c_y' = c_x.
    static func canonicalIntrinsics(_ k: CameraIntrinsics, sensorHeight: Int) -> CameraIntrinsics {
        CameraIntrinsics(fx: k.fy, fy: k.fx, cx: Double(sensorHeight) - k.cy, cy: k.cx)
    }

    /// OpenCV camera axes of the sensor image -> those of the canonical image: (x, y, z) -> (-y, x, z).
    static func canonicalVector(fromSensor v: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(-v.y, v.x, v.z)
    }

    /// Unit gravity in canonical camera axes from ARKit's camera-to-world transform.
    /// ARKit's world frame has y up, so gravity is (0, -1, 0) there; in ARKit camera axes it is R^T (0, -1, 0),
    /// whose components are minus the y components of R's columns. Flipping y and z gives OpenCV sensor axes.
    static func gravityCanonical(cameraTransform t: simd_float4x4) -> SIMD3<Double> {
        let gARKit = SIMD3<Double>(-Double(t.columns.0.y), -Double(t.columns.1.y), -Double(t.columns.2.y))
        let gSensor = SIMD3<Double>(gARKit.x, -gARKit.y, -gARKit.z)
        return simd_normalize(canonicalVector(fromSensor: gSensor))
    }

    /// Unit gravity in canonical camera axes from CoreMotion's gravity (device axes, in g).
    /// The rear camera looks along -z_device, and canonical "down" is -y_device: (x, y, z) -> (x, -y, -z).
    static func gravityCanonical(deviceGravity g: SIMD3<Double>) -> SIMD3<Double> {
        simd_normalize(SIMD3(g.x, -g.y, -g.z))
    }

    /// Aspect-fill placement of a canonical image in a view: scale and offset such that
    /// view = offset + scale * image, the image covering the whole view (the preview crops, it never letterboxes).
    static func aspectFill(image: CGSize, view: CGSize) -> (scale: CGFloat, offset: CGPoint) {
        let s = max(view.width / image.width, view.height / image.height)
        return (s, CGPoint(x: (view.width - image.width * s) / 2, y: (view.height - image.height * s) / 2))
    }
}

/// Pinhole intrinsics in pixels of one image (focal lengths and principal point).
struct CameraIntrinsics: Equatable {
    var fx: Double
    var fy: Double
    var cx: Double
    var cy: Double

    /// ARKit's intrinsics matrix is column-major: column 0 = (fx, 0, 0), column 1 = (0, fy, 0), column 2 = (cx, cy, 1).
    init(_ k: simd_float3x3) {
        self.init(fx: Double(k.columns.0.x), fy: Double(k.columns.1.y), cx: Double(k.columns.2.x), cy: Double(k.columns.2.y))
    }

    init(fx: Double, fy: Double, cx: Double, cy: Double) {
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
    }
}
