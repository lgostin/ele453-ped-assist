import Foundation
import simd

/// Text formats of a recording session (read by deployment/ios/recording.py). Version 1.
enum RecordingFormat {
    static let version = 1

    static let framesHeader = ["frame_id", "timestamp", "video_index", "status", "sensor_width", "sensor_height",
                               "fx", "fy", "cx", "cy"]
        + (0..<4).flatMap { r in (0..<4).map { c in "T\(r)\(c)" } }
        + ["tracking", "gravity_x", "gravity_y", "gravity_z", "exposure_s", "depth"]

    static let motionHeader = ["timestamp", "gravity_x", "gravity_y", "gravity_z", "quat_w", "quat_x", "quat_y",
                               "quat_z", "rot_x", "rot_y", "rot_z", "acc_x", "acc_y", "acc_z"]

    /// One frames.csv row. `videoIndex` is the frame's position in video.mov, or -1 when it was not written,
    /// so decoded video frame i always belongs to the row with video_index i.
    static func frameRow(_ f: CameraFrame, videoIndex: Int, status: String, depth: String) -> String {
        let k = f.sensorIntrinsics
        // Camera-to-world transform written row by row (simd matrices are stored column by column)
        let t = f.cameraTransform
        let rows = (0..<4).flatMap { r in (0..<4).map { c in Double(t[c][r]) } }
        var fields = [String(f.id), fmt(f.timestamp), String(videoIndex), status, String(f.sensorWidth),
                      String(f.sensorHeight), fmt(k.fx), fmt(k.fy), fmt(k.cx), fmt(k.cy)]
        fields += rows.map(fmt)
        fields += [f.tracking, fmt(f.gravity.x), fmt(f.gravity.y), fmt(f.gravity.z), fmt(f.exposureDuration), depth]
        return fields.joined(separator: ",")
    }

    static func motionRow(_ m: MotionSample) -> String {
        let q = m.attitude
        let values = [m.timestamp, m.gravity.x, m.gravity.y, m.gravity.z, q.real, q.imag.x, q.imag.y, q.imag.z,
                      m.rotationRate.x, m.rotationRate.y, m.rotationRate.z, m.userAcceleration.x,
                      m.userAcceleration.y, m.userAcceleration.z]
        return values.map(fmt).joined(separator: ",")
    }

    static func fmt(_ v: Double) -> String {
        v.isFinite ? String(format: "%.6f", v) : "nan"
    }
}

/// session.json: written when recording starts (status "recording") and rewritten when it stops.
struct SessionInfo: Codable {
    var formatVersion = RecordingFormat.version
    var recorder: String
    var deviceModel: String
    var osVersion: String
    var startWallClock: String          // ISO 8601, for bookkeeping only; all data use the uptime clock
    var startUptime: TimeInterval?      // timestamp of the first written frame
    var stopUptime: TimeInterval?
    var sensorWidth: Int?
    var sensorHeight: Int?
    var framesPerSecond: Int?
    var videoFormat: String?            // the ARKit format in use, e.g. 1920x1440@30
    var availableVideoFormats: [String] = []
    var depthEnabled: Bool
    var videoCodec = "hevc"
    var conventions = [
        "video": "video.mov holds sensor images (landscape, not rotated); canonical image = rotate 90 degrees clockwise",
        "intrinsics": "fx fy cx cy in sensor-image pixels; canonical: fx'=fy fy'=fx cx'=sensor_height-cy cy'=cx",
        "transform": "T00..T33 = ARKit camera-to-world, row-major; world y up, metres; ARKit camera axes x right y up z back",
        "gravity": "frames.csv gravity = unit vector in canonical OpenCV camera axes (x right, y down, z forward)",
        "motion": "motion.csv = CMDeviceMotion in device axes (x right, y top, z out of screen); same uptime clock",
        "depth": "depth/<frame_id>.png uint16 millimetres (0 = invalid), confidence/<frame_id>.png 0/1/2; sensor orientation",
    ]
    var mount: String
    var cameraHeightCm: Double?
    var notes: String
    var status = "recording"            // recording | complete | failed: <reason>
    var counts: [String: UInt64] = [:]
}
