import CoreVideo
import QuartzCore
import simd
import XCTest
@testable import PedAssist

/// Writes a complete session from synthetic frames: frame i is a flat grey image of level 20 + 3 i, so a reader can
/// check that decoded video frame k belongs to the frames.csv row with video_index k. With
/// TEST_RUNNER_PEDASSIST_RECORDING_OUT=<folder> the session is copied there for deployment/ios/recording.py.
final class SessionRecorderTests: XCTestCase {
    private func grey(_ level: UInt8, width: Int, height: Int, format: OSType = kCVPixelFormatType_32BGRA) -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
        CVPixelBufferCreate(nil, width, height, format, attrs, &buffer)
        CVPixelBufferLockBaseAddress(buffer!, [])
        memset(CVPixelBufferGetBaseAddress(buffer!), Int32(level), CVPixelBufferGetDataSize(buffer!))
        CVPixelBufferUnlockBaseAddress(buffer!, [])
        return buffer!
    }

    private func depthMap() -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, 256, 192, kCVPixelFormatType_DepthFloat32, nil, &buffer)
        CVPixelBufferLockBaseAddress(buffer!, [])
        let p = CVPixelBufferGetBaseAddress(buffer!)!
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer!)
        for y in 0..<192 {
            let row = (p + y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in 0..<256 { row[x] = 1.5 }   // 1500 mm everywhere
        }
        CVPixelBufferUnlockBaseAddress(buffer!, [])
        return buffer!
    }

    func testWritesReadableSession() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("session_test_\(UUID().uuidString)")
        let info = SessionInfo(recorder: "test", deviceModel: "simulator", osVersion: "test", startWallClock: "test",
                               framesPerSecond: 30, depthEnabled: true, mount: "test", cameraHeightCm: 140, notes: "synthetic")
        let recorder = try SessionRecorder(folder: folder, info: info)
        let t0 = 1000.0, n = 60
        let depth = depthMap()
        for i in 0..<n {
            let t = t0 + Double(i) / 30
            for k in 0..<3 {   // motion at 90 Hz, portrait upright
                recorder.append(motion: MotionSample(timestamp: t + Double(k) / 90, gravity: SIMD3(0, -1, 0),
                                                     attitude: simd_quatd(ix: 0, iy: 0, iz: 0, r: 1),
                                                     rotationRate: .zero, userAcceleration: .zero))
            }
            let frame = CameraFrame(id: UInt64(i + 1), timestamp: t, pixelBuffer: grey(UInt8(20 + 3 * i), width: 640, height: 480),
                                    sensorWidth: 640, sensorHeight: 480,
                                    sensorIntrinsics: CameraIntrinsics(fx: 500, fy: 500, cx: 320, cy: 240),
                                    cameraTransform: simd_float4x4(columns: (SIMD4(0, -1, 0, 0), SIMD4(1, 0, 0, 0),
                                                                             SIMD4(0, 0, 1, 0), SIMD4(0, 1.4, 0, 1))),
                                    tracking: "normal", gravity: SIMD3(0, 1, 0), exposureDuration: 0.01,
                                    depth: i % 2 == 0 ? depth : nil, depthConfidence: i % 2 == 0 ? grey(2, width: 256, height: 192, format: kCVPixelFormatType_OneComponent8) : nil)
            recorder.append(frame: frame)
            Thread.sleep(forTimeInterval: 1.0 / 30)   // real-time pacing, as from the camera
        }
        let done = expectation(description: "finished")
        var final: SessionInfo?
        recorder.finish(stopUptime: t0 + 2, extraCounts: ["frames_missed_by_arkit": 0]) { final = $0; done.fulfill() }
        wait(for: [done], timeout: 20)
        let result = try XCTUnwrap(final)
        print("RECORDER status \(result.status) counts \(result.counts)")
        XCTAssertEqual(result.status, "complete")
        XCTAssertEqual(result.counts["frames_received"], UInt64(n))
        XCTAssertEqual((result.counts["frames_written"] ?? 0) + (result.counts["frames_dropped"] ?? 0), UInt64(n))
        XCTAssertEqual(result.counts["motion_samples"], UInt64(3 * n))
        XCTAssertEqual(result.counts["depth_written"], UInt64(n / 2))
        let rows = try String(contentsOf: folder.appendingPathComponent("frames.csv"), encoding: .utf8).split(separator: "\n")
        XCTAssertEqual(rows.count, n + 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.appendingPathComponent("depth/1.png").path))
        if let out = ProcessInfo.processInfo.environment["PEDASSIST_RECORDING_OUT"] {
            let dest = URL(fileURLWithPath: out).appendingPathComponent("synthetic_session")
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.copyItem(at: folder, to: dest)
        }
        try FileManager.default.removeItem(at: folder)
    }

    /// Floods a recorder with `n` frames as fast as the CPU allows; returns the peak growth of the process footprint,
    /// the time finish() takes and the final counts.
    private func flood(depthOn: Bool, n: Int = 600) throws -> (growthMB: Double, afterMB: Double, finishS: Double,
                                                                counts: [String: UInt64]) {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("backlog_\(UUID().uuidString)")
        let info = SessionInfo(recorder: "test", deviceModel: "simulator", osVersion: "test", startWallClock: "test",
                               framesPerSecond: 30, depthEnabled: depthOn, mount: "test", cameraHeightCm: nil, notes: "")
        let recorder = try SessionRecorder(folder: folder, info: info)
        let depth = depthMap(), conf = grey(2, width: 256, height: 192, format: kCVPixelFormatType_OneComponent8)
        let image = grey(100, width: 64, height: 48)
        let before = DeviceDiagnostics.footprintMB
        var peak = before
        for i in 0..<n {
            recorder.append(frame: CameraFrame(id: UInt64(i + 1), timestamp: 2000 + Double(i) / 30, pixelBuffer: image,
                                               sensorWidth: 64, sensorHeight: 48,
                                               sensorIntrinsics: CameraIntrinsics(fx: 50, fy: 50, cx: 32, cy: 24),
                                               cameraTransform: matrix_identity_float4x4, tracking: "normal",
                                               gravity: SIMD3(0, 1, 0), exposureDuration: 0.01,
                                               depth: depthOn ? depth : nil, depthConfidence: depthOn ? conf : nil))
            if i % 10 == 0 { peak = max(peak, DeviceDiagnostics.footprintMB) }
        }
        let start = CACurrentMediaTime()
        let done = expectation(description: "finished")
        var final: SessionInfo?
        recorder.finish(stopUptime: 2100, extraCounts: [:]) { final = $0; done.fulfill() }
        wait(for: [done], timeout: 60)
        let finishS = CACurrentMediaTime() - start
        let after = DeviceDiagnostics.footprintMB - before
        try FileManager.default.removeItem(at: folder)
        return (peak - before, after, finishS, try XCTUnwrap(final).counts)
    }

    /// Memory of the depth path, from floods without and with depth (the video encoder's start-up memory is common
    /// to both), and a second depth flood: memory that is reused does not grow again, a leak would. Every depth map
    /// must be written or counted as dropped. Simulator storage keeps up, so the queue does not fill the way the
    /// phone's storage stalls make it; the recorder logs depth_queue_peak and finish_drain_ms in session.json for that.
    func testDepthQueueMemoryAndDrain() throws {
        let video = try flood(depthOn: false)
        let first = try flood(depthOn: true)
        let second = try flood(depthOn: true)
        let c = second.counts
        print(String(format: "BACKLOG video only +%.1f MB; depth flood 1 +%.1f MB (after finish +%.1f), depth flood 2 +%.1f MB "
                     + "(after +%.1f); queue peak %llu, written %llu, dropped %llu, finish %.2f s", video.growthMB,
                     first.growthMB, first.afterMB, second.growthMB, second.afterMB, c["depth_queue_peak"] ?? 0,
                     c["depth_written"] ?? 0, c["depth_dropped"] ?? 0, second.finishS))
        XCTAssertEqual((c["depth_written"] ?? 0) + (c["depth_dropped"] ?? 0), 600)
        XCTAssertLessThanOrEqual(c["depth_queue_peak"] ?? 0, 60)
        XCTAssertLessThan(second.growthMB, 20)    // no growth per recorded depth map
        XCTAssertLessThan(second.finishS, 10)
    }
}
