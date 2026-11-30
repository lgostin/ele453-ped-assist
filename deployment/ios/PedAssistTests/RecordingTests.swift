import CoreVideo
import ImageIO
import simd
import XCTest
@testable import PedAssist

final class RecordingTests: XCTestCase {
    private func frame(id: UInt64 = 7) -> CameraFrame {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, 4, 3, kCVPixelFormatType_32BGRA, nil, &buffer)
        var t = matrix_identity_float4x4
        t.columns.3 = SIMD4(1.5, 1.4, -2.0, 1)   // translation: the last column of a simd matrix
        return CameraFrame(id: id, timestamp: 1234.5678901, pixelBuffer: buffer!, sensorWidth: 1920, sensorHeight: 1440,
                           sensorIntrinsics: CameraIntrinsics(fx: 1500, fy: 1500, cx: 960, cy: 720), cameraTransform: t,
                           tracking: "normal", gravity: SIMD3(0, 1, 0), exposureDuration: 0.01, depth: nil, depthConfidence: nil)
    }

    private func fields(_ row: String) -> [String: String] {
        Dictionary(uniqueKeysWithValues: zip(RecordingFormat.framesHeader, row.split(separator: ",").map(String.init)))
    }

    func testFrameRowMatchesHeader() {
        let row = RecordingFormat.frameRow(frame(), videoIndex: 3, status: "written", depth: "none")
        XCTAssertEqual(row.split(separator: ",").count, RecordingFormat.framesHeader.count)
        let f = fields(row)
        XCTAssertEqual(f["frame_id"], "7")
        XCTAssertEqual(f["timestamp"], "1234.567890")
        XCTAssertEqual(f["video_index"], "3")
        XCTAssertEqual(f["cx"], "960.000000")
        // Row-major: T03, T13, T23 hold the translation
        XCTAssertEqual([f["T03"], f["T13"], f["T23"], f["T33"]], ["1.500000", "1.400000", "-2.000000", "1.000000"])
        XCTAssertEqual(f["gravity_y"], "1.000000")
    }

    func testDroppedFrameHasNoVideoIndex() {
        let f = fields(RecordingFormat.frameRow(frame(), videoIndex: -1, status: "dropped_encoder_busy", depth: "none"))
        XCTAssertEqual(f["video_index"], "-1")
        XCTAssertEqual(f["status"], "dropped_encoder_busy")
    }

    func testMotionRowQuaternionOrder() {
        let m = MotionSample(timestamp: 10, gravity: SIMD3(0, -1, 0), attitude: simd_quatd(ix: 0.1, iy: 0.2, iz: 0.3, r: 0.9),
                             rotationRate: SIMD3(1, 2, 3), userAcceleration: SIMD3(4, 5, 6))
        let values = RecordingFormat.motionRow(m).split(separator: ",").map { Double($0)! }
        XCTAssertEqual(values.count, RecordingFormat.motionHeader.count)
        XCTAssertEqual(Array(values[4...7]), [0.9, 0.1, 0.2, 0.3])   // quat_w, quat_x, quat_y, quat_z
    }

    func testDepthPNGRoundTrip() throws {
        let values: [UInt16] = [0, 1, 255, 256, 1000, 4999, 65534, 300]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("depth_test.png")
        XCTAssertTrue(DepthPNG.write16(values, width: 4, height: 2, to: url))
        let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(image.bitsPerComponent, 16)
        let data = try XCTUnwrap(image.dataProvider?.data) as Data
        let readBack = data.withUnsafeBytes { raw in
            (0..<8).map { i in
                let bytes = raw.load(fromByteOffset: (i / 4) * image.bytesPerRow + (i % 4) * 2, as: UInt16.self)
                return image.bitmapInfo.contains(.byteOrder16Little) ? UInt16(littleEndian: bytes) : UInt16(bigEndian: bytes)
            }
        }
        XCTAssertEqual(readBack, values)
    }

    func testMailboxKeepsOnlyTheNewestFrame() {
        let box = FrameMailbox()
        XCTAssertTrue(box.put(frame(id: 1)))      // idle: start a worker
        XCTAssertFalse(box.put(frame(id: 2)))     // worker busy; frame 1 replaced
        XCTAssertFalse(box.put(frame(id: 3)))
        XCTAssertEqual(box.skippedCount, 2)
        XCTAssertEqual(box.take()?.id, 3)
        XCTAssertNil(box.take())                  // the worker stops ...
        XCTAssertTrue(box.put(frame(id: 4)))      // ... and the next frame starts a new one
    }

    func testCatalogParsesAndChecksModels() throws {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "ModelCatalog", withExtension: "json"))
        let specs = try ModelCatalog.load(from: Data(contentsOf: url))
        let e7 = try XCTUnwrap(specs.first { $0.id == "model3a_e7_960" })
        XCTAssertEqual([e7.imgsz], [960])
        XCTAssertEqual(e7.conf, 0.25)
        XCTAssertEqual(e7.iou, 0.7)
        XCTAssertEqual(specs.first { $0.id == "model3b_e3_epoch70" }?.iou, 0.5)
        XCTAssertNil(specs.first { $0.id == "fixture_coco_yolov8n_640" }?.classes)   // "from_checkpoint"
        let good = EmbeddedModelInfo(id: e7.id, task: "detect", imgsz: 960, input_wh: [960, 960], classes: e7.classes!, source_sha256: e7.sha256!)
        XCTAssertNil(ModelCatalog.check(good, against: e7))
        let wrongSum = EmbeddedModelInfo(id: e7.id, task: "detect", imgsz: 960, input_wh: [960, 960], classes: e7.classes!, source_sha256: "0")
        XCTAssertNotNil(ModelCatalog.check(wrongSum, against: e7))
        XCTAssertNotNil(ModelCatalog.check(nil, against: e7))
        let rect = try XCTUnwrap(specs.first { $0.id == "model3a_e7_736x960" })
        XCTAssertEqual(rect.inputWH, [736, 960])
        let square = EmbeddedModelInfo(id: rect.id, task: "detect", imgsz: 960, input_wh: [960, 960], classes: e7.classes!,
                                       source_sha256: e7.sha256!)
        XCTAssertNotNil(ModelCatalog.check(square, against: rect))   // a square export under the rectangular id
    }
}
