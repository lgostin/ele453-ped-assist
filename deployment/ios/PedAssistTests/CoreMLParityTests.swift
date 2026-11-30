import CoreImage
import CoreML
import ImageIO
import XCTest
@testable import PedAssist

/// The app's own pipeline (Core Image letterbox, Core ML, decoding, mapping back) against the PyTorch reference
/// that verify_coreml.py saved. Runs on the simulator only when the exports are given:
///   TEST_RUNNER_PEDASSIST_EXPORTS=<repo>/artifacts/exports/coreml xcodebuild test ...
/// Tolerances are looser than verify_coreml.py's, because the resize differs (Core Image instead of OpenCV).
final class CoreMLParityTests: XCTestCase {
    private let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

    private func setUp(_ id: String) throws -> (MLModel, [[String: Any]]) {
        guard let path = ProcessInfo.processInfo.environment["PEDASSIST_EXPORTS"] else {
            throw XCTSkip("TEST_RUNNER_PEDASSIST_EXPORTS not set")
        }
        let dir = URL(fileURLWithPath: path)
        guard let data = try? Data(contentsOf: dir.appendingPathComponent("verify_\(id).json")) else {
            throw XCTSkip("run verify_coreml.py \(id) first")
        }
        let report = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let compiled = try MLModel.compileModel(at: dir.appendingPathComponent("\(id).mlpackage"))
        return (try MLModel(contentsOf: compiled, configuration: config), try XCTUnwrap(report["per_image"] as? [[String: Any]]))
    }

    private func image(_ row: [String: Any]) throws -> (CIImage, Int, Int) {
        let path = try XCTUnwrap(row["image"] as? String)
        let size = try XCTUnwrap(row["size"] as? [Int])
        return (try XCTUnwrap(CIImage(contentsOf: URL(fileURLWithPath: path))), size[0], size[1])
    }

    func testDetectionFixtureMatchesPyTorch() throws {
        let (model, rows) = try setUp("fixture_coco_yolov8n_640")
        let info = try XCTUnwrap(ModelCatalog.embeddedInfo(model))
        let detector = try YOLODetector(model: model, classes: info.classes, conf: 0.25, iou: 0.7, context: context)
        var ious: [Double] = [], dconf: [Double] = []
        for row in rows {
            let (img, w, h) = try image(row)
            guard case .detections(let dets) = try detector.run(img, width: w, height: h).0 else { return XCTFail() }
            var refs = try XCTUnwrap(row["torch_square"] as? [[Double]])
            for d in dets {
                // Best same-class reference box by IoU
                let scored = refs.enumerated().filter { Int($0.element[4]) == d.classIndex }.map { ($0.offset, iou(d.box, $0.element)) }
                guard let (k, v) = scored.max(by: { $0.1 < $1.1 }), v >= 0.5 else {
                    XCTAssertLessThan(abs(Double(d.conf) - 0.25), 0.05, "unmatched app box \(d.cls) \(d.conf) is not near the threshold")
                    continue
                }
                ious.append(v)
                dconf.append(abs(Double(d.conf) - refs[k][5]))
                refs.remove(at: k)
            }
            for r in refs { XCTAssertLessThan(abs(r[5] - 0.25), 0.05, "reference box \(r) missed by the app") }
        }
        print("PARITY detect: matched \(ious.count), mean IoU \(ious.reduce(0, +) / Double(max(ious.count, 1))), "
              + "min IoU \(ious.min() ?? 0), max |dconf| \(dconf.max() ?? 0)")
        XCTAssertGreaterThan(ious.count, 0)
        XCTAssertGreaterThanOrEqual(ious.min() ?? 0, 0.9)
        XCTAssertLessThanOrEqual(dconf.max() ?? 1, 0.05)
    }

    func testSegmentationFixtureMatchesPyTorch() throws {
        let (model, rows) = try setUp("fixture_lraspp_person_512")
        let segmenter = try CrosswalkSegmenter(model: model, context: context)
        for row in rows {
            let (img, w, h) = try image(row)
            guard case .segmentation(let m) = try segmenter.run(img, width: w, height: h).0 else { return XCTFail() }
            // Reference crosswalk probability x 255; compare only where the reference is confident (|p - 0.5| > 0.05)
            let ref = try grayPixels(try XCTUnwrap(row["prob_png"] as? String))
            XCTAssertEqual(ref.count, m.mask.count, "mask size differs from the reference")
            let confident = zip(ref, m.mask).filter { abs(Double($0.0) - 127.5) > 12.75 }
            let agree = confident.filter { ($0.0 > 127) == ($0.1 == 1) }.count
            let agreement = Double(agree) / Double(max(confident.count, 1))
            print("PARITY segment \((row["image"] as? String ?? "").split(separator: "/").last ?? ""): "
                  + "confident pixels \(confident.count) of \(ref.count), agreement \(agreement), app fraction \(m.crosswalkFraction)")
            XCTAssertGreaterThan(confident.count, ref.count / 2)
            XCTAssertGreaterThanOrEqual(agreement, 0.99)
        }
    }

    private func iou(_ a: CGRect, _ r: [Double]) -> Double {
        let b = CGRect(x: r[0], y: r[1], width: r[2] - r[0], height: r[3] - r[1])
        let i = a.intersection(b)
        guard !i.isNull else { return 0 }
        let inter = Double(i.width * i.height)
        return inter / (Double(a.width * a.height + b.width * b.height) - inter)
    }

    private func grayPixels(_ path: String) throws -> [UInt8] {
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil))
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        var out = [UInt8](repeating: 0, count: img.width * img.height)
        let ctx = CGContext(data: &out, width: img.width, height: img.height, bitsPerComponent: 8, bytesPerRow: img.width,
                            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
        return out
    }
}
