import CoreImage
import XCTest
@testable import PedAssist

enum TestImages {
    /// Pixel reader for a CIImage rendered without colour management; (x, y) with y down from the top edge.
    static func rgba(of image: CIImage) -> (Int, Int) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8) {
        let w = Int(image.extent.width), h = Int(image.extent.height)
        var data = [UInt8](repeating: 0, count: w * h * 4)
        CIContext(options: [.workingColorSpace: NSNull()])
            .render(image, toBitmap: &data, rowBytes: w * 4, bounds: image.extent, format: .RGBA8, colorSpace: nil)
        return { x, y in
            let i = 4 * (y * w + x)
            return (data[i], data[i + 1], data[i + 2], data[i + 3])
        }
    }

    /// BGRA pixel buffer reader, (x, y) with y down.
    static func bgra(_ buffer: CVPixelBuffer) -> (Int, Int) -> (b: UInt8, g: UInt8, r: UInt8) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer), h = CVPixelBufferGetHeight(buffer)
        let bytes = Array(UnsafeBufferPointer(start: CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self),
                                              count: rowBytes * h))
        return { x, y in (bytes[y * rowBytes + 4 * x], bytes[y * rowBytes + 4 * x + 1], bytes[y * rowBytes + 4 * x + 2]) }
    }
}

final class LetterboxTests: XCTestCase {
    func testPortraitFrameIntoSquare() {
        let lb = Letterbox(sourceWidth: 1440, sourceHeight: 1920, inputWidth: 960, inputHeight: 960)
        XCTAssertEqual([lb.resizedWidth, lb.resizedHeight, lb.left, lb.top], [720, 960, 120, 0])
        XCTAssertEqual(lb.toSource(CGRect(x: 120, y: 0, width: 720, height: 960)), CGRect(x: 0, y: 0, width: 1440, height: 1920))
    }

    func testOddPaddingGoesBottomAndHalvesRoundToEven() {
        // 500 x 301 at 640: g = 1.28, height round(385.28) = 385, padding 255 -> top 127 (Ultralytics: round(127.5 - 0.1))
        let lb = Letterbox(sourceWidth: 500, sourceHeight: 301, inputWidth: 640, inputHeight: 640)
        XCTAssertEqual([lb.resizedWidth, lb.resizedHeight, lb.top], [640, 385, 127])
        // 1280 x 721 at 640: g = 0.5, height 360.5 rounds to even (Python round) -> 360
        XCTAssertEqual(Letterbox(sourceWidth: 1280, sourceHeight: 721, inputWidth: 640, inputHeight: 640).resizedHeight, 360)
    }

    func testRectangularInput() {
        let lb = Letterbox(sourceWidth: 1440, sourceHeight: 1920, inputWidth: 736, inputHeight: 960)
        XCTAssertEqual([lb.resizedWidth, lb.resizedHeight, lb.left, lb.top], [720, 960, 8, 0])
    }

    func testBoxesAreClippedToTheFrame() {
        let lb = Letterbox(sourceWidth: 1280, sourceHeight: 720, inputWidth: 640, inputHeight: 640)   // top = 140
        XCTAssertEqual(lb.toSource(CGRect(x: -10, y: 100, width: 700, height: 100)), CGRect(x: 0, y: 0, width: 1280, height: 120))
    }

    func testRenderPlacesImageAndPadding() {
        // Source 100 x 50: red top half, blue bottom half (Core Image is y-up, so red has the larger y)
        let red = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 25, width: 100, height: 25))
        let blue = CIImage(color: .blue).cropped(to: CGRect(x: 0, y: 0, width: 100, height: 25))
        let lb = Letterbox(sourceWidth: 100, sourceHeight: 50, inputWidth: 64, inputHeight: 64)   // 64 x 32, top 16
        let buffer = Letterbox.makeBuffer(width: 64, height: 64)!
        lb.render(red.composited(over: blue), into: buffer, pad: 114, smooth: false,
                  context: CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()]))
        let px = TestImages.bgra(buffer)
        XCTAssertEqual(px(5, 5).r, 114)       // top padding is grey 114
        XCTAssertEqual(px(5, 5).b, 114)
        XCTAssertEqual(px(32, 20).r, 255)     // upper image half is red
        XCTAssertEqual(px(32, 44).b, 255)     // lower image half is blue
        XCTAssertEqual(px(32, 60).g, 114)     // bottom padding
    }

    func testYOLODecodeIgnoresPaddedClassesAndUnletterboxes() {
        let classes = ["a", "b", "c"]
        let lb = Letterbox(sourceWidth: 1280, sourceHeight: 720, inputWidth: 640, inputHeight: 640)
        var scores = [Float](repeating: 0, count: 2 * 80)
        scores[1] = 0.9          // box 0: class b
        scores[80 + 2] = 0.4     // box 1: class c ...
        scores[80 + 50] = 0.99   // ... with a larger score in the export's zero padding, which must be ignored
        let coords: [Float] = [0.5, 0.5, 0.25, 0.5, 0.1, 0.3, 0.1, 0.1]
        let dets = YOLODetector.decode(scores: scores, scoreStride: 80, coordinates: coords, count: 2, classes: classes, letterbox: lb)
        XCTAssertEqual(dets.map(\.cls), ["b", "c"])
        XCTAssertEqual(dets[1].conf, 0.4)
        // Box 0 in the input: centre (320, 320), size 160 x 320 -> (240, 160, 400, 480); top padding 140, gain 0.5
        XCTAssertEqual(dets[0].box, CGRect(x: 480, y: 40, width: 320, height: 640))
    }

    func testSegmentationDecodeSkipsPadding() {
        // Input 8 x 8, source 8 x 4 -> image rows 2...5; crosswalk logits in image row 2 and in padding row 0
        let lb = Letterbox(sourceWidth: 8, sourceHeight: 4, inputWidth: 8, inputHeight: 8)
        var logits = [Float](repeating: 0, count: 2 * 64)
        for x in 0..<8 { logits[64 + 0 * 8 + x] = 5; logits[64 + 2 * 8 + x] = 5 }
        let m = CrosswalkSegmenter.decode(logits: logits, letterbox: lb)
        XCTAssertEqual([m.width, m.height], [8, 4])
        XCTAssertEqual(Array(m.mask[0..<8]), [UInt8](repeating: 1, count: 8))
        XCTAssertEqual(m.mask[8..<32].reduce(0, +), 0)
        XCTAssertEqual(m.crosswalkFraction, 0.25, accuracy: 1e-12)
        XCTAssertEqual(m.meanProbability, 1 / (1 + exp(-5.0)), accuracy: 1e-6)
    }
}
