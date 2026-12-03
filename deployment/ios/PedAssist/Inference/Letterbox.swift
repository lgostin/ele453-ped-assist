import CoreGraphics
import CoreImage
import CoreVideo

/// Letterbox geometry, identical to Ultralytics 8.4 LetterBox / scale_boxes and models/context/seg_cache.py:
/// gain g = min(W_in / W, H_in / H); resized size (round(gW), round(gH)); the image is centred and the smaller
/// half of an odd padding goes left / top. Boxes map back with the per-axis gains g_x = round(gW) / W,
/// g_y = round(gH) / H: x = (x' - left) / g_x, y = (y' - top) / g_y.
struct Letterbox: Equatable {
    let sourceWidth: Int, sourceHeight: Int
    let inputWidth: Int, inputHeight: Int
    let resizedWidth: Int, resizedHeight: Int
    let left: Int, top: Int

    init(sourceWidth: Int, sourceHeight: Int, inputWidth: Int, inputHeight: Int) {
        let g = min(Double(inputWidth) / Double(sourceWidth), Double(inputHeight) / Double(sourceHeight))
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.inputWidth = inputWidth
        self.inputHeight = inputHeight
        // Python's round() rounds halves to even
        resizedWidth = max(Int((Double(sourceWidth) * g).rounded(.toNearestOrEven)), 1)
        resizedHeight = max(Int((Double(sourceHeight) * g).rounded(.toNearestOrEven)), 1)
        left = (inputWidth - resizedWidth) / 2
        top = (inputHeight - resizedHeight) / 2
    }

    var gainX: Double { Double(resizedWidth) / Double(sourceWidth) }
    var gainY: Double { Double(resizedHeight) / Double(sourceHeight) }

    /// A box in model-input pixels -> original-frame pixels, clipped to the frame.
    func toSource(_ r: CGRect) -> CGRect {
        let x1 = min(max((Double(r.minX) - Double(left)) / gainX, 0), Double(sourceWidth))
        let y1 = min(max((Double(r.minY) - Double(top)) / gainY, 0), Double(sourceHeight))
        let x2 = min(max((Double(r.maxX) - Double(left)) / gainX, 0), Double(sourceWidth))
        let y2 = min(max((Double(r.maxY) - Double(top)) / gainY, 0), Double(sourceHeight))
        return CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1)
    }

    /// Draws `image` (extent = the source frame) letterboxed into `buffer` (BGRA, input size), padding with
    /// the grey level `pad` (0...255). `smooth` uses Lanczos (antialiased, close to OpenCV INTER_AREA) instead of
    /// bilinear sampling (OpenCV INTER_LINEAR).
    func render(_ image: CIImage, into buffer: CVPixelBuffer, pad: CGFloat, smooth: Bool, context: CIContext) {
        let origin = image.extent.origin
        let source = image.transformed(by: CGAffineTransform(translationX: -origin.x, y: -origin.y))
        let resized: CIImage
        if smooth, let f = CIFilter(name: "CILanczosScaleTransform") {
            f.setValue(source, forKey: kCIInputImageKey)
            f.setValue(gainY, forKey: kCIInputScaleKey)
            f.setValue(gainX / gainY, forKey: kCIInputAspectRatioKey)
            resized = f.outputImage ?? source
        } else {
            resized = source.samplingLinear().transformed(by: CGAffineTransform(scaleX: gainX, y: gainY))
        }
        // Core Image's origin is bottom-left: the top padding becomes the distance from the top edge
        let placed = resized.clampedToExtent()
            .cropped(to: CGRect(x: 0, y: 0, width: resizedWidth, height: resizedHeight))
            .transformed(by: CGAffineTransform(translationX: CGFloat(left),
                                               y: CGFloat(inputHeight - top - resizedHeight)))
        let v = pad / 255
        let background = CIImage(color: CIColor(red: v, green: v, blue: v))
            .cropped(to: CGRect(x: 0, y: 0, width: inputWidth, height: inputHeight))
        context.render(placed.composited(over: background), to: buffer,
                       bounds: CGRect(x: 0, y: 0, width: inputWidth, height: inputHeight), colorSpace: nil)
    }

    static func makeBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        var buffer: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary
        CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attrs, &buffer)
        return buffer
    }
}
