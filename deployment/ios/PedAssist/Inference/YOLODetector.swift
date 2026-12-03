import CoreImage
import CoreML
import QuartzCore

/// A model the runner can call on a canonical frame. Adapters own their preprocessing, Core ML call, decoding
/// and the mapping back to original-frame pixels.
protocol FrameModel: AnyObject {
    func run(_ image: CIImage, width: Int, height: Int) throws -> (ModelOutput, Timings)
}

/// YOLOv8 exported by Ultralytics with Apple's NMS appended (export_coreml.py): explicit letterbox (grey 114,
/// bilinear), then the thresholds of the catalog passed to the model, then boxes mapped back to the frame.
final class YOLODetector: FrameModel {
    private let model: MLModel
    private let classes: [String]
    private let conf: Double
    private let iou: Double
    private let inputWidth: Int
    private let inputHeight: Int
    private let context: CIContext
    private let buffer: CVPixelBuffer

    init(model: MLModel, classes: [String], conf: Double, iou: Double, context: CIContext) throws {
        guard let constraint = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint,
              let buffer = Letterbox.makeBuffer(width: constraint.pixelsWide, height: constraint.pixelsHigh)
        else { throw CocoaError(.featureUnsupported) }
        self.model = model
        self.classes = classes
        self.conf = conf
        self.iou = iou
        inputWidth = constraint.pixelsWide
        inputHeight = constraint.pixelsHigh
        self.context = context
        self.buffer = buffer
    }

    func run(_ image: CIImage, width: Int, height: Int) throws -> (ModelOutput, Timings) {
        var t = Timings()
        let t0 = CACurrentMediaTime()
        let lb = Letterbox(sourceWidth: width, sourceHeight: height, inputWidth: inputWidth, inputHeight: inputHeight)
        lb.render(image, into: buffer, pad: 114, smooth: false, context: context)
        let t1 = CACurrentMediaTime()
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: buffer),
            "confidenceThreshold": MLFeatureValue(double: conf),
            "iouThreshold": MLFeatureValue(double: iou)])
        let out = try model.prediction(from: input)
        let t2 = CACurrentMediaTime()
        guard let scores = out.featureValue(for: "confidence")?.multiArrayValue,
              let coords = out.featureValue(for: "coordinates")?.multiArrayValue
        else { throw CocoaError(.coderValueNotFound) }
        let n = scores.shape.count == 2 ? scores.shape[0].intValue : 0
        let dets = Self.decode(scores: scores.floats(), scoreStride: n > 0 ? scores.shape[1].intValue : 0,
                               coordinates: coords.floats(), count: n, classes: classes, letterbox: lb)
        let t3 = CACurrentMediaTime()
        t.preprocessMs = (t1 - t0) * 1000
        t.inferenceMs = (t2 - t1) * 1000
        t.postprocessMs = (t3 - t2) * 1000
        return (.detections(dets), t)
    }

    /// Box i has class scores scores[i * stride ..< i * stride + classes.count] (the rest is the export's padding
    /// to 80 classes) and coordinates (cx, cy, w, h) / input size. Class = arg max, confidence = its score.
    static func decode(scores: [Float], scoreStride: Int, coordinates: [Float], count: Int, classes: [String],
                       letterbox lb: Letterbox) -> [Detection] {
        let inW = Double(lb.inputWidth), inH = Double(lb.inputHeight)
        return (0..<count).map { i in
            let base = i * scoreStride
            var best = 0
            for k in 1..<classes.count where scores[base + k] > scores[base + best] { best = k }
            let cx = Double(coordinates[4 * i]) * inW, cy = Double(coordinates[4 * i + 1]) * inH
            let w = Double(coordinates[4 * i + 2]) * inW, h = Double(coordinates[4 * i + 3]) * inH
            let box = lb.toSource(CGRect(x: cx - w / 2, y: cy - h / 2, width: w, height: h))
            return Detection(cls: classes[best], classIndex: best, conf: scores[base + best], box: box)
        }
    }
}

extension MLMultiArray {
    /// All values as Float, in row-major order (Core ML's outputs here are contiguous).
    func floats() -> [Float] {
        switch dataType {
        case .float32: return withUnsafeBufferPointer(ofType: Float.self) { Array($0.prefix(count)) }
        case .double: return withUnsafeBufferPointer(ofType: Double.self) { $0.prefix(count).map { Float($0) } }
        case .float16: return withUnsafeBufferPointer(ofType: Float16.self) { $0.prefix(count).map { Float($0) } }
        default: return (0..<count).map { self[$0].floatValue }
        }
    }
}
