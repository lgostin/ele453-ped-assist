import CoreImage
import CoreML
import QuartzCore

/// LR-ASPP crosswalk segmentation (Model 1) exported by export_coreml.py: letterbox with black padding and an
/// antialiased resize (training used OpenCV INTER_AREA), ImageNet normalisation inside the model, output logits
/// 1 x 2 x S x S. Only the image region of the letterbox is decoded; padding never counts.
/// The mask is reported as measured; the presence threshold and crossing geometry belong to Model 1's owner.
final class CrosswalkSegmenter: FrameModel {
    private let model: MLModel
    private let inputWidth: Int
    private let inputHeight: Int
    private let context: CIContext
    private let buffer: CVPixelBuffer

    init(model: MLModel, context: CIContext) throws {
        guard let constraint = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint,
              let buffer = Letterbox.makeBuffer(width: constraint.pixelsWide, height: constraint.pixelsHigh)
        else { throw CocoaError(.featureUnsupported) }
        self.model = model
        inputWidth = constraint.pixelsWide
        inputHeight = constraint.pixelsHigh
        self.context = context
        self.buffer = buffer
    }

    func run(_ image: CIImage, width: Int, height: Int) throws -> (ModelOutput, Timings) {
        var t = Timings()
        let t0 = CACurrentMediaTime()
        let lb = Letterbox(sourceWidth: width, sourceHeight: height, inputWidth: inputWidth, inputHeight: inputHeight)
        lb.render(image, into: buffer, pad: 0, smooth: true, context: context)
        let t1 = CACurrentMediaTime()
        let out = try model.prediction(from: MLDictionaryFeatureProvider(
            dictionary: ["image": MLFeatureValue(pixelBuffer: buffer)]))
        let t2 = CACurrentMediaTime()
        guard let logits = out.featureValue(for: "logits")?.multiArrayValue else { throw CocoaError(.coderValueNotFound) }
        let mask = Self.decode(logits: logits.floats(), letterbox: lb)
        t.preprocessMs = (t1 - t0) * 1000
        t.inferenceMs = (t2 - t1) * 1000
        t.postprocessMs = (CACurrentMediaTime() - t2) * 1000
        return (.segmentation(mask), t)
    }

    /// logits: class planes of inputHeight x inputWidth (class 0 then class 1). A pixel is crosswalk when its
    /// class-1 logit exceeds the class-0 logit; its probability is the softmax p = 1 / (1 + exp(l0 - l1)).
    static func decode(logits: [Float], letterbox lb: Letterbox) -> SegmentationMask {
        let plane = lb.inputWidth * lb.inputHeight
        var mask = [UInt8](repeating: 0, count: lb.resizedWidth * lb.resizedHeight)
        var positives = 0
        var probabilitySum = 0.0
        for v in 0..<lb.resizedHeight {
            let rowStart = (v + lb.top) * lb.inputWidth + lb.left
            for u in 0..<lb.resizedWidth {
                let l0 = logits[rowStart + u], l1 = logits[plane + rowStart + u]
                if l1 > l0 {
                    mask[v * lb.resizedWidth + u] = 1
                    positives += 1
                    probabilitySum += 1 / (1 + exp(Double(l0 - l1)))
                }
            }
        }
        let square = lb.inputWidth == lb.inputHeight
        return SegmentationMask(width: lb.resizedWidth, height: lb.resizedHeight, mask: mask,
                                crosswalkFraction: Double(positives) / Double(mask.count),
                                meanProbability: positives > 0 ? probabilitySum / Double(positives) : 0,
                                probability: square ? CrossingObserver.probability(logits: logits, S: lb.inputWidth) : [],
                                inputSize: square ? lb.inputWidth : 0)
    }
}
