import CoreGraphics
import Foundation

// Diagnostic outputs of single models. These are deliberately simple: the shared observation contract is being
// agreed separately (ARCHITECTURE.md §7), and nothing here interprets an output as a statement about safety.

/// One box in canonical original-frame pixels (origin top-left, x right, y down).
struct Detection: Equatable {
    let cls: String
    let classIndex: Int
    let conf: Float
    let box: CGRect
}

/// Crosswalk mask of the whole canonical frame at the letterbox's resized resolution:
/// mask pixel (u, v) covers original pixels [u / g_x, (u + 1) / g_x) x [v / g_y, (v + 1) / g_y).
struct SegmentationMask {
    let width: Int
    let height: Int
    let mask: [UInt8]               // 1 = crosswalk (logit of class 1 above class 0), row-major
    let crosswalkFraction: Double   // crosswalk pixels / image pixels (padding excluded)
    let meanProbability: Double     // mean crosswalk probability over the crosswalk pixels (0 when there are none)
    /// P(crosswalk) of the whole S x S model input (letterbox, padding included), row-major: what the crossing
    /// interpretation samples (CrossingObserver); empty for a non-square input
    var probability: [Float] = []
    var inputSize = 0
}

enum ModelOutput {
    case detections([Detection])
    case segmentation(SegmentationMask)
}

struct Timings {
    var preprocessMs = 0.0
    var inferenceMs = 0.0
    var postprocessMs = 0.0
    var totalMs: Double { preprocessMs + inferenceMs + postprocessMs }
}

/// A model's output for one frame, stamped with the frame's capture time, so its age is always known.
struct ModelResult {
    let modelID: String
    let frameID: UInt64
    let captureTimestamp: TimeInterval   // camera clock (system uptime)
    let finishedTimestamp: TimeInterval  // same clock
    let frameWidth: Int                  // canonical frame size the output refers to
    let frameHeight: Int
    let timings: Timings
    let output: ModelOutput
}
