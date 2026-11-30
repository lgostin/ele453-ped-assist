import CoreImage
import CoreML
import QuartzCore

/// State of one catalog model in this app run. "missing" (not bundled) and "failed" are never shown as an
/// empty result: a model that did not run produced no observation at all.
enum ModelState: Equatable {
    case missing
    case loading
    case ready
    case failed(String)
}

/// Holds at most one waiting frame. A new frame replaces the waiting one, which counts as skipped, so inference
/// always works on the newest frame and never builds a queue (and never holds more than two camera buffers).
/// The worker's busy flag lives under the same lock, so a frame can never be left waiting with no worker.
final class FrameMailbox {
    private let lock = NSLock()
    private var waiting: CameraFrame?
    private var workerBusy = false
    private var skipped: UInt64 = 0

    /// Returns true when the caller must start a worker.
    func put(_ frame: CameraFrame) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if waiting != nil { skipped += 1 }
        waiting = frame
        if workerBusy { return false }
        workerBusy = true
        return true
    }

    /// The worker's next frame; nil means the worker stops (and the next put starts a new one).
    func take() -> CameraFrame? {
        lock.lock()
        defer { lock.unlock() }
        guard let f = waiting else {
            workerBusy = false
            return nil
        }
        waiting = nil
        return f
    }

    var skippedCount: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return skipped
    }
}

/// Runs the enabled models one after another (serialised inference) on the newest frame, off the camera and
/// main threads. No scheduling policy: every enabled model runs on every frame the worker picks up.
final class InferenceRunner {
    let specs: [ModelSpec]
    var onState: ((String, ModelState) -> Void)?
    var onResult: ((ModelResult) -> Void)?
    var onLoaded: ((String, Double) -> Void)?   // model id, load (and compile-cache) time in ms

    private let queue = DispatchQueue(label: "inference", qos: .userInitiated)
    private let mailbox = FrameMailbox()
    private let lock = NSLock()
    private var enabled: Set<String> = []
    private var models: [String: FrameModel] = [:]     // touched only on `queue`
    private let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

    var skippedFrames: UInt64 { mailbox.skippedCount }

    init(specs: [ModelSpec]) {
        self.specs = specs
    }

    /// Loads every bundled model in the background and reports each model's state.
    func loadModels(computeUnits: MLComputeUnits = .all) {
        queue.async {
            for spec in self.specs {
                guard let url = ModelCatalog.compiledModelURL(spec.id) else {
                    self.onState?(spec.id, .missing)
                    continue
                }
                self.onState?(spec.id, .loading)
                do {
                    let config = MLModelConfiguration()
                    config.computeUnits = computeUnits
                    let start = CACurrentMediaTime()
                    let model = try MLModel(contentsOf: url, configuration: config)
                    self.onLoaded?(spec.id, (CACurrentMediaTime() - start) * 1000)
                    let info = ModelCatalog.embeddedInfo(model)
                    if let problem = ModelCatalog.check(info, against: spec) {
                        self.onState?(spec.id, .failed(problem))
                        continue
                    }
                    self.models[spec.id] = try spec.task == "segment"
                        ? CrosswalkSegmenter(model: model, context: self.context)
                        : YOLODetector(model: model, classes: info!.classes, conf: spec.conf ?? 0.25,
                                       iou: spec.iou ?? 0.7, context: self.context)
                    self.onState?(spec.id, .ready)
                } catch {
                    self.onState?(spec.id, .failed(error.localizedDescription))
                }
            }
        }
    }

    func setEnabled(_ id: String, _ on: Bool) {
        lock.lock()
        if on { enabled.insert(id) } else { enabled.remove(id) }
        lock.unlock()
    }

    /// Camera queue: hand over the newest frame and return immediately.
    func submit(_ frame: CameraFrame) {
        lock.lock()
        let active = !enabled.isEmpty
        lock.unlock()
        if active && mailbox.put(frame) {
            queue.async { self.drain() }
        }
    }

    private func drain() {
        while let frame = mailbox.take() {
            lock.lock()
            let ids = specs.map(\.id).filter(enabled.contains)
            lock.unlock()
            let image = frame.canonicalImage()
            for id in ids {
                guard let model = models[id] else { continue }
                do {
                    let (output, timings) = try model.run(image, width: frame.canonicalWidth, height: frame.canonicalHeight)
                    onResult?(ModelResult(modelID: id, frameID: frame.id, captureTimestamp: frame.timestamp,
                                          finishedTimestamp: CACurrentMediaTime(), frameWidth: frame.canonicalWidth,
                                          frameHeight: frame.canonicalHeight, timings: timings, output: output))
                } catch {
                    models[id] = nil
                    onState?(id, .failed("inference: \(error.localizedDescription)"))
                }
            }
        }
    }
}
