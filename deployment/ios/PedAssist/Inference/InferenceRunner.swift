import CoreImage
import CoreML
import QuartzCore

/// State of one catalog model in this app run. "missing" (not bundled) and "failed" are never shown as an
/// empty result: a model that did not run produced no observation at all.
enum ModelState: Equatable {
    case missing
    case available      // bundled, loaded when switched on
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

/// One model or LiDAR run, for measurement (PipelineLog). outcome: completed / failed for models; ran / skipped /
/// failed for LiDAR (skipped = no depth or no ground reference). framesSinceLast > every means the run was delayed:
/// the worker reached the model later than its rate asked (a busy worker, or the due frame was replaced).
struct RunRecord {
    let id: String
    let frameID: UInt64
    let capture: TimeInterval
    let start: TimeInterval
    let finished: TimeInterval
    let timings: Timings
    let outcome: String
    let every: Int
    let framesSinceLast: UInt64?
}

/// Runs the enabled models one after another (serialised inference) on the newest frame, off the camera and
/// main threads. No scheduling policy: every enabled model runs on every frame the worker picks up.
final class InferenceRunner {
    let specs: [ModelSpec]
    var onState: ((String, ModelState) -> Void)?
    var onResult: ((ModelResult) -> Void)?
    var onLoaded: ((String, Double) -> Void)?   // model id, load (and compile-cache) time in ms
    /// After each processed frame (inference queue): the models that ran on it and their outputs, and the LiDAR source
    /// (nil while LiDAR is off; skipped on a frame where it was not due).
    var onFrame: ((CameraFrame, [String: ModelOutput], SourceResult?) -> Void)?
    /// Each LiDAR run (inference queue): frame id, capture time, geometry ms, result, observations (nil = no evidence).
    var onLidar: ((UInt64, TimeInterval, Double, SourceResult, [LidarSource.Observation]?) -> Void)?
    /// Measurement only (nil unless PipelineLog is on): every run, and every processed frame with the start and end of
    /// all its work (models, LiDAR and the onFrame step).
    var onRun: ((RunRecord) -> Void)?
    var onFrameDone: ((CameraFrame, TimeInterval, TimeInterval, [String], Bool) -> Void)?
    /// Before the models of a frame are chosen (inference queue): lets the crossing-mode rates follow the context state
    /// at this frame's capture time, as ped_assist/scheduler.py decides each frame from ContextState.at(t).
    var beforeFrame: ((CameraFrame) -> Void)?

    private let queue = DispatchQueue(label: "inference", qos: .userInitiated)
    private let mailbox = FrameMailbox()
    private let lock = NSLock()
    private var enabled: Set<String> = []
    private var every: [String: Int] = [:]
    private var lastRunFrame: [String: UInt64] = [:]   // touched only on `queue`
    private var lidarEvery = 0                         // LiDAR level changes every n-th frame; 0 = off (`lock`)
    private var lastLidarFrame: UInt64?                // touched only on `queue`
    private var models: [String: FrameModel] = [:]     // touched only on `queue`
    private let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

    var skippedFrames: UInt64 { mailbox.skippedCount }

    init(specs: [ModelSpec]) {
        self.specs = specs
    }

    /// Reports which catalog models are bundled. Models are loaded only when switched on, and unloaded when switched
    /// off, so launch is fast and memory holds only the models in use.
    func loadModels() {
        for spec in specs { onState?(spec.id, ModelCatalog.compiledModelURL(spec.id) == nil ? .missing : .available) }
    }

    /// Switches a model on (loading it in the background first) or off (unloading it). `every` = n runs it on at most
    /// every n-th camera frame (30 fps camera: 2 = 15 Hz, 6 = 5 Hz): fixed rates for demonstrations, not a scheduler.
    /// Neural Engine and CPU: on the iPhone 16 Pro as fast as `.all` for the camera-shaped detectors and faster for the
    /// square E7, while the GPU stays free for ARKit and Core Image (results/ios/device_benchmark_v1).
    func setEnabled(_ id: String, _ on: Bool, every: Int = 1, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) {
        lock.lock()
        if on { enabled.insert(id); self.every[id] = max(every, 1) } else { enabled.remove(id) }
        lock.unlock()
        queue.async { on ? self.load(id, computeUnits) : (self.models[id] = nil) }
    }

    private func load(_ id: String, _ computeUnits: MLComputeUnits) {
        guard models[id] == nil, let spec = specs.first(where: { $0.id == id }),
              let url = ModelCatalog.compiledModelURL(id) else { return }
        onState?(id, .loading)
        do {
            let config = MLModelConfiguration()
            config.computeUnits = computeUnits
            let start = CACurrentMediaTime()
            let model = try MLModel(contentsOf: url, configuration: config)
            onLoaded?(id, (CACurrentMediaTime() - start) * 1000)
            let info = ModelCatalog.embeddedInfo(model)
            if let problem = ModelCatalog.check(info, against: spec) {
                onState?(id, .failed(problem))
                return
            }
            models[id] = try spec.task == "segment"
                ? CrosswalkSegmenter(model: model, context: context)
                : YOLODetector(model: model, classes: info!.classes, conf: spec.conf ?? 0.25, iou: spec.iou ?? 0.7,
                               context: context)
            onState?(id, .ready)
        } catch {
            onState?(id, .failed(error.localizedDescription))
        }
    }

    /// Changes the rate of a model that is on (the crossing scheduler); a model that is off stays off.
    func setRate(_ id: String, every n: Int) {
        lock.lock()
        if enabled.contains(id) { every[id] = max(n, 1) }
        lock.unlock()
    }

    /// LiDAR level changes (LidarSource, CPU geometry) at most every n-th camera frame, on the frames this worker
    /// processes, after the detectors (their latency is unchanged); 0 = off. A result belongs to the frame it ran on.
    func setLidar(every: Int) {
        lock.lock()
        lidarEvery = max(every, 0)
        lock.unlock()
        queue.async { self.lastLidarFrame = nil }
    }

    /// Runs `body` on the inference queue (for state that lives there, e.g. resetting Model 3's tracks).
    func onQueue(_ body: @escaping () -> Void) { queue.async(execute: body) }

    /// Camera queue: hand over the newest frame and return immediately.
    func submit(_ frame: CameraFrame) {
        lock.lock()
        let active = !enabled.isEmpty || lidarEvery > 0
        lock.unlock()
        if active && mailbox.put(frame) {
            queue.async { self.drain() }
        }
    }

    /// ped_assist/scheduler.py Scheduler.due: at least `every` frames since the last run, counted from that run (not
    /// frame % every), so a switch into crossing mode shortens the wait at once.
    static func isDue(_ frame: UInt64, last: UInt64?, every: Int) -> Bool {
        guard let last else { return true }
        return frame - last >= UInt64(max(every, 1))
    }

    private func drain() {
        while let frame = mailbox.take() {
            beforeFrame?(frame)
            lock.lock()
            let rates = every, lidarRate = lidarEvery
            let ids = specs.map(\.id).filter(enabled.contains)
            lock.unlock()
            let frameStart = CACurrentMediaTime()
            let image = frame.canonicalImage()
            var ran: [String: ModelOutput] = [:]
            for id in ids {
                guard let model = models[id] else { continue }
                // Fixed rate: at least `every` frames since this model last ran (newest frame, so no backlog)
                let last = lastRunFrame[id], n = rates[id] ?? 1
                guard Self.isDue(frame.id, last: last, every: n) else { continue }
                lastRunFrame[id] = frame.id
                let start = CACurrentMediaTime()
                let record = { (t: Timings, outcome: String) in
                    self.onRun?(RunRecord(id: id, frameID: frame.id, capture: frame.timestamp, start: start,
                                          finished: CACurrentMediaTime(), timings: t, outcome: outcome, every: n,
                                          framesSinceLast: last.map { frame.id - $0 }))
                }
                do {
                    let (output, timings) = try model.run(image, width: frame.canonicalWidth, height: frame.canonicalHeight)
                    ran[id] = output
                    onResult?(ModelResult(modelID: id, frameID: frame.id, captureTimestamp: frame.timestamp,
                                          finishedTimestamp: CACurrentMediaTime(), frameWidth: frame.canonicalWidth,
                                          frameHeight: frame.canonicalHeight, timings: timings, output: output))
                    record(timings, "completed")
                } catch {
                    models[id] = nil
                    onState?(id, .failed("inference: \(error.localizedDescription)"))
                    record(Timings(), "failed")
                }
            }
            var lidar: SourceResult?
            if lidarRate > 0 {
                lidar = SourceResult(status: .skipped)
                if Self.isDue(frame.id, last: lastLidarFrame, every: lidarRate) {
                    let last = lastLidarFrame
                    lastLidarFrame = frame.id
                    let start = CACurrentMediaTime()
                    let (result, observations) = LidarSource.run(frame)
                    lidar = result
                    let ms = (CACurrentMediaTime() - start) * 1000
                    onLidar?(frame.id, frame.timestamp, ms, result, observations)
                    var t = Timings()
                    t.inferenceMs = ms
                    onRun?(RunRecord(id: "lidar", frameID: frame.id, capture: frame.timestamp, start: start,
                                     finished: CACurrentMediaTime(), timings: t, outcome: result.status.rawValue,
                                     every: lidarRate, framesSinceLast: last.map { frame.id - $0 }))
                }
            }
            let lidarRan = lastLidarFrame == frame.id
            if !ran.isEmpty || lidarRan { onFrame?(frame, ran, lidar) }
            onFrameDone?(frame, frameStart, CACurrentMediaTime(), Array(ran.keys), lidarRan)
        }
    }
}
