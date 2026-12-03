import CoreImage
import CoreML
import Foundation
import QuartzCore
import UIKit

/// On-device benchmark with the live ARKit camera (BenchmarkPlan has the segments). Per segment the models are loaded
/// with its compute units (load time and first inference timed), then requested on camera frames at the segment's
/// rates and run one after another on the newest frame. A request whose frame is replaced before it runs is skipped.
/// Output in Documents/Benchmarks/<time>/: results.csv (every inference), samples.csv (twice a second: thermal state,
/// memory, battery, camera), segments.json (plan, load times, requested / executed). deployment/ios/benchmark_report.py
/// summarises them. The plan stops early if the phone reaches the critical thermal state.
final class Benchmark {
    let plan: [BenchSegment]
    let folder: URL
    private(set) var index = -1
    private(set) var aborted: String?
    private let queue = DispatchQueue(label: "benchmark", qos: .userInitiated)
    private let lock = NSLock()
    private let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
    private var models: [String: FrameModel] = [:]                // benchmark queue only
    private var pending: (frame: CameraFrame, due: Set<String>)?
    private var busy = false
    private var accepting = false
    private var segmentStart: TimeInterval = 0
    private var requested: [String: Int] = [:], executed: [String: Int] = [:]
    private var results = ["segment,model,frame_id,capture_t,start_t,finished_t,pre_ms,infer_ms,post_ms,boxes,counted"]
    private var samples = ["segment,t,thermal,footprint_mb,available_mb,camera_fps,frames_received,arkit_missed,battery,charging"]
    private var segmentLog: [[String: Any]] = []

    init(plan: [BenchSegment]) {
        self.plan = plan
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Benchmarks").appendingPathComponent(f.string(from: Date()))
    }

    var current: BenchSegment? { plan.indices.contains(index) ? plan[index] : nil }
    var isFinished: Bool { index >= plan.count || aborted != nil }

    // Camera queue
    func submit(_ frame: CameraFrame) {
        lock.lock()
        guard accepting, let seg = current else { return lock.unlock() }
        let due = BenchmarkPlan.saturates(seg) ? Set(seg.models).sorted() : BenchmarkPlan.due(seg, frameID: frame.id)
        guard !due.isEmpty else { return lock.unlock() }
        for id in due { requested[id, default: 0] += 1 }
        // The newest frame takes over the waiting requests (they run on it); none is lost, only delayed
        pending = (frame, (pending?.due ?? []).union(due))
        let start = !busy
        if start { busy = true }
        lock.unlock()
        if start { queue.async { self.drain() } }
    }

    private func drain() {
        var last: (frame: CameraFrame, due: Set<String>)?
        while true {
            lock.lock()
            // Saturation segments run again on the last frame when no newer one has arrived
            let saturate = current.map(BenchmarkPlan.saturates) ?? false
            guard let job = pending ?? (saturate ? last : nil), accepting else { busy = false; return lock.unlock() }
            pending = nil
            last = job
            let seg = index, warm = segmentStart + (current?.warmup ?? 0)
            lock.unlock()
            let image = job.frame.canonicalImage()
            for id in current?.models ?? [] where job.due.contains(id) {
                guard let model = models[id] else { continue }
                let start = CACurrentMediaTime()
                guard let (out, t) = try? model.run(image, width: job.frame.canonicalWidth, height: job.frame.canonicalHeight)
                else { continue }
                let finished = CACurrentMediaTime()
                var boxes = -1
                if case .detections(let d) = out { boxes = d.count }
                lock.lock()
                executed[id, default: 0] += 1
                results.append([String(seg), id, String(job.frame.id), fmt(job.frame.timestamp), fmt(start), fmt(finished),
                                fmt(t.preprocessMs), fmt(t.inferenceMs), fmt(t.postprocessMs), String(boxes),
                                job.frame.timestamp >= warm ? "1" : "0"].joined(separator: ","))
                lock.unlock()
            }
        }
    }

    /// Main thread, twice a second. Returns the camera / recorder changes the next segment needs, if any.
    func tick(now: TimeInterval, sample: [String]) -> BenchSegment? {
        lock.lock()
        if index >= 0, current != nil { samples.append(([String(index), fmt(now)] + sample).joined(separator: ",")) }
        if ProcessInfo.processInfo.thermalState == .critical { aborted = "thermal state critical" }
        let over = index < 0 || (accepting && now - segmentStart >= (current?.duration ?? 0))
        lock.unlock()
        guard over, !isFinished else { return nil }
        lock.lock()
        accepting = false
        lock.unlock()
        let next = index + 1
        queue.sync { self.closeSegment() }        // waits for the running inference
        index = next
        guard let seg = current, aborted == nil else { return nil }
        queue.async { self.openSegment(seg) }
        return seg
    }

    private func closeSegment() {
        guard current != nil, !segmentLog.isEmpty else { return }
        lock.lock()
        segmentLog[segmentLog.count - 1]["requested"] = requested
        segmentLog[segmentLog.count - 1]["executed"] = executed
        segmentLog[segmentLog.count - 1]["end_t"] = CACurrentMediaTime()
        lock.unlock()
        models = [:]
    }

    /// Benchmark queue: load the segment's models (timed), run each once on a blank input (timed), then accept frames.
    private func openSegment(_ seg: BenchSegment) {
        var load: [String: Double] = [:], first: [String: Double] = [:], errors: [String: String] = [:]
        let config = MLModelConfiguration()
        config.computeUnits = BenchmarkPlan.units[seg.computeUnits] ?? .all
        let specs = Dictionary(uniqueKeysWithValues: ModelCatalog.bundled().map { ($0.id, $0) })
        let blank = CIImage(color: .gray).cropped(to: CGRect(x: 0, y: 0, width: 1440, height: 1920))
        for id in seg.models {
            guard let spec = specs[id], let url = ModelCatalog.compiledModelURL(id) else { errors[id] = "not bundled"; continue }
            do {
                let t0 = CACurrentMediaTime()
                let model = try MLModel(contentsOf: url, configuration: config)
                load[id] = (CACurrentMediaTime() - t0) * 1000
                if let problem = ModelCatalog.check(ModelCatalog.embeddedInfo(model), against: spec) { throw CocoaError(.featureUnsupported, userInfo: [NSLocalizedDescriptionKey: problem]) }
                let detector = try YOLODetector(model: model, classes: spec.classes ?? [], conf: spec.conf ?? 0.25,
                                                iou: spec.iou ?? 0.7, context: context)
                let t1 = CACurrentMediaTime()
                _ = try detector.run(blank, width: 1440, height: 1920)
                first[id] = (CACurrentMediaTime() - t1) * 1000
                models[id] = detector
            } catch {
                errors[id] = error.localizedDescription
            }
        }
        lock.lock()
        requested = [:]
        executed = [:]
        segmentStart = CACurrentMediaTime()
        segmentLog.append(["index": index, "label": seg.label, "models": seg.models, "every": seg.every,
                           "compute_units": seg.computeUnits, "depth": seg.depth, "record": seg.record,
                           "duration_s": seg.duration, "warmup_s": seg.warmup, "start_t": segmentStart,
                           "load_ms": load, "first_inference_ms": first, "errors": errors])
        accepting = true
        lock.unlock()
    }

    func write(info: [String: Any]) throws {
        lock.lock()
        accepting = false
        lock.unlock()
        queue.sync { if self.current != nil { self.closeSegment() } }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        lock.lock()
        defer { lock.unlock() }
        try (results.joined(separator: "\n") + "\n").write(to: folder.appendingPathComponent("results.csv"), atomically: true, encoding: .utf8)
        try (samples.joined(separator: "\n") + "\n").write(to: folder.appendingPathComponent("samples.csv"), atomically: true, encoding: .utf8)
        var all = info
        all["segments"] = segmentLog
        all["aborted"] = aborted ?? NSNull()
        try JSONSerialization.data(withJSONObject: all, options: [.prettyPrinted, .sortedKeys])
            .write(to: folder.appendingPathComponent("segments.json"))
    }

    private func fmt(_ v: Double) -> String { String(format: "%.6f", v) }
}
