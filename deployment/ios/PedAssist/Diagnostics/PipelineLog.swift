import Foundation
import UIKit

/// Launch argument "-pipeline-log": a measurement of the live demonstration pipeline itself (InferenceRunner with
/// its rates, LiDAR, Model 3's spatial step, the scheduler and the alert manager), unlike Benchmark, which runs
/// detectors alone. Appended to Documents/Benchmarks/pipeline-<time>/ twice a second, so a connected Mac can copy it
/// while it runs; deployment/ios/pipeline_report.py summarises it.
///   runs.csv     every model or LiDAR run: outcome completed / failed (models), or ran / skipped / failed (LiDAR:
///                skipped = no depth or no ground reference, no evidence); frames_since_last > every = delayed
///   frames.csv   every frame the inference worker processed: start and end of all its work, what ran on it
///   samples.csv  twice a second: thermal state, memory, camera rate, ARKit misses, frames skipped by the worker
///   interpretation.csv  every processed frame: the Models 1 / 2 interpretation's time (CrossingObserver,
///                SignalInterpreter, ContextState; Model 1's probability map is decoded in its post_ms), the signal
///                state and crossing mode
/// A due run whose frame was replaced before the worker reached it is not lost: it runs on the newer frame, which
/// shows as frames_since_last > every (delayed). A model that failed stops and logs one failed run.
final class PipelineLog {
    let folder: URL
    private let lock = NSLock()
    private var pending: [String: [String]] = [:]

    static let headers = ["runs": "model,frame_id,capture_t,start_t,finished_t,pre_ms,infer_ms,post_ms,outcome,every,frames_since_last",
                          "frames": "frame_id,capture_t,start_t,end_t,ran,lidar",
                          "samples": "t,thermal,footprint_mb,available_mb,camera_fps,frames_received,arkit_missed,worker_skipped,crossing,battery,charging",
                          "interpretation": "frame_id,capture_t,interp_ms,model1,model2,signal_state,crossing"]

    init?(arguments: [String] = ProcessInfo.processInfo.arguments) {
        guard arguments.contains("-pipeline-log") else { return nil }
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Benchmarks").appendingPathComponent("pipeline-" + f.string(from: Date()))
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for (name, header) in Self.headers {
            try? (header + "\n").write(to: folder.appendingPathComponent("\(name).csv"), atomically: true, encoding: .utf8)
        }
    }

    /// Inference queue.
    func run(_ r: RunRecord) {
        let since = r.framesSinceLast.map(String.init) ?? ""
        add("runs", [r.id, String(r.frameID), fmt(r.capture), fmt(r.start), fmt(r.finished), fmt(r.timings.preprocessMs),
                     fmt(r.timings.inferenceMs), fmt(r.timings.postprocessMs), r.outcome, String(r.every), since])
    }

    /// Inference queue.
    func frame(id: UInt64, capture: TimeInterval, start: TimeInterval, end: TimeInterval, ran: [String], lidar: Bool) {
        add("frames", [String(id), fmt(capture), fmt(start), fmt(end), ran.sorted().joined(separator: ";"), lidar ? "1" : "0"])
    }

    /// Inference queue.
    func interpretation(id: UInt64, capture: TimeInterval, ms: Double, model1: Bool, model2: Bool, signal: String,
                        crossing: Bool) {
        add("interpretation", [String(id), fmt(capture), fmt(ms), model1 ? "1" : "0", model2 ? "1" : "0", signal,
                               crossing ? "1" : "0"])
    }

    /// Main thread.
    func sample(_ values: [String]) { add("samples", values) }

    /// Main thread: append what was collected since the last flush.
    func flush() {
        lock.lock()
        let batch = pending
        pending = [:]
        lock.unlock()
        for (name, lines) in batch where !lines.isEmpty {
            guard let h = try? FileHandle(forWritingTo: folder.appendingPathComponent("\(name).csv")) else { continue }
            h.seekToEndOfFile()
            h.write(Data((lines.joined(separator: "\n") + "\n").utf8))
            try? h.close()
        }
    }

    func writeMeta(_ info: [String: Any]) {
        guard JSONSerialization.isValidJSONObject(info),
              let data = try? JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys]) else { return }
        try? data.write(to: folder.appendingPathComponent("meta.json"))
    }

    private func add(_ file: String, _ fields: [String]) {
        lock.lock()
        pending[file, default: []].append(fields.joined(separator: ","))
        lock.unlock()
    }

    private func fmt(_ v: Double) -> String { String(format: "%.6f", v) }
}
