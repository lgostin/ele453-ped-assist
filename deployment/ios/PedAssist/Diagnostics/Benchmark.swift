import Foundation
import QuartzCore
import UIKit

/// On-device benchmark with the live camera: runs each segment's models alone (serialised) for a fixed time and logs
/// every result and a once-per-second device sample to Documents/Benchmarks/<time>/ (results.csv, samples.csv,
/// benchmark.json; summarised by deployment/ios/benchmark_report.py). Square and camera-shaped variants alternate
/// A B B A, so slow heating affects both alike. The first `warmup` seconds of a segment are not counted.
final class Benchmark {
    struct Segment {
        let label: String
        let models: [String]
    }

    let segments: [Segment]
    let duration: TimeInterval
    let warmup: TimeInterval
    let folder: URL
    private(set) var index = -1
    private var segmentStart: TimeInterval = 0
    private var results = ["segment,model,frame_id,capture_t,finished_t,pre_ms,infer_ms,post_ms,boxes,counted"]
    private var samples = ["segment,t,thermal,footprint_mb,available_mb,camera_fps,inference_skipped"]
    var isFinished: Bool { index >= segments.count }
    var current: Segment? { segments.indices.contains(index) ? segments[index] : nil }

    /// A B B A per model pair (square, camera-shaped), then each pair of 3A + 3B together.
    static func defaultSegments(ready: Set<String>) -> [Segment] {
        let pairs = [("model3a_e7_960", "model3a_e7_736x960"), ("model3b_e3_epoch70", "model3b_e3_480x640")]
        var out: [Segment] = []
        for (a, b) in pairs where ready.contains(a) && ready.contains(b) {
            out += [a, b, b, a].map { Segment(label: $0, models: [$0]) }
        }
        for (a, b) in [("model3a_e7_960", "model3b_e3_epoch70"), ("model3a_e7_736x960", "model3b_e3_480x640")]
        where ready.contains(a) && ready.contains(b) {
            out.append(Segment(label: "\(a)+\(b)", models: [a, b]))
        }
        return out
    }

    init(segments: [Segment], duration: TimeInterval = 20, warmup: TimeInterval = 3) {
        self.segments = segments
        self.duration = duration
        self.warmup = warmup
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Benchmarks").appendingPathComponent(f.string(from: Date()))
    }

    /// Moves to the next segment when the current one is over; returns the models to enable, or nil if unchanged.
    func advance(now: TimeInterval) -> [String]? {
        guard index < 0 || (!isFinished && now - segmentStart >= duration) else { return nil }
        index += 1
        segmentStart = now
        return current?.models ?? []
    }

    func record(_ r: ModelResult) {
        guard let seg = current, seg.models.contains(r.modelID) else { return }
        let counted = r.captureTimestamp - segmentStart >= warmup
        var boxes = -1
        if case .detections(let d) = r.output { boxes = d.count }
        let t = r.timings
        results.append([seg.label, r.modelID, String(r.frameID), RecordingFormat.fmt(r.captureTimestamp),
                        RecordingFormat.fmt(r.finishedTimestamp), RecordingFormat.fmt(t.preprocessMs),
                        RecordingFormat.fmt(t.inferenceMs), RecordingFormat.fmt(t.postprocessMs), String(boxes),
                        counted ? "1" : "0"].joined(separator: ","))
    }

    func sample(now: TimeInterval, cameraFPS: Double, skipped: UInt64) {
        guard let seg = current else { return }
        samples.append([seg.label, RecordingFormat.fmt(now), DeviceDiagnostics.thermalState,
                        RecordingFormat.fmt(DeviceDiagnostics.footprintMB), RecordingFormat.fmt(DeviceDiagnostics.availableMB),
                        RecordingFormat.fmt(cameraFPS), String(skipped)].joined(separator: ","))
    }

    func write(loadTimesMs: [String: Double], videoFormat: String) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try (results.joined(separator: "\n") + "\n").write(to: folder.appendingPathComponent("results.csv"), atomically: true, encoding: .utf8)
        try (samples.joined(separator: "\n") + "\n").write(to: folder.appendingPathComponent("samples.csv"), atomically: true, encoding: .utf8)
        let info: [String: Any] = [
            "device_model": DeviceDiagnostics.modelIdentifier, "os_version": UIDevice.current.systemVersion,
            "segments": segments.map { ["label": $0.label, "models": $0.models] }, "segment_s": duration, "warmup_s": warmup,
            "compute_units": "all", "camera_video_format": videoFormat, "model_load_ms": loadTimesMs,
            "note": "live ARKit camera running; inference serialised on the newest frame; no recording"]
        try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
            .write(to: folder.appendingPathComponent("benchmark.json"))
    }
}
