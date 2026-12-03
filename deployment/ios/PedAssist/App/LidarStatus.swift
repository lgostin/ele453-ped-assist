import Foundation

/// Live diagnostics of the LiDAR level-change source (main thread): rate, geometry time, how often a ground reference
/// was found (otherwise the run is skipped: no evidence), and the latest observations.
struct LidarStatus {
    var every = 0                               // run on every n-th camera frame; 0 = off
    var runs = 0, withEvidence = 0
    var rateHz = 0.0                            // runs per second of capture time (moving average)
    var msSamples: [Double] = []                // geometry time of the last 600 runs
    var observations: [LidarSource.Observation] = []
    var lastCapture: TimeInterval?

    var enabled: Bool { every > 0 }

    mutating func add(ms: Double, capture: TimeInterval, observations found: [LidarSource.Observation]?) {
        if let last = lastCapture, capture > last { rateHz += 0.1 * (1 / (capture - last) - rateHz) }
        lastCapture = capture
        runs += 1
        if found != nil { withEvidence += 1 }
        observations = found ?? []
        msSamples.append(ms)
        if msSamples.count > 600 { msSamples.removeFirst(msSamples.count - 600) }
    }

    func msPercentile(_ q: Double) -> Double {
        guard !msSamples.isEmpty else { return .nan }
        let s = msSamples.sorted()
        return s[min(Int(q * Double(s.count)), s.count - 1)]
    }

    /// One line per observation: kind, near-edge distance and height change in metres.
    var describe: String {
        observations.isEmpty ? "none" : observations.map {
            String(format: "%@ %.1f m %+.2f m", $0.kind == "elevation_drop" ? "drop" : "rise", $0.distanceM, $0.heightChangeM)
        }.joined(separator: ", ")
    }

    /// For demo_status.json; timing fields only once there are samples (JSON has no NaN).
    var summary: [String: Any] {
        var out: [String: Any] = [
            "every": every, "runs": runs, "rate_hz": rateHz, "samples": msSamples.count,
            "evidence_fraction": runs > 0 ? Double(withEvidence) / Double(runs) : 0,
            "observations": observations.map { ["kind": $0.kind, "distance_m": $0.distanceM, "height_change_m": $0.heightChangeM,
                                                "width_m": $0.widthM, "in_image": $0.regionPx != nil] }]
        if !msSamples.isEmpty {
            out["ms_mean"] = msSamples.reduce(0, +) / Double(msSamples.count)
            (out["ms_p50"], out["ms_p95"], out["ms_max"]) = (msPercentile(0.5), msPercentile(0.95), msSamples.max()!)
        }
        return out
    }
}
