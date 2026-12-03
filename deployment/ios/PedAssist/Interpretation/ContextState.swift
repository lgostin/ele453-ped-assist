import Foundation

/// Swift port of models/context/context_state.py (feat/interpretation-m12, 44d34ab): crossing mode with hysteresis and
/// the smoothed crossing geometry. It replaces the mode logic of CrossingScheduler, whose rates stay.
///   enter  one Model 1 run with the crosswalk present, or a completed Model 2 run with a signal head in a decided
///          state (walk / dont_walk) or a pushbutton with confidence >= 0.40
///   leave  leaveAfterS after the last such evidence; only fresh completed runs count (a stateAt() repeat never does)
/// Geometry over the present runs of the last geometryWindowS: median distances, and the crossing direction as an axis
/// (89 and -89 degrees are 2 degrees apart) with the double-angle mean
///   C = mean cos 2a,  S = mean sin 2a,  a_mean = atan2(S, C) / 2,  R = sqrt(C^2 + S^2)
/// R is 1 when the runs agree and near 0 when they point every way; below minAxialR the direction is unknown.
struct CrossingContext {
    var t: Double
    var crossingMode: Bool
    var reason = ""                // what kept or put the scheduler in crossing mode
    var near = Double.nan
    var angleDeg = Double.nan
    var side = "unknown"
    var aligned: Bool?
    var angleR = Double.nan        // agreement of the runs' directions (1 = identical)
    var truncated = false
}

final class ContextState {
    static let leaveAfterS = 3.0, geometryWindowS = 1.5, buttonConf = 0.40, minAxialR = 0.5, alignedDeg = 20.0

    private(set) var lastEvidenceT = -Double.infinity
    private(set) var lastReason = ""
    private var recent: [CrossingObservation] = []      // present Model 1 runs

    static func axialMean(_ anglesDeg: [Double]) -> (mean: Double, r: Double) {
        let a = anglesDeg.map { 2 * $0 * .pi / 180 }
        let c = a.map(cos).reduce(0, +) / Double(a.count), s = a.map(sin).reduce(0, +) / Double(a.count)
        return (CrossingObserver.pyMod(atan2(s, c) * 180 / .pi / 2 + 90, 180) - 90, hypot(c, s))
    }

    private func evidence(_ t: Double, _ reason: String) {
        (lastEvidenceT, lastReason) = (t, reason)
    }

    func addModel1(_ obs: CrossingObservation) {
        guard obs.present else { return }
        evidence(obs.t, "crosswalk")
        recent.append(obs)
    }

    /// One completed Model 2 run at capture time t: its SignalInterpreter.update result and detections. A signal
    /// observation older than t (a stateAt repeat) never refreshes the hysteresis timer.
    func addModel2(t: Double, signal: SignalObservation?, dets: [SpatialDetection] = []) {
        if let s = signal, s.state == "walk" || s.state == "dont_walk", s.t >= t { evidence(t, "signal") }
        if dets.contains(where: { $0.cls == "aps_button" && $0.conf >= Self.buttonConf }) { evidence(t, "pushbutton") }
    }

    func at(_ t: Double) -> CrossingContext {
        recent.removeAll { t - $0.t > Self.geometryWindowS }
        let mode = t - lastEvidenceT <= Self.leaveAfterS
        var ctx = CrossingContext(t: t, crossingMode: mode, reason: mode ? lastReason : "")
        guard let latest = recent.last else { return ctx }
        let nears = recent.map(\.near).filter { !$0.isNaN }.sorted()
        if !nears.isEmpty { ctx.near = (nears[(nears.count - 1) / 2] + nears[nears.count / 2]) / 2 }
        let angles = recent.map(\.angleDeg).filter { !$0.isNaN }
        if !angles.isEmpty {
            let (mean, r) = Self.axialMean(angles)
            ctx.angleR = r
            if r >= Self.minAxialR {
                ctx.angleDeg = mean
                ctx.aligned = recent.contains { $0.aligned != nil } ? abs(mean) <= Self.alignedDeg : nil
            }
        }
        // Most frequent side; a tie goes to the side of the newest of the tied runs (Python's tie order is not defined)
        let counts = Dictionary(recent.map { ($0.side, 1) }, uniquingKeysWith: +)
        let top = counts.values.max()!
        ctx.side = recent.last { counts[$0.side] == top }!.side
        ctx.truncated = latest.truncated
        return ctx
    }
}
