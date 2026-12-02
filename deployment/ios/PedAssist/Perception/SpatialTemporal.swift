import Foundation

// Swift port of models/hazards/spatial/temporal.py and walking.py.
// Inverse distance q = 1 / d: a least-squares line through the (t, q) of the last second gives q_mean at the mean time
// and the slope dq/dt there; time to contact tau(t) = q_mean / (dq/dt) - (t - t_mean), distance at constant speed
// d(t) = (1 - (t - t_mean) slope / q_mean) / q_mean. Walking direction relative to the camera: psi = psi_w - psi_c,
// from the camera's horizontal displacement over the last second (visual-inertial pose), held while standing still.

enum SpatialTemporal {
    static let contactFactor = ["visible": 1.0, "truncated": 0.8, "occluded": 0.6, "elevated": 0.5,
                                "above_horizon": 0.3, "off_ground": 0.3]
    static let window = 1.0, history = 60, alpha = 0.5, enter = 0.6, leave = 0.3, minPoints = 4, minSpan = 0.3,
               tauRef = 3.0, matureHits = 5.0, staleHalfLife = 0.5

    /// (t_mean, q_mean, dq/dt) of the least-squares line through (t, 1/d), or nil with too little history.
    static func fit(_ hist: [(Double, Double)]) -> (Double, Double, Double)? {
        guard hist.count >= minPoints, hist.last!.0 - hist[0].0 >= minSpan else { return nil }
        let tMean = hist.map(\.0).reduce(0, +) / Double(hist.count)
        let qMean = hist.map(\.1).reduce(0, +) / Double(hist.count)
        var sxy = 0.0, sxx = 0.0
        for (t, q) in hist { sxy += (t - tMean) * (q - qMean); sxx += (t - tMean) * (t - tMean) }
        let slope = sxy / sxx
        return qMean > 0 ? (tMean, qMean, slope) : nil
    }

    /// Smoothed relevance with hysteresis, time to contact and distance at time t, kept on the track.
    static func update(_ tr: SpatialTrack, _ obs: SpatialObservation, t: Double, fresh: Bool) {
        if tr.smoothedRelevance == nil { tr.smoothedRelevance = obs.relevance }
        if fresh && obs.distance.isFinite && obs.distance > 0 {
            tr.history.append((t, 1 / obs.distance))
            if tr.history.count > history { tr.history.removeFirst() }
        }
        while let first = tr.history.first, first.0 < t - window { tr.history.removeFirst() }
        var rel = tr.smoothedRelevance!
        rel += alpha * (obs.relevance - rel)
        tr.smoothedRelevance = rel
        // Entering the path needs more evidence than staying in it, so the state does not flicker
        tr.inPath = rel >= enter || (tr.inPath && rel > leave)
        let f = fit(tr.history)
        if let (tMean, value, slope) = f, slope > 0 {
            tr.ttc = max(value / slope - (t - tMean), 0)
        } else {
            tr.ttc = .infinity
        }
        if obs.distance.isFinite, let (tMean, value, slope) = f {
            tr.smoothedDistance = max((1 - (t - tMean) * slope / value) / value, 0)
        } else {
            tr.smoothedDistance = obs.distance
        }
    }

    static func certainty(_ tr: SpatialTrack, _ obs: SpatialObservation, _ hz: Horizon, ageS: Double) -> Double {
        let geometry = contactFactor[obs.contact]! * (0.6 + 0.4 * hz.conf)
        return tr.meanConf * geometry * min(1.0, Double(tr.hits) / matureHits) * pow(0.5, ageS / staleHalfLife)
    }

    static func score(_ obs: SpatialObservation, _ tr: SpatialTrack, certainty: Double, _ cfg: SpatialConfig) -> Double {
        let d = tr.smoothedDistance
        let proximity = d.isFinite ? min(1.0, cfg.near / max(d, 1e-6)) : 0.5
        let approach = tr.ttc > 0 && tr.ttc < .infinity ? min(1.0, tauRef / tr.ttc) : 0
        return SpatialClasses.profile(obs.cls).weight * (tr.smoothedRelevance ?? 0) * max(proximity, approach)
            * (0.5 + 0.5 * certainty)
    }

    /// in | out | uncertain: the hysteresis decision stands only when the whole relevance range agrees with it.
    static func pathState(inPath: Bool, _ range: (Double, Double)) -> String {
        inPath ? (range.0 > leave ? "in" : "uncertain") : (range.1 < enter ? "out" : "uncertain")
    }
}

/// walking.py: the walking direction relative to the camera (psi, sigma) and its state.
final class WalkingEstimator {
    static let window = 1.0, minSpeed = 0.3, average = 3.0, positionNoise = 0.03, minSD = 2.0 * .pi / 180,
               unknownSD = 25.0 * .pi / 180, neverWalkedSD = 45.0 * .pi / 180, rateBaseline = 0.3, hold = 10.0,
               grow = 1.0 * .pi / 180
    private var samples: [(t: Double, yaw: Double?, pos: (Double, Double)?)] = []
    private var walkYaw: Double?, walkT: Double?, walkSD: Double?
    private var chords: [(Double, Double)] = []
    private var rate = 0.0

    static func wrap(_ a: Double) -> Double {
        let x = (a + .pi).truncatingRemainder(dividingBy: 2 * .pi)
        return (x < 0 ? x + 2 * .pi : x) - .pi             // Python % takes the sign of the divisor
    }

    private func fromDisplacement(t: Double) -> (Double, Double)? {
        let withPos = samples.compactMap { s in s.pos.map { (s.t, $0) } }.filter { $0.0 >= t - Self.window }
        guard withPos.count >= 2 else { return nil }
        let (t0, p0) = withPos[0], (t1, p1) = withPos[withPos.count - 1]
        let disp = (p1.0 - p0.0, p1.1 - p0.1)
        let dist = hypot(disp.0, disp.1)
        if t1 - t0 < 0.5 * Self.window || dist / (t1 - t0) < Self.minSpeed { return nil }
        let sd = max(Self.minSD, 2.0.squareRoot() * Self.positionNoise / dist)
        let chord = atan2(disp.0, disp.1)
        // Turn rate from chords rateBaseline apart (smoothed); the chord's lag of half a window is added back
        chords.append((t, chord))
        while chords.count > 1 && chords[1].0 <= t - Self.rateBaseline { chords.removeFirst() }
        let (tOld, old) = chords[0]
        if t - tOld >= 0.5 * Self.rateBaseline { rate += 0.2 * (Self.wrap(chord - old) / (t - tOld) - rate) }
        let correction = rate * (t1 - t0) / 2
        return (Self.wrap(chord + correction), sd + abs(correction) / 2)
    }

    /// (psi, sigma) in radians and the state walking | stationary | assumed | unknown.
    func update(t: Double, cameraYaw: Double?, position: (Double, Double)?) -> (Double, Double, String) {
        samples.append((t, cameraYaw, position))
        while let s = samples.first, s.t < t - max(Self.window, Self.average) { samples.removeFirst() }
        if let yaw = cameraYaw, position != nil {
            if let (w, sd) = fromDisplacement(t: t) {
                (walkYaw, walkSD, walkT) = (w, sd, t)
                return (Self.wrap(w - yaw), sd, "walking")
            }
            if let w = walkYaw, let wt = walkT, let wsd = walkSD, t - wt <= Self.hold {
                return (Self.wrap(w - yaw), wsd + Self.grow * (t - wt), "stationary")
            }
            chords.removeAll()
            rate = 0
        }
        let yaws = samples.compactMap(\.yaw)
        if let yaw = cameraYaw, !yaws.isEmpty {
            // Circular mean and spread of the recent camera yaw
            let c = yaws.map(cos).reduce(0, +) / Double(yaws.count), s = yaws.map(sin).reduce(0, +) / Double(yaws.count)
            let spread = max(-2 * log(max(hypot(c, s), 1e-9)), 0).squareRoot()
            let psi = Self.wrap(atan2(s, c) - yaw)
            if position != nil { return (psi, Self.neverWalkedSD, "unknown") }
            return (psi, max(Self.minSD, spread), "assumed")
        }
        return (0, Self.unknownSD, "unknown")
    }

    /// The horizon with the walking direction (relative to the camera, clipped to +/- 80 degrees) and its sigma.
    static func withWalking(_ hz: Horizon, psi: Double, sd: Double, _ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Horizon {
        var out = hz
        out.heading = Geo.headingFor(hz, min(max(psi, -80 * .pi / 180), 80 * .pi / 180), W, H, cfg)
        out.headingSD = sd
        return out
    }
}
