import Foundation

/// Swift port of models/signals/signal_state.py (feat/interpretation-m12, 44d34ab): the state of each pedestrian
/// signal head over time and which head the user should follow. Replaces the scaffold's IoU confirmation and 15-run
/// vote. Inputs are completed Model 2 runs only, in capture time; a skipped, failed or delayed run adds nothing.
/// State of one head from its observations in the last windowS seconds, tested in this order:
///   dont_walk  >= 2 stop observations in the window, or a flashing hand (stop and none alternating)
///   walk       the newest observation is go, and the go runs since the last stop / conflict / countdown-only span
///              >= minGoSpanS over >= minGoRuns runs, are >= 70 % of the sightings since then, and that last blocking
///              observation is older than walkClearS
///   unknown    seen in the window, but neither rule holds
/// Relevant head: bearings from the walking direction; the target is Model 1's crossing direction when known, else
/// the walking direction. The closest head within maxBearingDeg wins (ties: lower id); another head within the
/// ambiguity window whose state differs makes the result unknown. A head that was DON'T WALK within windowS and is not
/// seen now is "held": never followed, but still a DON'T WALK rival. ped_go means the signal shows WALK, nothing more.
struct SignalObservation {
    var t: Double                    // capture time of the latest completed Model 2 run
    var state = "none"               // walk | dont_walk | unknown | none (no head in view)
    var flashing = false
    var countdown = false
    var headID: Int?
    var bearingDeg = Double.nan      // relevant head, relative to the walking direction (right positive)
    var heads = 0
    var reason = ""
    var walkingState = "unknown"
    var perHead: [Int: (state: String, bearingDeg: Double)] = [:]
}

final class SignalInterpreter {
    static let decisionConf = 0.40, windowS = 1.2, minGoSpanS = 0.3, minGoRuns = 2, walkClearS = 0.6,
               flashWindowS = 2.5, maxBearingDeg = 35.0, ambiguousDeg = 10.0, maxRunAgeS = 1.5

    let tracker = HeadTracker()
    private(set) var last: SignalObservation?
    private var lastYaw: Double?
    private var lastDontWalk: [Int: Double] = [:]     // head id -> time of its latest DON'T WALK

    /// (state, flashing, countdown) of one head at time t (the time of the latest completed run).
    static func headState(_ history: [HeadObservation], t: Double) -> (String, Bool, Bool) {
        let win = history.filter { t - $0.t <= windowS }
        let seen = win.filter { $0.obs != "none" }
        let countdown = win.contains { $0.countdown }
        let lastBlock = history.filter { ["stop", "conflict", "countdown"].contains($0.obs) }.map(\.t).max() ?? -.infinity
        // Flashing hand: stop and none alternate (US flashing DON'T WALK blinks at about 1 Hz); only while it lasts
        let flash = history.filter { t - $0.t <= flashWindowS && ($0.obs == "stop" || $0.obs == "none") }.map(\.obs)
        let changes = zip(flash, flash.dropFirst()).filter { $0 != $1 }.count
        let flashing = flash.filter { $0 == "stop" }.count >= 2 && changes >= 3 && t - lastBlock <= 1.0
        if win.filter({ $0.obs == "stop" }).count >= 2 || flashing { return ("dont_walk", flashing, countdown) }
        let gos = seen.filter { $0.obs == "go" && $0.t > lastBlock }
        let after = seen.filter { $0.t > lastBlock }
        let fresh = history.last?.obs == "go"
        if fresh && t - lastBlock > walkClearS && gos.count >= minGoRuns && gos.last!.t - gos[0].t >= minGoSpanS
            && Double(gos.count) >= 0.7 * Double(after.count) {
            return ("walk", false, countdown)
        }
        return (seen.isEmpty ? "none" : "unknown", false, countdown)
    }

    /// A direction at angle psi from the camera axis has its vanishing point at u = f tan(psi) / cos(theta).
    static func cameraBearingDeg(_ centre: (Double, Double), _ hz: Horizon, _ W: Double, _ H: Double,
                                 _ cfg: SpatialConfig) -> Double {
        var level = hz
        level.heading = 0
        let u = Geo.imageToHorizon(centre.0, centre.1, level, W, H).u
        return atan(u * cos(Geo.pitch(hz, W, H, cfg)) / Geo.focalPx(W, H, cfg)) * 180 / .pi
    }

    /// Moves the tracked heads as the camera turned right by dYaw radians since the last run.
    private func rotateHeads(_ dYaw: Double, _ hz: Horizon, _ W: Double, _ H: Double, _ cfg: SpatialConfig) {
        var level = hz
        level.heading = 0
        let k = Geo.focalPx(W, H, cfg) / cos(Geo.pitch(hz, W, H, cfg))
        tracker.move { cx, cy in
            let (u, v) = Geo.imageToHorizon(cx, cy, level, W, H)
            let b = atan(u / k) - dYaw
            return abs(b) >= 85 * .pi / 180 ? nil : Geo.horizonToImage(k * tan(b), v, level, W, H)
        }
    }

    /// One completed Model 2 run. dets: canonical frame pixels at the detector floor (0.25, NMS 0.45); the 0.40
    /// decision threshold is applied here. hz: horizon from gravity (nil: level-camera prior). crossingDeg: Model 1's
    /// smoothed crossing direction (nan when unknown). cameraYaw: ARKit camera yaw (radians, right positive) while
    /// tracking is normal, else nil; used only to carry the head boxes through a pan.
    func update(_ dets: [SpatialDetection], t: Double, W: Double, H: Double, hz: Horizon?, crossingDeg: Double,
                walking: Walking, cfg: SpatialConfig, cameraYaw: Double?) -> SignalObservation {
        let hz = hz ?? Geo.priorHorizon(W, H, cfg)
        if let yaw = cameraYaw, let previous = lastYaw {
            let d = WalkingEstimator.wrap(yaw - previous)
            if abs(d) > 1e-9 { rotateHeads(d, hz, W, H, cfg) }
        }
        lastYaw = cameraYaw
        let heads = tracker.update(dets.filter { $0.conf >= Self.decisionConf }, t: t)
        var obs = SignalObservation(t: t, heads: heads.count, walkingState: walking.state)
        let target = crossingDeg.isNaN ? 0 : crossingDeg
        let window = crossingDeg.isNaN ? max(Self.ambiguousDeg, walking.sd * 180 / .pi) : Self.ambiguousDeg
        let psiDeg = walking.psi * 180 / .pi
        var cands: [(dist: Double, id: Int, state: String, flashing: Bool, countdown: Bool, bearing: Double)] = []
        var held: [(dist: Double, id: Int)] = []
        for h in heads {
            let (state, flashing, countdown) = Self.headState(h.history, t: t)
            let b = Self.cameraBearingDeg(h.centre, hz, W, H, cfg) - psiDeg
            if state == "dont_walk" {
                lastDontWalk[h.id] = t
            } else if state == "none" && t - (lastDontWalk[h.id] ?? -.infinity) <= Self.windowS {
                // Recently DON'T WALK, not seen now: not followed, but still a DON'T WALK rival
                obs.perHead[h.id] = ("held", b)
                if abs(b - target) <= Self.maxBearingDeg { held.append((abs(b - target), h.id)) }
                continue
            }
            obs.perHead[h.id] = (state, b)
            if state != "none" && abs(b - target) <= Self.maxBearingDeg {
                cands.append((abs(b - target), h.id, state, flashing, countdown, b))
            }
        }
        if cands.isEmpty {
            obs.state = obs.perHead.values.contains { $0.state != "none" } ? "unknown" : "none"
            obs.reason = obs.state == "none" ? "no head" : !held.isEmpty ? "recent DON'T WALK not seen"
                : "no head towards the crossing"
            last = obs
            return obs
        }
        cands.sort { ($0.dist, $0.id) < ($1.dist, $1.id) }
        let best = cands[0]
        obs.headID = best.id
        obs.bearingDeg = best.bearing
        let rivals = cands.dropFirst().map { ($0.dist, $0.state) } + held.map { ($0.dist, "dont_walk") }
        if rivals.contains(where: { $0.0 - best.dist <= window && $0.1 != best.state }) {
            obs.state = "unknown"
            obs.reason = "competing heads disagree"
        } else {
            (obs.state, obs.flashing, obs.countdown) = (best.state, best.flashing, best.countdown)
        }
        last = obs
        return obs
    }

    /// What the alert manager reads between runs: the latest observation, downgraded to unknown once no Model 2 run
    /// has completed for maxRunAgeS (a stale WALK is never repeated). Its t stays the run's time, so it is never fresh
    /// evidence for the crossing mode.
    func stateAt(_ t: Double) -> SignalObservation {
        guard var obs = last else { return SignalObservation(t: t, reason: "no Model 2 run yet") }
        if t - obs.t > Self.maxRunAgeS && obs.state != "none" {
            obs.state = "unknown"
            obs.flashing = false
            obs.reason = "stale: no recent Model 2 run"
        }
        return obs
    }
}
