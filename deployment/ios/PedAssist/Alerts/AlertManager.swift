import Foundation

struct Alert: Equatable {
    var t: Double
    var priority: Int                      // lower = spoken first
    var message: String                    // always one of Phrases.allowed
    var key: String                        // dedup / cooldown key, e.g. "vehicle:left"
    var trackID: String?
    var capability = Capability.signal     // the gate it needs; unset means hard-disabled (fails closed)
}

/// A confirmed Model 2 track (signals, APS pushbuttons): seen on at least 3 runs, as the shared IoU tracker requires.
struct InfraTrack {
    var id: Int, cls: String, meanConf: Double, box: Box
}

/// The unified alert manager: ped_assist/alerts/manager.py (priorities, cooldowns, APS preference, signal vote) with
/// Model 3's hazards gated as docs/decisions/0008 section 7 agreed: a hazard is announced only once per track, when it
/// is announcement-eligible (observed now, confirmed, path "in", not a duplicate); never from a persisted, predicted,
/// uncertain, duplicate or expired hazard; "person moved" only from an observed position out of the path. Hazards
/// without an agreed phrase (obstacles, stairs, LiDAR level changes, surface damage) are not spoken; they are listed in
/// `unspoken` for the developer view until the team agrees phrases for them. Nothing is ever said about an absence.
/// Deterministic: the same inputs and timestamps give the same alerts.
/// Speech gates (SpeechGates, all off by default): a trigger of a disabled capability is ignored before it changes
/// any announcement state or cooldown, so a disabled gate never affects another one. Pedestrian signal alerts are
/// still produced for the developer log and are never spoken (Speaker).
final class AlertManager {
    static let priority = ["vehicle": 0, "walk": 1, "dont_walk": 1, "signal_unknown": 1, "aps": 1,
                           "crossing_ahead": 2, "crowd": 2, "person": 3, "person_moved": 4]
    static let cooldownS = ["crossing_ahead": 20.0, "aps": 6.0, "signal_unknown": 8.0, "vehicle": 4.0, "person": 4.0,
                            "crowd": 10.0, "person_moved": 3.0, "walk": 0.0, "dont_walk": 0.0]
    // 3A's vehicle classes and COCO's (the baseline); Model 2 v1 renamed the signal classes (ADR 0007)
    static let vehicles: Set = ["vehicle", "two_wheeler", "car", "bus", "truck", "motorcycle", "bicycle"]
    static let walkClasses: Set = ["ped_walk", "ped_go"], dontClasses: Set = ["ped_dont_walk", "ped_stop"]
    static let crossingClasses = walkClasses.union(dontClasses).union(["aps_button", "crosswalk"])
    // AlertConfig defaults of manager.py
    let vehicleMinProx = 0.06, crowdCount = 4, apsMinConf = 0.45, signalMinConf = 0.40, signalWindow = 15,
        signalAgree = 0.7, apsGraceS = 2.0

    private var lastSaid: [String: Double] = [:]
    private var votes: [String] = []
    private(set) var signalState = "none"          // none / walk / dont_walk / unknown
    private var lastApsT = -1e9
    private var vehicleDir: [String: String] = [:], apsDir: [Int: String] = [:]
    private var announcedPeople: Set<String> = [], announcedOther: Set<String> = []
    private(set) var unspoken: [(t: Double, trackID: String, cls: String, reason: String)] = []
    private var gates: SpeechGates
    private let gatesLock = NSLock()

    init(gates: SpeechGates = SpeechGates()) {
        self.gates = gates
    }

    /// Thread-safe: the panel changes gates on the main thread, update() runs on the inference queue.
    func setGates(_ g: SpeechGates) {
        gatesLock.lock()
        gates = g
        gatesLock.unlock()
    }

    private func currentGates() -> SpeechGates {
        gatesLock.lock()
        defer { gatesLock.unlock() }
        return gates
    }

    /// One step. hazards: Model 3's output on this frame (nil = no new output); infra: confirmed Model 2 tracks when
    /// Model 2 ran on this frame (nil = it did not run: no signal vote); crossing: Model 1 crosswalk presence when it ran.
    func update(t: Double, hazards: [Hazard]?, frameHeight: Double, infra: [InfraTrack]?, frameWidth: Double,
                crossing: Bool?) -> [Alert] {
        var out: [Alert] = []
        let g = currentGates()
        // One phrase, two sources: each trigger counts only while its own gate is on
        let byModel1 = crossing == true && g.allows(.model1Crosswalk)
        let byModel2 = infra?.contains(where: { Self.crossingClasses.contains($0.cls) }) == true && g.allows(.model2Crossing)
        if byModel1 || byModel2 {
            emit(&out, t, "crossing_ahead", "crossing_ahead", capability: byModel1 ? .model1Crosswalk : .model2Crossing)
        }
        if let infra {
            let buttons = infra.filter { $0.cls == "aps_button" && $0.meanConf >= apsMinConf }
            if let b = buttons.max(by: { area($0.box) < area($1.box) }) {
                lastApsT = t                                   // APS preference for the (never spoken) signal state
                if g.allows(.model2Pushbutton) {
                    let d = direction(b.box, frameWidth)
                    if apsDir[b.id] != d {                     // new button or direction changed
                        apsDir[b.id] = d
                        lastSaid["aps:\(d)"] = nil
                    }
                    emit(&out, t, "aps", "aps:\(d)", track: "signals:\(b.id)", dir: d, capability: .model2Pushbutton)
                }
            }
            if t - lastApsT > apsGraceS { signal(infra, &out, t) }
        }
        if let hazards { hazardAlerts(hazards, frameHeight, &out, t, g) }
        return out
    }

    private func hazardAlerts(_ hazards: [Hazard], _ H: Double, _ out: inout [Alert], _ t: Double, _ g: SpeechGates) {
        if g.allows(.model3aPeopleVehicles) { peopleAndVehicles(hazards, H, &out, t, g) }
        // Eligible hazards without an agreed phrase: listed for the developer view, never spoken
        for h in hazards where h.newlyEligible && h.cls != "person" && !Self.vehicles.contains(h.cls)
            && !announcedOther.contains(h.trackID) {
            announcedOther.insert(h.trackID)
            let c = Capability.hazard(source: h.source, cls: h.cls)
            let reason = !g.allows(c) ? "gate off" : !g.allows(c, cls: h.cls) ? "class not selected for speech"
                : "no agreed phrase"
            unspoken.append((t, h.trackID, h.cls, reason))
            if unspoken.count > 50 { unspoken.removeFirst() }
        }
    }

    /// Person, crowd, person moved and vehicle, for the classes selected for speech (SpeechGates.spokenClasses):
    /// a two-wheeler, for example, stays visual only.
    private func peopleAndVehicles(_ hazards: [Hazard], _ H: Double, _ out: inout [Alert], _ t: Double, _ g: SpeechGates) {
        let c = Capability.model3aPeopleVehicles
        for v in hazards where Self.vehicles.contains(v.cls) && g.allows(c, cls: v.cls) && v.status == "observed"
            && v.duplicateOf == nil {
            // Vehicle direction alerts as in manager.py (not path-gated), from fresh observations only
            guard (v.box.y2 - v.box.y1) / H >= vehicleMinProx, vehicleDir[v.trackID] != v.side else { continue }
            vehicleDir[v.trackID] = v.side
            emit(&out, t, "vehicle", "vehicle:\(v.side)", track: v.trackID, dir: v.side, capability: c)
        }
        let people = g.allows(c, cls: "person") ? hazards.filter { $0.cls == "person" } : []
        let inPath = people.filter { $0.status == "observed" && $0.path == "in" && $0.duplicateOf == nil }
        if inPath.count >= crowdCount {
            emit(&out, t, "crowd", "crowd", capability: c)
        } else {
            for p in people where p.eligible && !announcedPeople.contains(p.trackID) {
                announcedPeople.insert(p.trackID)
                emit(&out, t, "person", "person", track: p.trackID, capability: c)
            }
            for p in people where announcedPeople.contains(p.trackID) && p.status == "observed" && p.path == "out"
                && p.side != "ahead" {
                announcedPeople.remove(p.trackID)
                emit(&out, t, "person_moved", "person_moved:\(p.trackID)", track: p.trackID, side: p.side, capability: c)
            }
        }
    }

    /// manager.py _signal: a vote per Model 2 run; commit to WALK / DON'T WALK only with a full window and >= 70 %.
    /// Scaffold pending Lola's reference. Open for joint review: the fixed 15-observation window counts Model 2 runs,
    /// about 1.5 s in crossing mode (7.5 Hz) but several seconds or more at 1 Hz, so a signal can be announced late
    /// (docs/decisions/2026-11-30-ios-alerts-and-scheduler.md). Unchanged until reviewed with her.
    private func signal(_ infra: [InfraTrack], _ out: inout [Alert], _ t: Double) {
        let walk = infra.contains { Self.walkClasses.contains($0.cls) && $0.meanConf >= signalMinConf }
        let dont = infra.contains { Self.dontClasses.contains($0.cls) && $0.meanConf >= signalMinConf }
        let weak = infra.contains { Self.walkClasses.contains($0.cls) || Self.dontClasses.contains($0.cls) }
        votes.append(walk && dont ? "conflict" : walk ? "walk" : dont ? "dont_walk" : weak ? "weak" : "none")
        if votes.count > signalWindow { votes.removeFirst() }
        let n = votes.count, seen = n - votes.filter { $0 == "none" }.count
        var state = "none"
        if seen > 0 {
            let w = votes.filter { $0 == "walk" }.count, d = votes.filter { $0 == "dont_walk" }.count
            let (top, count) = w >= d ? ("walk", w) : ("dont_walk", d)
            state = Double(count) >= signalAgree * Double(n) ? top : "unknown"
            if n < signalWindow && state != "unknown" { return }   // a full window before committing to a state
        }
        if state != signalState {
            signalState = state
            if state == "walk" || state == "dont_walk" {
                emit(&out, t, state, "signal:\(state)", capability: .signal)
            } else if state == "unknown" && seen >= n / 2 {
                emit(&out, t, "signal_unknown", "signal_unknown", capability: .signal)
            }
        } else if state == "unknown" && seen >= n / 2 {
            emit(&out, t, "signal_unknown", "signal_unknown", capability: .signal)
        }
    }

    private func emit(_ out: inout [Alert], _ t: Double, _ base: String, _ key: String, track: String? = nil,
                      dir: String = "", side: String = "", capability: Capability) {
        guard t - (lastSaid[key] ?? -1e9) >= Self.cooldownS[base, default: 3] else { return }
        lastSaid[key] = t
        out.append(Alert(t: t, priority: Self.priority[base]!, message: Phrases.render(base, dir: dir, side: side),
                         key: key, trackID: track, capability: capability))
    }

    /// Image thirds of the box centre (geometry/image_zones.direction).
    private func direction(_ b: Box, _ W: Double) -> String {
        let u = (b.x1 + b.x2) / 2 / W
        return u < 1.0 / 3 ? "left" : (u > 2.0 / 3 ? "right" : "ahead")
    }

    private func area(_ b: Box) -> Double { (b.x2 - b.x1) * (b.y2 - b.y1) }
}
