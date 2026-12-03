import Foundation

/// Swift port of models/signals/heads.py (feat/interpretation-m12, 44d34ab): pedestrian signal heads followed across
/// Model 2 runs independently of their state. The shared IoU tracker matches one class at a time, so a head changing
/// from ped_go to ped_stop would restart exactly when its state matters; here boxes are matched by the distance
/// between centres in units of the head's size, which also works for small far boxes at 1 Hz.
/// Every completed run adds one observation per known head: go, stop, conflict (both in one head), countdown (only
/// the countdown lit) or none (not detected). A countdown box near a go / stop box sets that head's countdown flag.
struct HeadObservation {
    let t: Double
    let obs: String                // go | stop | conflict | countdown | none
    let conf: Double
    let countdown: Bool
}

struct SignalHead {
    let id: Int
    var box: Box
    let firstT: Double
    var lastSeenT: Double
    var history: [HeadObservation]

    var size: Double { max(box.x2 - box.x1, box.y2 - box.y1, 1.0) }
    var centre: (Double, Double) { ((box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2) }
}

enum SignalHeads {
    static let signalClasses = ["ped_go": "go", "ped_stop": "stop"]
    static let countdownClass = "ped_countdown"
    static let matchDist = 1.0       // centre distance / head size for a match between runs
    static let countdownDist = 2.5   // a countdown box this close (in head sizes) belongs to the head
    static let maxAgeS = 2.0         // a head unseen for longer is dropped (one dark phase of a flashing hand)
    static let historyS = 3.0        // observations older than this are never used by the state rules

    static func centreDist(_ b: Box, _ head: Box) -> Double {
        let size = max(head.x2 - head.x1, head.y2 - head.y1, 1.0)
        return hypot((b.x1 + b.x2) / 2 - (head.x1 + head.x2) / 2, (b.y1 + b.y2) / 2 - (head.y1 + head.y2) / 2) / size
    }

    /// Detections of one run -> (box, obs, conf, countdown) per head. Overlapping go and stop boxes are one head in
    /// conflict; countdown boxes attach to the nearest group within countdownDist, else form a countdown-only head.
    static func groupRun(_ dets: [SpatialDetection]) -> [(box: Box, obs: String, conf: Double, countdown: Bool)] {
        var groups: [(box: Box, obs: String, conf: Double, countdown: Bool)] = []
        // Highest confidence first; equal confidences keep their order (Python's sort is stable)
        let signals = dets.enumerated().filter { signalClasses[$0.element.cls] != nil }
            .sorted { ($0.element.conf, $1.offset) > ($1.element.conf, $0.offset) }.map(\.element)
        for d in signals {
            let state = signalClasses[d.cls]!
            if let i = groups.firstIndex(where: { centreDist(d.box, $0.box) < 0.5 }) {
                if groups[i].obs != state { groups[i].obs = "conflict" }
            } else {
                groups.append((d.box, state, d.conf, false))
            }
        }
        for d in dets where d.cls == countdownClass {
            var best: (Double, Int)?
            for (i, g) in groups.enumerated() {
                let dist = centreDist(d.box, g.box)
                if dist < countdownDist && (best == nil || dist < best!.0) { best = (dist, i) }
            }
            if let (_, i) = best {
                groups[i].countdown = true
            } else {
                groups.append((d.box, "countdown", d.conf, true))
            }
        }
        return groups
    }
}

/// heads.py HeadTracker. Heads are kept in id order (Python's dict insertion order).
final class HeadTracker {
    private(set) var heads: [SignalHead] = []
    private var nextID = 1

    func update(_ dets: [SpatialDetection], t: Double) -> [SignalHead] {
        let groups = SignalHeads.groupRun(dets)
        var pairs: [(Double, Int, Int)] = []          // (distance, head id, group index), closest first
        for h in heads {
            for (j, g) in groups.enumerated() {
                let d = SignalHeads.centreDist(g.box, h.box)
                if d < SignalHeads.matchDist { pairs.append((d, h.id, j)) }
            }
        }
        pairs.sort { $0 < $1 }
        var usedHeads = Set<Int>(), usedGroups = Set<Int>()
        for (_, hid, j) in pairs where !usedHeads.contains(hid) && !usedGroups.contains(j) {
            let g = groups[j], k = heads.firstIndex { $0.id == hid }!
            heads[k].box = g.box
            heads[k].lastSeenT = t
            heads[k].history.append(HeadObservation(t: t, obs: g.obs, conf: g.conf, countdown: g.countdown))
            usedHeads.insert(hid)
            usedGroups.insert(j)
        }
        // Known heads not seen on this completed run: dropped after maxAgeS, otherwise a "none" observation
        heads.removeAll { !usedHeads.contains($0.id) && t - $0.lastSeenT > SignalHeads.maxAgeS }
        for k in heads.indices where !usedHeads.contains(heads[k].id) {
            heads[k].history.append(HeadObservation(t: t, obs: "none", conf: 0, countdown: false))
        }
        for (j, g) in groups.enumerated() where !usedGroups.contains(j) {
            heads.append(SignalHead(id: nextID, box: g.box, firstT: t, lastSeenT: t,
                                    history: [HeadObservation(t: t, obs: g.obs, conf: g.conf, countdown: g.countdown)]))
            nextID += 1
        }
        for k in heads.indices { heads[k].history.removeAll { t - $0.t > SignalHeads.historyS } }
        return heads
    }

    /// Moves every head's box by f(centre) -> new centre (the yaw compensation of SignalInterpreter).
    func move(_ f: (Double, Double) -> (Double, Double)?) {
        for k in heads.indices {
            let (cx, cy) = heads[k].centre
            if let (x, y) = f(cx, cy) { heads[k].box = heads[k].box.moved(x - cx, y - cy) }
        }
    }
}
