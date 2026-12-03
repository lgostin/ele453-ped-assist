import Foundation

// Swift port of ped_assist/tracking/iou_tracker.py and models/hazards/spatial/tracking.py. Ordering follows the
// Python reference exactly (dictionary insertion order, the tuple sort of candidate pairs), so that track ids match.

/// A detection as the spatial step sees it. `uid` stands in for Python object identity (the class vote looks up a
/// track's last detection among this frame's detections).
struct SpatialDetection {
    var cls: String
    var conf: Double
    var box: Box
    var tag = ""
    var uid = 0
    var meta: GeoMeta?                     // geometric metadata of the observation it came from (LiDAR), else nil
}

/// Geometric metadata of a LiDAR observation (interface.GeoDetection at d0bb296): it travels with its own detection
/// into the track (detections are copied whole) and reaches Hazard.meta, never by matching boxes to observations.
struct GeoMeta {
    var heightChangeM: Double              // signed, negative = down
    var footprintM: [(Double, Double)]     // edge band (x right, z forward), gravity-aligned frame at its capture
}

final class SpatialTrack {
    let id: Int
    var cls: String                       // association class (group)
    var det: SpatialDetection
    var hits = 1, misses = 0
    let firstT: Double
    var lastT: Double
    var confHist: [Double]
    // tracking.py meta["motion"]
    var velocity: (Double, Double) = (0, 0)
    var motionT: Double?
    var predicted: Box?
    var matchedT: Double?
    // frame.py meta["votes"] (last 15) and temporal.py meta["spatial"]
    var votes: [(String, Double)] = []
    var history: [(Double, Double)] = []  // (t, 1 / distance), last second, at most 60
    var smoothedRelevance: Double?
    var inPath = false
    var ttc = Double.infinity
    var smoothedDistance = Double.nan

    init(id: Int, det: SpatialDetection, t: Double) {
        self.id = id
        cls = det.cls
        self.det = det
        firstT = t
        lastT = t
        confHist = [det.conf]
    }

    var meanConf: Double { confHist.reduce(0, +) / Double(max(confHist.count, 1)) }
}

func boxIoU(_ a: Box, _ b: Box) -> Double {
    let inter = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    if inter <= 0 { return 0 }
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9)
}

/// IoU tracker with time-based expiry (expire below); greedy matching within a class.
final class SpatialTracker {
    var tracks: [SpatialTrack] = []       // insertion order, as the Python dict
    var minHits = 3
    let iouThresh = 0.3, confWindow = 10
    private var nextID = 1

    func update(_ dets: [SpatialDetection], t: Double) {
        var unmatched = Set(dets.indices)
        var pairs: [(Double, Int, Int)] = []
        for tr in tracks {
            for (j, d) in dets.enumerated() where d.cls == tr.cls {
                let v = boxIoU(tr.det.box, d.box)
                if v >= iouThresh { pairs.append((v, tr.id, j)) }
            }
        }
        // Python: pairs.sort(reverse=True) on (iou, track id, index)
        pairs.sort { ($0.0, $0.1, $0.2) > ($1.0, $1.1, $1.2) }
        var used = Set<Int>()
        for (_, tid, j) in pairs where !used.contains(tid) && unmatched.contains(j) {
            let tr = tracks.first { $0.id == tid }!
            tr.det = dets[j]
            tr.hits += 1
            tr.misses = 0
            tr.lastT = t
            tr.confHist = Array((tr.confHist + [dets[j].conf]).suffix(confWindow))
            used.insert(tid)
            unmatched.remove(j)
        }
        for tr in tracks where !used.contains(tr.id) { tr.misses += 1 }
        for j in unmatched.sorted() {
            tracks.append(SpatialTrack(id: nextID, det: dets[j], t: t))
            nextID += 1
        }
    }

    func remove(_ tr: SpatialTrack) { tracks.removeAll { $0 === tr } }
}

enum SpatialTracking {
    static let relinkDist = 0.5, relinkScale = 2.0, beta = 0.3, logSeconds = 3.0, tentativeMisses = 1

    /// A track started on this frame continues a missed confirmed track of the same class whose predicted box is close.
    static func relink(_ tracker: SpatialTracker, t: Double) {
        let new = tracker.tracks.filter { $0.firstT == t && $0.hits == 1 }
        for tr in new {
            var best: SpatialTrack?, bestD = Double.infinity
            for old in tracker.tracks where old.cls == tr.cls && old.misses != 0 && old.hits >= tracker.minHits {
                let (ok, dist) = close(tr.det.box, old.det.box)
                if ok && dist < bestD { (best, bestD) = (old, dist) }
            }
            if let best {
                best.det = tr.det
                best.misses = 0
                best.lastT = t
                best.hits += 1
                best.confHist = Array((best.confHist + [tr.det.conf]).suffix(tracker.confWindow))
                tracker.remove(tr)
            }
        }
    }

    static func close(_ a: Box, _ b: Box) -> (Bool, Double) {
        let (wa, ha, wb, hb) = (a.x2 - a.x1, a.y2 - a.y1, b.x2 - b.x1, b.y2 - b.y1)
        let dist = hypot(a.cx - b.cx, (a.y1 + a.y2) / 2 - (b.y1 + b.y2) / 2) / max(hypot(wa, ha), hypot(wb, hb))
        let scale = max(wa / max(wb, 1e-6), wb / max(wa, 1e-6), ha / max(hb, 1e-6), hb / max(ha, 1e-6))
        return (dist < relinkDist && scale < relinkScale, dist)
    }

    /// Every box moves by the camera motion and, for mobile classes, by its own image velocity.
    static func predict(_ tracker: SpatialTracker, dx: Double, dy: Double, t: Double) {
        for tr in tracker.tracks {
            if tr.motionT == nil { tr.motionT = tr.lastT }
            let dt = t - tr.motionT!
            let (vx, vy) = SpatialClasses.profile(tr.cls).mobile ? tr.velocity : (0, 0)
            tr.det.box = tr.det.box.moved(dx + vx * dt, dy + vy * dt)
            tr.det.uid = 0                          // a new object in Python (dataclasses.replace)
            tr.motionT = t
            tr.predicted = tr.det.box
        }
    }

    /// After matching: velocity update from the residual of the bottom centre (the contact point).
    static func correct(_ tracker: SpatialTracker, t: Double) {
        for tr in tracker.tracks where tr.motionT != nil && tr.lastT == t && tr.misses == 0 {
            let dt = t - (tr.matchedT ?? tr.firstT)
            tr.matchedT = t
            guard dt > 0, let p = tr.predicted else { continue }
            let rx = (tr.det.box.x1 + tr.det.box.x2 - p.x1 - p.x2) / 2, ry = tr.det.box.y2 - p.y2
            tr.velocity = (tr.velocity.0 + beta * rx / dt, tr.velocity.1 + beta * ry / dt)
        }
    }

    /// Drops tracks older than maxAge and tentative tracks after a miss; returns the confirmed ones that expired.
    static func expire(_ tracker: SpatialTracker, t: Double, maxAge: Double) -> [SpatialTrack] {
        var expired: [SpatialTrack] = []
        for tr in tracker.tracks {
            let tentative = tr.hits < tracker.minHits
            if t - tr.lastT > maxAge || (tentative && tr.misses > tentativeMisses) {
                tracker.remove(tr)
                if !tentative { expired.append(tr) }
            }
        }
        return expired
    }

    /// Cumulative camera image motion (t, x, y), kept for logSeconds.
    static func logMotion(_ log: inout [(Double, Double, Double)], t: Double, dx: Double, dy: Double) {
        let (x, y) = log.last.map { ($0.1, $0.2) } ?? (0, 0)
        log.append((t, x + dx, y + dy))
        while let first = log.first, first.0 < t - logSeconds { log.removeFirst() }
    }

    /// Detections made on the frame at tDet moved into the current frame by the camera motion since.
    static func align(_ dets: [SpatialDetection], tDet: Double, log: [(Double, Double, Double)]) -> [SpatialDetection] {
        guard let last = log.last, tDet < last.0 else { return dets }
        let then = log.last { $0.0 <= tDet } ?? log[0]
        return dets.map { var d = $0; d.box = d.box.moved(last.1 - then.1, last.2 - then.2); return d }
    }
}
