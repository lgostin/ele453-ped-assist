import Foundation

// Swift port of models/hazards/perception/{interface,model3}.py and the image-free part of spatial/frame.py
// (reference: branch feat/model3-integration, eb61ee0; validated against tests/fixtures/model3 by
// PedAssistTests/Model3FixtureTests). Not ported: phase correlation, the ground region and contact profile, the
// vanishing-point horizon and the depth plane (the app gives gravity and pose from ARKit; image motion is optional).
//
// Detector results per source: "ran" with an empty list is evidence (each track counts a miss); "skipped" and
// "failed" are no evidence (no miss). A late result carries its capture time. A hazard that is not reported, or an
// empty hazard list, is never evidence that the path is free. The component never speaks.

struct SourceResult {
    enum Status: String { case ran, skipped, failed }
    var status: Status
    var detections: [SpatialDetection] = []
    var tCapture: Double?                  // capture time of the frame it ran on; nil = this frame
    var error = ""
}

struct Pose {
    var yaw: Double                        // radians, increasing to the right
    var position: (Double, Double)?        // horizontal (x, z), metres
    var valid = true                       // visual-inertial tracking normal
}

struct Model3Input {
    var frameID: Int
    var t: Double
    var results: [(String, SourceResult)]  // ordered: "3a", "3b"; a missing source = skipped
    var width: Double
    var height: Double
    var intrinsics: [Double]?              // fx, fy, cx, cy
    var gravity: [Double]?                 // unit, camera axes x right, y down, z forward
    var pose: Pose?
    var imageShift = (0.0, 0.0)            // image motion since the previous frame (pixels)
    /// Lower bound for the walking-direction sigma (radians); 0 = the Python reference. The live bridge raises it while
    /// the pose is degraded, so a fallback to the device heading is never presented as a reliable walking direction.
    var walkingSigmaFloor = 0.0
}

struct Hazard {
    var trackID: String, source: String, cls: String, classShare: Double, conf: Double, box: Box
    var status: String                     // observed | persisted | predicted
    var ageS: Double, hits: Int
    var kind: String, contact: String, footprint: String
    var lateral: (Double, Double), distance: Double, distanceRange: (Double, Double), far: Double
    var distanceM: Double?                 // metres only with a known camera height
    var ttc: Double, band: String, side: String
    var relevance: Double, relevanceRange: (Double, Double), inPath: Bool, path: String
    var certainty: Double, score: Double
    var duplicateOf: String?
    var eligible: Bool, newlyEligible: Bool, notEligible: [String]
    var meta: GeoMeta?                     // metadata of the last matched detection (Hazard.age_s old), or nil
}

struct Model3Output {
    var frameID: Int
    var t: Double
    var hazards: [Hazard]                  // ranked by score, duplicates removed
    var duplicates: [Hazard]
    var expired: [(trackID: String, cls: String, box: Box, ageS: Double)]   // never "gone", never announced
    var horizon: Horizon
    var walking: (psiDeg: Double, sdDeg: Double, state: String)
    var width = 0.0, height = 0.0, focalRatio = 0.75   // the frame and focal length the output refers to
}

final class Model3Perception {
    // models/hazards/perception/model3.py PARAMS
    let trackConf = 0.25, announceConf = 0.35, maxAge = 1.0, classVotes = 15
    let W: Double, H: Double
    var cfg = SpatialConfig()
    var cameraHeightM: Double?             // a measured camera height gives distances in metres
    private var trackers: [(String, SpatialTracker)] = []   // insertion order, as the Python dict
    private var log: [(Double, Double, Double)] = []
    private let walking = WalkingEstimator()
    private var announced = Set<String>()
    private var nextUID = 1

    init(width: Double, height: Double) {
        W = width
        H = height
    }

    func process(_ f: Model3Input) -> Model3Output {
        var cfg = self.cfg
        if let k = f.intrinsics { cfg.focalRatio = k[0] / max(W, H) }
        let hz0 = f.gravity.map { Geo.horizonFromGravity($0, W, H, cfg) } ?? Geo.priorHorizon(W, H, cfg)
        let pose = f.pose
        let (psi, sd0, wstate) = walking.update(t: f.t, cameraYaw: pose?.yaw, position: pose?.valid == true ? pose?.position : nil)
        let sd = max(sd0, f.walkingSigmaFloor)
        let hz = WalkingEstimator.withWalking(hz0, psi: psi, sd: sd, W, H, cfg)
        SpatialTracking.logMotion(&log, t: f.t, dx: f.imageShift.0, dy: f.imageShift.1)
        let (reported, updated, expired) = track(f, dx: f.imageShift.0, dy: f.imageShift.1)

        let others = reported.map(\.1.det.box)
        var items: [Item] = []
        for (source, tr) in reported {
            let age = f.t - tr.lastT
            let (cls, share) = Self.votedClass(tr)
            let obs = SpatialObserve.observe(cls: cls, conf: tr.det.conf, box: tr.det.box, hz, W, H, cfg, others: others,
                                             trackID: tr.id)
            SpatialTemporal.update(tr, obs, t: f.t, fresh: updated.contains("\(source):\(tr.id)"))
            let cert = SpatialTemporal.certainty(tr, obs, hz, ageS: age)
            items.append(Item(source: source, track: tr, obs: obs, certainty: cert,
                              score: SpatialTemporal.score(obs, tr, certainty: cert, cfg),
                              status: status(tr), age: age, share: share,
                              path: SpatialTemporal.pathState(inPath: tr.inPath, obs.relevanceRange)))
        }
        let (kept, dups) = mergeDuplicates(items)
        let ranked = kept.sorted { a, b in
            let (sa, sb) = ((a.score * 1e9).rounded() / 1e9, (b.score * 1e9).rounded() / 1e9)
            return (-sa, a.source, a.track.id) < (-sb, b.source, b.track.id)
        }
        return Model3Output(frameID: f.frameID, t: f.t, hazards: ranked.map { hazard($0, duplicateOf: nil) },
                            duplicates: dups.map { hazard($0.0, duplicateOf: $0.1) },
                            expired: expired.map { ("\($0.0):\($0.1.id)", Self.votedClass($0.1).0, $0.1.det.box, f.t - $0.1.lastT) },
                            horizon: hz, walking: (psi * 180 / .pi, sd * 180 / .pi, wstate),
                            width: W, height: H, focalRatio: cfg.focalRatio)
    }

    struct Item {
        let source: String, track: SpatialTrack, obs: SpatialObservation, certainty: Double, score: Double
        let status: String, age: Double, share: Double, path: String
    }

    /// spatial/frame.py _track: prediction, per-source association within class groups, re-linking, expiry.
    private func track(_ f: Model3Input, dx: Double, dy: Double)
        -> ([(String, SpatialTrack)], Set<String>, [(String, SpatialTrack)]) {
        for (_, tracker) in trackers { SpatialTracking.predict(tracker, dx: dx, dy: dy, t: f.t) }
        var updated = Set<String>()
        for (source, r) in f.results where r.status == .ran {
            let dets = r.detections.filter { $0.conf >= trackConf }
            let tDet = r.tCapture ?? f.t
            if !trackers.contains(where: { $0.0 == source }) { trackers.append((source, SpatialTracker())) }
            let tracker = trackers.first { $0.0 == source }!.1
            let aligned = Self.suppressDuplicates(SpatialTracking.align(dets, tDet: tDet, log: log))
            // Association within class groups; the original class goes into the track's vote
            var original: [Int: String] = [:]
            let grouped = aligned.map { d -> SpatialDetection in
                var g = d
                g.cls = SpatialClasses.group(d.cls)
                g.uid = nextUID
                original[nextUID] = d.cls
                nextUID += 1
                return g
            }
            tracker.update(grouped, t: tDet)
            SpatialTracking.relink(tracker, t: tDet)
            SpatialTracking.correct(tracker, t: tDet)
            for tr in tracker.tracks where tr.misses == 0 && tr.lastT == tDet {
                updated.insert("\(source):\(tr.id)")
                tr.votes.append((original[tr.det.uid] ?? tr.det.cls, tr.det.conf))
                if tr.votes.count > classVotes { tr.votes.removeFirst() }
            }
        }
        var reported: [(String, SpatialTrack)] = [], expired: [(String, SpatialTrack)] = []
        for (source, tracker) in trackers.sorted(by: { $0.0 < $1.0 }) {
            expired += SpatialTracking.expire(tracker, t: f.t, maxAge: maxAge).map { (source, $0) }
            for tr in tracker.tracks.sorted(by: { $0.id < $1.id }) where tr.hits >= tracker.minHits {
                reported.append((source, tr))
            }
        }
        return (reported, updated, expired)
    }

    /// Confidence-weighted vote over the last 15 detections: (class, share). Ties go to the alphabetically first.
    static func votedClass(_ tr: SpatialTrack) -> (String, Double) {
        guard !tr.votes.isEmpty else { return (tr.cls, 1.0) }
        var total: [String: Double] = [:]
        for (cls, conf) in tr.votes { total[cls, default: 0] += conf }
        var best = ""
        for cls in total.keys.sorted() where best.isEmpty || total[cls]! > total[best]! { best = cls }
        return (best, total[best]! / total.values.reduce(0, +))
    }

    private func status(_ tr: SpatialTrack) -> String {
        if tr.misses == 0 { return "observed" }
        return SpatialClasses.profile(Self.votedClass(tr).0).mobile ? "predicted" : "persisted"
    }

    /// The duplicate rule: IoU >= 0.5, or the smaller box lies >= 80 % inside the larger.
    static func overlapping(_ a: Box, _ b: Box) -> Bool {
        let inter = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
        let smaller = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
        return boxIoU(a, b) >= 0.5 || inter >= 0.8 * smaller
    }

    /// One source's detections without the less confident one of each overlapping same-group pair (stable order).
    static func suppressDuplicates(_ dets: [SpatialDetection]) -> [SpatialDetection] {
        var kept: [SpatialDetection] = []
        let order = dets.indices.sorted { (-dets[$0].conf, $0) < (-dets[$1].conf, $1) }
        for i in order {
            let d = dets[i]
            if !kept.contains(where: { SpatialClasses.group($0.cls) == SpatialClasses.group(d.cls) && overlapping($0.box, d.box) }) {
                kept.append(d)
            }
        }
        return kept
    }

    /// Kept hazards and duplicates of a kept one; the observed, older track keeps the identity.
    private func mergeDuplicates(_ items: [Item]) -> ([Item], [(Item, String)]) {
        var kept: [Item] = [], dups: [(Item, String)] = []
        let order = items.sorted {
            ($0.status != "observed" ? 1 : 0, -$0.track.hits, $0.source, $0.track.id)
                < ($1.status != "observed" ? 1 : 0, -$1.track.hits, $1.source, $1.track.id)
        }
        for it in order {
            if let k = kept.first(where: { SpatialClasses.group($0.obs.cls) == SpatialClasses.group(it.obs.cls)
                                           && Self.overlapping(it.track.det.box, $0.track.det.box) }) {
                dups.append((it, "\(k.source):\(k.track.id)"))
            } else {
                kept.append(it)
            }
        }
        return (kept, dups)
    }

    /// Announcement eligibility, for the shared alert manager (which owns speech, cooldowns and phrases).
    private func hazard(_ it: Item, duplicateOf: String?) -> Hazard {
        let tr = it.track, obs = it.obs, key = "\(it.source):\(tr.id)"
        let confirm = trackers.first { $0.0 == it.source }!.1.minHits
        let checks = [("status", it.status == "observed"), ("confirmed", tr.hits >= confirm), ("path", it.path == "in"),
                      ("confidence", tr.det.conf >= announceConf), ("duplicate", duplicateOf == nil)]
        let failed = checks.filter { !$0.1 }.map(\.0)
        let new = failed.isEmpty && !announced.contains(key)
        if new { announced.insert(key) }
        let metres = cameraHeightM.flatMap { obs.distance.isFinite ? obs.distance * $0 : nil }
        return Hazard(trackID: key, source: it.source, cls: obs.cls, classShare: it.share, conf: tr.det.conf,
                      box: tr.det.box, status: it.status, ageS: it.age, hits: tr.hits, kind: obs.kind,
                      contact: obs.contact, footprint: obs.footprint, lateral: obs.lateral, distance: obs.distance,
                      distanceRange: obs.distanceRange, far: obs.far, distanceM: metres, ttc: tr.ttc, band: obs.band,
                      side: obs.side, relevance: obs.relevance, relevanceRange: obs.relevanceRange, inPath: tr.inPath,
                      path: it.path, certainty: it.certainty, score: it.score, duplicateOf: duplicateOf,
                      eligible: failed.isEmpty, newlyEligible: new, notEligible: failed, meta: tr.det.meta)
    }
}
