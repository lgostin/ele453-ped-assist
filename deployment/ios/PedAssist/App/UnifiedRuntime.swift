import Foundation

/// After perception, per processed frame (inference queue): Model 2's detections are confirmed by the shared IoU
/// tracker (3 hits, as ped_assist/tracking requires before anything can alert), Model 1's crosswalk fraction and the
/// confirmed signals drive the crossing scheduler, and the alert manager turns Model 3's hazards and the infrastructure
/// into alerts. Model 1 / 2 parts are idle until those models are bundled (Lola's checkpoints).
/// INTEGRATION SCAFFOLD for Models 1 / 2: the IoU confirmation of Model 2 and the crosswalk-presence test stand in for
/// Lola's spatial / temporal interpretation of her models and are replaced by a port of her reference implementation
/// when it arrives; do not extend them here (team decision 2026-11-30).
final class UnifiedRuntime {
    struct Step {
        var alerts: [Alert] = []
        var rates: (model1: Int, model2: Int)?     // new frame intervals when the crossing mode changed
        var crossing = false
        var infra: [InfraTrack] = []
    }

    let alerts = AlertManager()
    private(set) var scheduler = CrossingScheduler()
    private let infraTracker = SpatialTracker()
    private let roles: [String: String]            // catalog model id -> role ("context", "signals", ...)

    init(roles: [String: String]) {
        self.roles = roles
    }

    func step(t: Double, width: Double, height: Double, outputs: [String: ModelOutput], model3: Model3Output?) -> Step {
        var out = Step()
        var fraction: Double?
        if case .segmentation(let m)? = outputs.first(where: { roles[$0.key] == "context" })?.value {
            fraction = m.crosswalkFraction
        }
        var infra: [InfraTrack]?
        if case .detections(let dets)? = outputs.first(where: { roles[$0.key] == "signals" })?.value {
            infraTracker.update(dets.map {
                SpatialDetection(cls: $0.cls, conf: Double($0.conf), box: Box(x1: Double($0.box.minX), y1: Double($0.box.minY),
                                                                             x2: Double($0.box.maxX), y2: Double($0.box.maxY)))
            }, t: t)
            _ = SpatialTracking.expire(infraTracker, t: t, maxAge: 2.0)
            // Confirmed and seen on this run (never a stale signal)
            infra = infraTracker.tracks.filter { $0.hits >= infraTracker.minHits && $0.lastT == t }
                .map { InfraTrack(id: $0.id, cls: $0.det.cls, meanConf: $0.meanConf, box: $0.det.box) }
            out.infra = infra!
        }
        if scheduler.update(t: t, crosswalkFraction: fraction, infra: infra) {
            out.rates = (scheduler.model1Every, scheduler.model2Every)
        }
        out.crossing = scheduler.crossing
        out.alerts = alerts.update(t: t, hazards: model3?.hazards, frameHeight: height, infra: infra, frameWidth: width,
                                   crossing: fraction.map { $0 >= scheduler.presenceFraction })
        return out
    }
}
