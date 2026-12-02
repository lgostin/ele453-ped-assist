import Foundation
import QuartzCore

/// After perception, per processed frame (inference queue): the Models 1 / 2 interpretation ported from Lola's reference
/// (feat/interpretation-m12 at 44d34ab; docs/decisions/2026-11-30-models-1-2-interpretation.md) and the alert manager.
/// A completed Model 1 run gives a CrossingObservation, a completed Model 2 run a SignalObservation; skipped or failed
/// runs add nothing. ContextState holds the crossing mode (read at each frame's capture time by `schedule`, before the
/// frame's models are chosen) and the smoothed crossing direction. The horizon comes from the frame's gravity, the
/// walking direction from Model 3's estimator (WalkingEstimator + PoseFilter, Model3Live's output on this frame) and the
/// ARKit camera yaw carries the signal heads through pans. Pushbuttons keep the shared IoU confirmation (3 hits) for
/// the APS alert. The alert manager reads the signal state between runs with stateAt(t).
final class UnifiedRuntime {
    struct FrameInfo {
        var t: Double
        var width: Double, height: Double
        var focalRatio = 0.75            // fx / max(W, H) from the frame's intrinsics
        var gravity: [Double]?           // unit gravity in canonical camera axes; nil without ARKit tracking
        var cameraYaw: Double?           // ARKit camera yaw (radians, right positive) while tracking is normal
        var tracking = "unknown"
    }

    struct Step {
        var alerts: [Alert] = []
        var crossing = false
        var context: CrossingContext?
        var signal: SignalObservation?             // stateAt(t), nil before the first Model 2 run
        var crossingObservation: CrossingObservation?   // this frame's Model 1 run
        var infra: [InfraTrack] = []
        var interpretationMs = 0.0                 // CrossingObserver + SignalInterpreter + ContextState on this frame
    }

    /// Model 3's walking estimate is reused for this long when Model 3 did not run on a frame (it runs on every
    /// processed frame while LiDAR is on, as in the demo)
    static let walkingMaxAgeS = 0.5

    let alerts = AlertManager()
    private(set) var context = ContextState()
    private(set) var signals = SignalInterpreter()
    private var crossingMode = false
    private var walking: (t: Double, value: Walking)?
    private let infraTracker = SpatialTracker()
    private let roles: [String: String]            // catalog model id -> role ("context", "signals", ...)

    init(roles: [String: String]) {
        self.roles = roles
    }

    /// Fresh interpretation state (a new demo).
    func reset() {
        context = ContextState()
        signals = SignalInterpreter()
        walking = nil
        crossingMode = false
    }

    /// The crossing mode at a frame's capture time, before its models are chosen (scheduler.py decides each frame from
    /// ContextState.at(t)). Returns the Model 1 / Model 2 frame intervals when the mode changed.
    func schedule(t: Double) -> (model1: Int, model2: Int)? {
        let mode = context.at(t).crossingMode
        guard mode != crossingMode else { return nil }
        crossingMode = mode
        return CrossingScheduler.rates(crossing: mode)
    }

    func step(_ f: FrameInfo, outputs: [String: ModelOutput], model3: Model3Output?) -> Step {
        var out = Step()
        let start = CACurrentMediaTime()
        var cfg = SpatialConfig()
        cfg.focalRatio = f.focalRatio
        let hz = f.gravity.map { Geo.horizonFromGravity($0, f.width, f.height, cfg) }
        if let m = model3 {
            walking = (f.t, Walking(psi: m.walking.psiDeg * .pi / 180, sd: m.walking.sdDeg * .pi / 180,
                                    state: m.walking.state, tracking: f.tracking))
        }
        let walk = walking.flatMap { f.t - $0.t <= Self.walkingMaxAgeS ? $0.value : nil } ?? Walking(tracking: f.tracking)
        if case .segmentation(let m)? = outputs.first(where: { roles[$0.key] == "context" })?.value, m.inputSize > 0 {
            let obs = CrossingObserver.observe(m.probability, S: m.inputSize, W: f.width, H: f.height, t: f.t, hz: hz,
                                               cfg: cfg, walking: walk)
            context.addModel1(obs)
            out.crossingObservation = obs
        }
        var infra: [InfraTrack]?
        if case .detections(let dets)? = outputs.first(where: { roles[$0.key] == "signals" })?.value {
            let spatial = dets.map {
                SpatialDetection(cls: $0.cls, conf: Double($0.conf), box: Box(x1: Double($0.box.minX), y1: Double($0.box.minY),
                                                                             x2: Double($0.box.maxX), y2: Double($0.box.maxY)))
            }
            let obs = signals.update(spatial, t: f.t, W: f.width, H: f.height, hz: hz,
                                     crossingDeg: context.at(f.t).angleDeg, walking: walk, cfg: cfg, cameraYaw: f.cameraYaw)
            context.addModel2(t: f.t, signal: obs, dets: spatial)
            infraTracker.update(spatial, t: f.t)
            _ = SpatialTracking.expire(infraTracker, t: f.t, maxAge: 2.0)
            // Confirmed pushbuttons seen on this run (never a stale one)
            infra = infraTracker.tracks.filter { $0.det.cls == "aps_button" && $0.hits >= infraTracker.minHits && $0.lastT == f.t }
                .map { InfraTrack(id: $0.id, cls: $0.det.cls, meanConf: $0.meanConf, box: $0.det.box) }
            out.infra = infra!
        }
        let ctx = context.at(f.t)
        out.signal = signals.last == nil ? nil : signals.stateAt(f.t)
        out.context = ctx
        out.crossing = ctx.crossingMode
        out.interpretationMs = (CACurrentMediaTime() - start) * 1000
        out.alerts = alerts.update(t: f.t, hazards: model3?.hazards, frameHeight: f.height, infra: infra,
                                   frameWidth: f.width, crossing: out.crossingObservation?.present, signal: out.signal)
        return out
    }
}
