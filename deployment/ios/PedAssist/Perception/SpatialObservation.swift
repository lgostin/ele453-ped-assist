import Foundation

// Swift port of models/hazards/spatial/observation.py (box footprint; the ground-region contact profile needs the
// image and is not ported). The same box is also placed under the horizon moved by -/+ one sigma and with the walking
// direction at both ends of its uncertainty interval (and at the object's own bearing when inside); the spread of
// distances and relevances is reported. A missed or absent detection is never evidence of a free path.

struct SpatialObservation {
    var cls: String
    var contact: String            // visible | truncated | occluded | elevated | above_horizon | off_ground
    var distance: Double           // camera heights to the contact point; nan if unknown
    var lateral: (Double, Double)  // footprint (left, right), camera heights
    var relevance: Double
    var side: String               // left | ahead | right
    var band: String               // near | mid | far | unknown
    var conf: Double
    var trackID: Int
    var kind: String
    var far = Double.nan           // flat objects: far edge (box top)
    var distanceRange = (Double.nan, Double.nan)
    var relevanceRange = (0.0, 1.0)
    var footprint = "box"
}

enum SpatialObserve {
    static func contactState(_ box: Box, _ H: Double, _ cfg: SpatialConfig, _ others: [Box], _ kind: String) -> String {
        if kind == "elevated" { return "elevated" }
        if box.y2 >= H * (1 - cfg.edgeMargin) { return "truncated" }
        for o in others {
            // Another box that covers this box's bottom edge and stands lower may hide its true contact point. The
            // box itself never qualifies (its bottom is not strictly inside), as in the reference.
            let overlap = max(0.0, min(box.x2, o.x2) - max(box.x1, o.x1))
            if o.y1 < box.y2 && box.y2 < o.y2 && o.y2 > box.y2 + 0.01 * H && overlap >= 0.3 * (box.x2 - box.x1) {
                return "occluded"
            }
        }
        return "visible"
    }

    /// Distance (bottom centre), lateral footprint of the bottom corners and relevance; nan / 0.5 above the horizon.
    static func place(_ box: Box, _ hz: Horizon, _ W: Double, _ H: Double, _ cfg: SpatialConfig)
        -> (dist: Double, lateral: (Double, Double), relevance: Double, gap: Double) {
        let lats = [Geo.groundPosition(box.x1, box.y2, hz, W, H, cfg).X, Geo.groundPosition(box.x2, box.y2, hz, W, H, cfg).X]
        let dist = Geo.groundPosition(box.cx, box.y2, hz, W, H, cfg).Z
        let finite = lats.filter { !$0.isNaN }
        if dist.isNaN || finite.isEmpty { return (.nan, (.nan, .nan), 0.5, .nan) }
        let lo = finite.min()!, hi = finite.max()!
        let k = cfg.corridorHalfWidth
        let gap = max(0.0, lo - k, -k - hi)
        return (dist, (lo, hi), 1.0 - min(gap / cfg.pathMargin, 1.0), gap)
    }

    static func observe(cls: String, conf: Double, box: Box, _ hz: Horizon, _ W: Double, _ H: Double,
                        _ cfg: SpatialConfig, others: [Box], trackID: Int) -> SpatialObservation {
        let kind = SpatialClasses.profile(cls).kind
        var contact = contactState(box, H, cfg, others, kind)
        let base = place(box, hz, W, H, cfg)
        let sigma = Geo.horizonSigma(hz, W, H, cfg)
        var variants: [Horizon] = sigma > 0 ? [-sigma, sigma].map { var v = hz; v.y += $0; return v } : []
        if hz.headingSD > 0 {
            let psi = Geo.yaw(hz, W, H, cfg), sd = hz.headingSD
            var level = hz
            level.heading = 0
            let (X, Z) = Geo.groundPosition(box.cx, box.y2, level, W, H, cfg)
            let beta = X.isFinite ? atan2(X, Z) : psi
            for a in [psi - sd, psi + sd, min(max(beta, psi - sd), psi + sd)] {
                var v = hz
                v.heading = Geo.headingFor(hz, min(max(a, -1.4), 1.4), W, H, cfg)
                variants.append(v)
            }
        }
        let alt = variants.map { place(box, $0, W, H, cfg) }
        let dists = [base.dist] + alt.map(\.dist)
        let rels = [base.relevance] + alt.map(\.relevance)
        let finiteDists = dists.filter { !$0.isNaN }
        let distRange = (finiteDists.min() ?? .nan, dists.contains { $0.isNaN } ? Double.infinity : dists.max()!)
        var obs = SpatialObservation(cls: cls, contact: contact, distance: base.dist, lateral: base.lateral,
                                     relevance: base.relevance, side: "", band: "", conf: conf, trackID: trackID,
                                     kind: kind, distanceRange: distRange, relevanceRange: (rels.min()!, rels.max()!))
        if base.dist.isNaN {
            // No ground contact below the horizon: only the bearing is known, so relevance stays undecided
            obs.contact = contact == "elevated" ? contact : "above_horizon"
            obs.relevance = 0.5
            obs.side = Geo.imageToHorizon(box.cx, box.y2, hz, W, H).u < 0 ? "left" : "right"
            obs.band = "unknown"
            return obs
        }
        if kind == "flat" {
            obs.far = Geo.groundPosition(box.cx, box.y1, hz, W, H, cfg).Z
            // A ground patch cannot reach above the horizon: the horizon or the view is wrong
            if obs.far.isNaN { contact = "off_ground" }
        }
        obs.contact = contact
        let k = cfg.corridorHalfWidth
        obs.side = base.gap == 0 ? "ahead" : (base.lateral.1 < -k ? "left" : "right")
        obs.band = base.dist < cfg.near ? "near" : (base.dist < cfg.mid ? "mid" : "far")
        return obs
    }
}
