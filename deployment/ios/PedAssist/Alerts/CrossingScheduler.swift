import Foundation

/// Provisional Model 1 / Model 2 rates (team decision 2026-11-30, subject to Lola's confirmation and a device
/// benchmark): Model 1 3 Hz normally and 5 Hz during a crossing, Model 2 1 Hz normally and 8 Hz during a crossing.
/// Rates are whole camera frames (30 fps), like 3A / 3B, so 8 Hz becomes every 4th frame (7.5 Hz). Model 3 and the
/// LiDAR rates are not touched. ADR 0004: deterministic for given inputs and timestamps.
/// Crossing mode (the hysteresis is open in ARCHITECTURE.md section 5; these values are proposals): entered on
/// crossing evidence (Model 1 crosswalk fraction >= presenceFraction, or a confirmed Model 2 signal or pushbutton),
/// left holdS after the last evidence. Model 2's periodic run is the fallback for a crossing Model 1 missed.
struct CrossingScheduler {
    static let model1Every = (normal: 10, crossing: 6)
    static let model2Every = (normal: 30, crossing: 4)
    var presenceFraction = 0.005           // Model 1 presence threshold of Lola's evaluation (pixel fraction)
    var holdS = 3.0
    private(set) var crossing = false
    private var lastEvidence = -1e9

    /// Returns true when the mode changed (the caller then sets the new rates).
    mutating func update(t: Double, crosswalkFraction: Double?, infra: [InfraTrack]?) -> Bool {
        if let f = crosswalkFraction, f >= presenceFraction { lastEvidence = t }
        if infra?.contains(where: { AlertManager.crossingClasses.contains($0.cls) }) == true { lastEvidence = t }
        let now = t - lastEvidence <= holdS
        defer { crossing = now }
        return now != crossing
    }

    var model1Every: Int { crossing ? Self.model1Every.crossing : Self.model1Every.normal }
    var model2Every: Int { crossing ? Self.model2Every.crossing : Self.model2Every.normal }
}
