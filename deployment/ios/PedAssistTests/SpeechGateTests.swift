import XCTest
@testable import PedAssist

/// Runtime speech gates (SpeechGates): every capability off by default, each gate independent of the others (a
/// disabled one changes no announcement state or cooldown), and pedestrian signal speech hard-disabled whatever the
/// gates and the speech toggle say.
final class SpeechGateTests: XCTestCase {
    private func hazard(_ id: String, _ cls: String, source: String = "3a", newly: Bool = false) -> Hazard {
        Hazard(trackID: id, source: source, cls: cls, classShare: 1, conf: 0.8,
               box: Box(x1: 600, y1: 1000, x2: 800, y2: 1600), status: "observed", ageS: 0, hits: 5,
               kind: "upright", contact: "visible", footprint: "box", lateral: (-0.1, 0.1), distance: 3,
               distanceRange: (2.9, 3.1), far: .nan, distanceM: nil, ttc: .infinity, band: "near", side: "ahead",
               relevance: 1, relevanceRange: (1, 1), inPath: true, path: "in", certainty: 1, score: 1,
               duplicateOf: nil, eligible: true, newlyEligible: newly, notEligible: [])
    }

    private static let walk = InfraTrack(id: 1, cls: "ped_go", meanConf: 0.8, box: Box(x1: 600, y1: 300, x2: 700, y2: 400))
    private static let button = InfraTrack(id: 3, cls: "aps_button", meanConf: 0.7,
                                           box: Box(x1: 1100, y1: 900, x2: 1200, y2: 1000))

    /// Every trigger the alert manager knows, over 3 s: Model 1 crosswalk, Model 2 signal and button tracks, 3A people
    /// and vehicles and obstacles, 3B surface damage and LiDAR level changes. Returns the alerts' capabilities.
    private func everything(_ gates: SpeechGates) -> (Set<Capability>, AlertManager) {
        let m = AlertManager(gates: gates)
        var said = Set<Capability>()
        for i in 0..<24 {
            let t = Double(i) * 0.125
            let hazards = [hazard("3a:1", "person", newly: i == 0), hazard("3a:2", "vehicle"),
                           hazard("3a:3", "pole", newly: i == 0), hazard("3b:1", "surface_damage", source: "3b", newly: i == 0),
                           hazard("lidar:1", "elevation_drop", source: "lidar", newly: i == 0)]
            for a in m.update(t: t, hazards: hazards, frameHeight: 1920, infra: i < 12 ? [Self.walk] : [Self.button],
                              frameWidth: 1440, crossing: true) {
                XCTAssert(Phrases.isAllowed(a.message), a.message)
                said.insert(a.capability)
            }
        }
        return (said, m)
    }

    func testEverythingOffByDefault() {
        let gates = SpeechGates()
        for c in Capability.allCases { XCTAssertFalse(gates.allows(c), c.rawValue) }
        XCTAssertEqual(SpeechGates.fromArguments(["PedAssist", "-demo"]), gates, "no launch argument: all off")
        let (said, m) = everything(gates)
        XCTAssert(said.isSubset(of: [.signal]), "at most the (never spoken) signal log is produced: \(said)")
        XCTAssert(m.unspoken.allSatisfy { $0.reason == "gate off" })
    }

    func testEachGateEnablesOnlyItself() {
        for c in SpeechGates.switchable {
            var gates = SpeechGates()
            gates.set(c, true)
            XCTAssertEqual(SpeechGates.switchable.filter { gates.allows($0) }, [c], "\(c) enables nothing else")
            let (said, m) = everything(gates)
            // Capabilities without an agreed phrase stay silent even when on: listed as such, never spoken
            XCTAssertEqual(said.subtracting([.signal]), c.hasAgreedPhrase ? [c] : [], c.rawValue)
            let unspoken = Dictionary(uniqueKeysWithValues: m.unspoken.map { ($0.cls, $0.reason) })
            for (cls, gate) in [("pole", Capability.model3aObstacles), ("surface_damage", .model3bSurfaceDamage),
                                ("elevation_drop", .lidarLevelChange)] {
                let on = cls == "surface_damage" ? "class not selected for speech" : "no agreed phrase"
                XCTAssertEqual(unspoken[cls], gate == c ? on : "gate off", "\(c): \(cls)")
            }
        }
    }

    func testDisabledGateNeverTakesAnotherGatesCooldown() {
        var gates = SpeechGates()
        gates.set(.model1Crosswalk, true)
        let m = AlertManager(gates: gates)
        // Model 2 sees a crossing first, while its gate is off: it must not start the 20 s "Crossing ahead" cooldown
        XCTAssertEqual(m.update(t: 0, hazards: nil, frameHeight: 1920, infra: [Self.walk], frameWidth: 1440, crossing: nil)
            .filter { $0.capability != .signal }.map(\.message), [])
        XCTAssertEqual(m.update(t: 1, hazards: nil, frameHeight: 1920, infra: nil, frameWidth: 1440, crossing: true)
            .map(\.capability), [.model1Crosswalk])
    }

    func testSignalSpeechIsHardDisabled() {
        var gates = SpeechGates()
        for c in Capability.allCases { gates.set(c, true) }
        XCTAssertFalse(gates.allows(.signal), "set(.signal, true) has no effect")
        XCTAssertFalse(SpeechGates.fromArguments(["-speech-gates", "signal,model2-crossing"]).allows(.signal))
        XCTAssertEqual(gates.describe(.signal), "HARD-DISABLED (logged, never spoken)")
        let s = Speaker()
        s.speechOn = true
        s.gates = gates
        for (i, (base, key)) in [("walk", "signal:walk"), ("dont_walk", "signal:dont_walk"),
                                 ("signal_unknown", "signal_unknown")].enumerated() {
            s.push([Alert(t: Double(i) * 5, priority: 1, message: Phrases.render(base), key: key, capability: .signal)])
            XCTAssertNotNil(s.tick(t: Double(i) * 5 + 0.1), "logged")
        }
        XCTAssertEqual(s.withheld, 3, "never spoken, even with speech and every gate on")
        XCTAssertEqual(s.gated, 0)
    }

    func testSpeakerHonoursTheGates() {
        let s = Speaker()
        s.speechOn = true
        s.push([Alert(t: 0, priority: 3, message: "Person ahead", key: "person", capability: .model3aPeopleVehicles)])
        XCTAssertEqual(s.tick(t: 0.1)?.message, "Person ahead", "logged")
        XCTAssertEqual(s.gated, 1, "not spoken: its gate is off")
        var gates = SpeechGates()
        gates.set(.model3aPeopleVehicles, true)
        s.gates = gates
        s.push([Alert(t: 5, priority: 3, message: "Person ahead", key: "person", capability: .model3aPeopleVehicles)])
        XCTAssertNotNil(s.tick(t: 5.1))
        XCTAssertEqual(s.gated, 1, "spoken now")
    }

    /// The audit's selection (2026-12-01): only 3A person and vehicle, the obstacle candidate pole and LiDAR drops /
    /// rises may ever be spoken; every other class stays visual only even with every gate on.
    func testSpokenClassesFollowTheAuditSelection() {
        var gates = SpeechGates()
        for c in Capability.allCases { gates.set(c, true) }
        let m = AlertManager(gates: gates)
        var said: [String] = []
        for i in 0..<3 {
            let hazards = [hazard("3a:7", "two_wheeler"), hazard("3a:8", "bollard", newly: i == 0),
                           hazard("3a:9", "pole", newly: i == 0), hazard("3a:10", "stairs", newly: i == 0),
                           hazard("3b:2", "surface_damage", source: "3b", newly: i == 0),
                           hazard("lidar:2", "elevation_rise", source: "lidar", newly: i == 0)]
            said += m.update(t: Double(i), hazards: hazards, frameHeight: 1920, infra: nil, frameWidth: 1440,
                             crossing: nil).map(\.message)
        }
        XCTAssertEqual(said, [], "a two-wheeler is not a selected class; the others have no agreed phrase")
        let reasons = Dictionary(uniqueKeysWithValues: m.unspoken.map { ($0.cls, $0.reason) })
        XCTAssertEqual(reasons, ["bollard": "class not selected for speech", "pole": "no agreed phrase",
                                 "stairs": "class not selected for speech", "surface_damage": "class not selected for speech",
                                 "elevation_rise": "no agreed phrase"])
        XCTAssertEqual(m.update(t: 5, hazards: [hazard("3a:11", "vehicle")], frameHeight: 1920, infra: nil,
                                frameWidth: 1440, crossing: nil).map(\.message), ["Vehicle detected ahead"])
        XCTAssertEqual(gates.describe(.model3aObstacles), "on for pole, but no agreed phrase: silent")
        XCTAssertEqual(gates.describe(.model3bSurfaceDamage), "on (no class selected for speech): silent")
        XCTAssertEqual(gates.describe(.model3aPeopleVehicles), "ON for person, vehicle (spoken when speech is on)")
    }

    func testLaunchArgumentsAndHazardMapping() {
        let g = SpeechGates.fromArguments(["-speech-gates", "model1-crosswalk,lidar-level-change,bogus"])
        XCTAssertEqual(SpeechGates.switchable.filter { g.allows($0) }, [.model1Crosswalk, .lidarLevelChange])
        XCTAssertEqual(Capability.hazard(source: "3a", cls: "two_wheeler"), .model3aPeopleVehicles)
        XCTAssertEqual(Capability.hazard(source: "3a", cls: "stairs"), .model3aObstacles)
        XCTAssertEqual(Capability.hazard(source: "3b", cls: "surface_damage"), .model3bSurfaceDamage)
        XCTAssertEqual(Capability.hazard(source: "lidar", cls: "elevation_rise"), .lidarLevelChange)
    }
}
