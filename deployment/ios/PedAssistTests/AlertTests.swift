import XCTest
@testable import PedAssist

/// The phrase whitelist against Python's, and the alert rules on synthetic Model 3 / Model 2 inputs: announce only
/// observed, confirmed, in-path, non-duplicate hazards, once per track; nothing from stale, uncertain, duplicate or
/// expired hazards; no phrase for classes without an agreed one; signal vote and APS preference as manager.py.
final class AlertTests: XCTestCase {
    /// Every switchable gate on: the alert rules as they were before the gates (SpeechGateTests covers the gates)
    static var allGates: SpeechGates {
        var g = SpeechGates()
        for c in Capability.allCases { g.set(c, true) }
        return g
    }

    func testPhrasesEqualPythonWhitelist() throws {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "alerts_allowed_messages", withExtension: "json"))
        let py = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        XCTAssertEqual(Phrases.allowed, Set(py["allowed"] as! [String]))
        XCTAssertEqual(Set(Phrases.bannedWords), Set(py["banned_words"] as! [String]))
        for m in Phrases.allowed { XCTAssertFalse(Phrases.bannedWords.contains { m.lowercased().contains($0) }, m) }
    }

    private func hazard(_ id: String, _ cls: String, source: String = "3a", status: String = "observed", path: String = "in",
                        side: String = "ahead", eligible: Bool? = nil, newly: Bool = false, duplicateOf: String? = nil,
                        boxHeight: Double = 600) -> Hazard {
        let ok = eligible ?? (status == "observed" && path == "in" && duplicateOf == nil)
        return Hazard(trackID: id, source: source, cls: cls, classShare: 1, conf: 0.8,
                      box: Box(x1: 600, y1: 1000, x2: 800, y2: 1000 + boxHeight), status: status, ageS: 0, hits: 5,
                      kind: "upright", contact: "visible", footprint: "box", lateral: (-0.1, 0.1), distance: 3,
                      distanceRange: (2.9, 3.1), far: .nan, distanceM: nil, ttc: .infinity, band: "near", side: side,
                      relevance: 1, relevanceRange: (1, 1), inPath: path == "in", path: path, certainty: 1, score: 1,
                      duplicateOf: duplicateOf, eligible: ok, newlyEligible: newly, notEligible: [])
    }

    private func step(_ m: AlertManager, _ t: Double, _ hazards: [Hazard]? = nil, infra: [InfraTrack]? = nil) -> [String] {
        let out = m.update(t: t, hazards: hazards, frameHeight: 1920, infra: infra, frameWidth: 1440, crossing: nil)
        for a in out { XCTAssert(Phrases.isAllowed(a.message), a.message) }
        return out.map(\.message)
    }

    func testPersonAnnouncedOnceOnlyWhenEligible() {
        let m = AlertManager(gates: Self.allGates)
        XCTAssertEqual(step(m, 0, [hazard("3a:1", "person", status: "persisted")]), [])
        XCTAssertEqual(step(m, 0.1, [hazard("3a:1", "person", path: "uncertain")]), [])
        XCTAssertEqual(step(m, 0.2, [hazard("3a:1", "person", duplicateOf: "3a:2")]), [])
        XCTAssertEqual(step(m, 0.3, [hazard("3a:1", "person")]), ["Person ahead"])
        XCTAssertEqual(step(m, 5.0, [hazard("3a:1", "person")]), [], "once per track")
        // A stale track never produces "moved"; an observed position out of the path does
        XCTAssertEqual(step(m, 5.1, [hazard("3a:1", "person", status: "persisted", path: "out", side: "left")]), [])
        XCTAssertEqual(step(m, 5.2, [hazard("3a:1", "person", path: "out", side: "left")]),
                       ["Previously detected person moved left"])
    }

    func testVehiclesByDirectionFromFreshObservationsOnly() {
        let m = AlertManager(gates: Self.allGates)
        XCTAssertEqual(step(m, 0, [hazard("3a:4", "vehicle", status: "predicted", side: "left")]), [])
        XCTAssertEqual(step(m, 0.1, [hazard("3a:4", "vehicle", path: "out", side: "left", boxHeight: 50)]), [], "tiny / far")
        XCTAssertEqual(step(m, 0.2, [hazard("3a:4", "vehicle", path: "out", side: "left")]), ["Vehicle detected to your left"])
        XCTAssertEqual(step(m, 0.3, [hazard("3a:4", "vehicle", path: "out", side: "left")]), [])
        XCTAssertEqual(step(m, 5.0, [hazard("3a:4", "vehicle", side: "ahead")]), ["Vehicle detected ahead"])
    }

    func testCrowdAndUnspokenClasses() {
        let m = AlertManager(gates: Self.allGates)
        let people = (1...4).map { hazard("3a:\($0)", "person") }
        XCTAssertEqual(step(m, 0, people), ["Crowded area ahead"])
        // Level changes, obstacles and stairs have no agreed phrase: never spoken, counted for the developer view
        // With their gates on, a LiDAR drop and a pole have the demonstration phrases; 3A stairs stays visual only
        XCTAssertEqual(step(m, 1, [hazard("lidar:1", "elevation_drop", source: "lidar", newly: true), hazard("3a:9", "pole", newly: true),
                                   hazard("3a:8", "stairs", newly: true)]), ["Drop ahead", "Pole ahead"])
        XCTAssertEqual(m.unspoken.map(\.cls), ["stairs"])
    }

    func testSignalAnnouncedFromInterpretedStateAndApsPreference() {
        let m = AlertManager(gates: Self.allGates)
        func step(_ t: Double, _ s: SignalObservation?, infra: [InfraTrack]? = nil) -> [String] {
            m.update(t: t, hazards: nil, frameHeight: 1920, infra: infra, frameWidth: 1440, crossing: nil, signal: s)
                .map(\.message)
        }
        // A fresh decided state is announced once (logged; the speaker never speaks it) and is crossing evidence
        XCTAssertEqual(step(0, SignalObservation(t: 0, state: "walk")), ["Crossing ahead", "Pedestrian walk signal detected"])
        XCTAssertEqual(step(0.1, SignalObservation(t: 0, state: "walk")), [], "a repeat of the same run says nothing")
        XCTAssertEqual(step(0.2, SignalObservation(t: 0.2, state: "dont_walk", flashing: true)), ["Don't walk signal detected"])
        // A stale state reads as unknown (SignalInterpreter.stateAt): the uncertainty phrase, never a stale WALK
        XCTAssertEqual(step(2.0, SignalObservation(t: 0.2, state: "unknown", reason: "stale: no recent Model 2 run")),
                       ["Unable to confidently determine pedestrian signal state"])
        // A confirmed pushbutton is preferred: no signal announcement within 2 s of it
        let m2 = AlertManager(gates: Self.allGates)
        let button = InfraTrack(id: 3, cls: "aps_button", meanConf: 0.7, box: Box(x1: 1100, y1: 900, x2: 1200, y2: 1000))
        let said = m2.update(t: 0, hazards: nil, frameHeight: 1920, infra: [button], frameWidth: 1440, crossing: nil,
                             signal: SignalObservation(t: 0, state: "walk")).map(\.message)
        XCTAssert(said.contains("Pedestrian button detected ahead right"))
        XCTAssertFalse(said.contains("Pedestrian walk signal detected"))
    }

    func testSpeakerOrderAgeAndWhitelist() {
        let s = Speaker()
        s.push([Alert(t: 0, priority: 3, message: "Person ahead", key: "person"),
                Alert(t: 0, priority: 0, message: "Vehicle detected ahead", key: "vehicle:ahead"),
                Alert(t: 0, priority: 0, message: "The road is clear", key: "bad")])
        XCTAssertEqual(s.refused, 1)
        XCTAssertEqual(s.tick(t: 0.1)?.message, "Vehicle detected ahead", "priority first")
        XCTAssertNil(s.tick(t: 0.5), "still speaking")
        XCTAssertNil(s.tick(t: 2.0), "older than 1.5 s: dropped")
    }

    func testSignalAlertsLoggedButNeverSpoken() {
        let s = Speaker()
        s.speechOn = true
        s.push([Alert(t: 0, priority: 1, message: "Pedestrian walk signal detected", key: "signal:walk")])
        XCTAssertEqual(s.tick(t: 0.1)?.message, "Pedestrian walk signal detected", "logged for the developer view")
        XCTAssertEqual(s.withheld, 1, "not spoken while Model 2 is validated")
        XCTAssertFalse(Speaker.signalSpeech)
    }

    func testCrossingModeHysteresisAndRates() {
        XCTAssert(CrossingScheduler.rates(crossing: false) == (10, 30))
        XCTAssert(CrossingScheduler.rates(crossing: true) == (6, 4))
        let rt = UnifiedRuntime(roles: [:])
        XCTAssertNil(rt.schedule(t: 0), "starts in normal mode")
        rt.context.addModel1(CrossingObservation(t: 1, present: true, fraction: 0.02))
        XCTAssert(rt.schedule(t: 1.03)! == (6, 4), "one present Model 1 run enters crossing mode")
        XCTAssertNil(rt.schedule(t: 3.9), "held 3 s after the last evidence")
        XCTAssert(rt.schedule(t: 4.1)! == (10, 30))
        // Model 2's fallback run finds a pushbutton (>= 0.40): crossing mode again; a stale signal never refreshes it
        rt.context.addModel2(t: 5, signal: nil, dets: [SpatialDetection(cls: "aps_button", conf: 0.5,
                                                                        box: Box(x1: 0, y1: 0, x2: 10, y2: 10))])
        XCTAssert(rt.schedule(t: 5.03)! == (6, 4))
        rt.context.addModel2(t: 9, signal: SignalObservation(t: 5, state: "dont_walk"))
        XCTAssert(rt.schedule(t: 8.1)! == (10, 30), "a repeat of an older run is not fresh evidence")
    }
}
