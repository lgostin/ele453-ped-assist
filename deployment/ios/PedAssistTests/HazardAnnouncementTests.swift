import XCTest
@testable import PedAssist

/// The controlled-demonstration hazard phrases (Drop ahead, Raised surface ahead, Pole ahead) against the shared
/// fixture written by the Python reference (deployment/ios/make_hazard_fixture.py from
/// ped_assist/alerts/hazard_announcements.py): the same gates and per-frame hazards must give the same spoken alerts
/// (message, priority, key, track) and the same silent ones with their reasons.
final class HazardAnnouncementTests: XCTestCase {
    private func hazard(_ d: [String: Any]) -> Hazard {
        let newly = d["newly_eligible"] as! Bool
        return Hazard(trackID: d["track_id"] as! String, source: d["source"] as! String, cls: d["cls"] as! String,
                      classShare: 1, conf: 0.8, box: Box(x1: 600, y1: 1000, x2: 800, y2: 1600), status: "observed",
                      ageS: 0, hits: 5, kind: "upright", contact: "visible", footprint: "box", lateral: (-0.1, 0.1),
                      distance: 3, distanceRange: (2.9, 3.1), far: .nan, distanceM: nil, ttc: .infinity, band: "near",
                      side: "ahead", relevance: 1, relevanceRange: (1, 1), inPath: true, path: "in", certainty: 1,
                      score: 1, duplicateOf: nil, eligible: newly, newlyEligible: newly, notEligible: [])
    }

    func testSharedFixtureFromPython() throws {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "hazard_announcements", withExtension: "json"))
        let root = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let scenarios = root["scenarios"] as! [String: [String: Any]]
        XCTAssertEqual(scenarios.count, 8)
        for (name, sc) in scenarios.sorted(by: { $0.key < $1.key }) {
            var gates = SpeechGates()
            for g in sc["gates"] as! [String] { gates.set(try XCTUnwrap(Capability(rawValue: g)), true) }
            let m = AlertManager(gates: gates)
            for f in sc["frames"] as! [[String: Any]] {
                let t = (f["t"] as! NSNumber).doubleValue
                let before = m.unspoken.count
                let alerts = m.update(t: t, hazards: (f["hazards"] as! [[String: Any]]).map(hazard), frameHeight: 1920,
                                      infra: nil, frameWidth: 1440, crossing: nil)
                let expected = (f["spoken"] as! [[String: Any]]).map {
                    "\($0["message"]!)|\($0["priority"]!)|\($0["key"]!)|\($0["track_id"]!)"
                }
                XCTAssertEqual(alerts.map { "\($0.message)|\($0.priority)|\($0.key)|\($0.trackID ?? "")" }, expected,
                               "\(name) t=\(t)")
                let silent = (f["silent"] as! [[String: Any]]).map { "\($0["track_id"]!)|\($0["reason"]!)" }
                XCTAssertEqual(m.unspoken.dropFirst(before).map { "\($0.trackID)|\($0.reason)" }, silent, "\(name) t=\(t)")
            }
        }
    }
}
