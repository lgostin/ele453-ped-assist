import XCTest
@testable import PedAssist

/// PoseFilter against the Python reference (Fixtures/pose_filter, made by deployment/ios/make_pose_fixtures.py from
/// pose_filter.py at 7710b4e), composed with the walking estimate as in model3_ios_eval.pose_for (mode "degraded"):
/// position = filtered, valid while not degraded.
final class PoseFilterTests: XCTestCase {
    static let cases = ["single_jump", "consecutive_jumps", "normal_walking", "running", "turning", "stopping",
                        "recovery", "arm_swing"]

    func testFixturesReplayExactly() throws {
        let bundle = Bundle(for: Self.self)
        for name in Self.cases {
            let url = try XCTUnwrap(bundle.url(forResource: name, withExtension: "json"), "fixture \(name) not bundled")
            let data = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            let pf = PoseFilter(), walking = WalkingEstimator()
            var bad: [String] = []
            for (i, s) in (data["samples"] as! [[String: Any]]).enumerated() {
                let p = (s["position"] as! [Double]), e = s["expected"] as! [String: Any]
                let t = s["t"] as! Double
                let (q, jump) = pf.update(t: t, position: (p[0], p[1]))
                let degraded = pf.degraded(t: t)
                let (psi, sd, state) = walking.update(t: t, cameraYaw: s["yaw"] as? Double, position: degraded ? nil : q)
                let eq = e["position"] as! [Double], w = e["walking"] as! [String: Any]
                if abs(q.0 - eq[0]) > 1e-9 || abs(q.1 - eq[1]) > 1e-9 { bad.append("\(i) position \(q) != \(eq)") }
                if jump != (e["rejected"] as! Bool) || degraded != (e["degraded"] as! Bool) || pf.rejected != (e["count"] as! Int) {
                    bad.append("\(i) rejected / degraded / count \(jump) \(degraded) \(pf.rejected) != \(e)")
                }
                if state != (w["state"] as! String) || abs(psi * 180 / .pi - (w["psi_deg"] as! Double)) > 1e-6
                    || abs(sd * 180 / .pi - (w["sd_deg"] as! Double)) > 1e-6 {
                    bad.append("\(i) walking \(state) \(psi * 180 / .pi) \(sd * 180 / .pi) != \(w)")
                }
            }
            print("POSE FIXTURE \(name): \(bad.isEmpty ? "ok" : "\(bad.count) mismatches")")
            XCTAssert(bad.isEmpty, "\(name): " + bad.prefix(5).joined(separator: "; "))
        }
    }

    func testDegradedPoseWidensTheWalkingSigma() {
        // Beyond the reference: while degraded, the live bridge raises sigma to at least 25 degrees
        let comp = Model3Perception(width: 640, height: 360)
        var input = Model3Input(frameID: 0, t: 0, results: [], width: 640, height: 360, intrinsics: nil, gravity: [0, 1, 0],
                                pose: Pose(yaw: 0.1, position: (0, 0), valid: false))
        XCTAssertEqual(comp.process(input).walking.sdDeg, 2, accuracy: 1e-9)        // "assumed": spread floor 2 degrees
        input.t = 1 / 30
        input.walkingSigmaFloor = Model3Live.degradedSigma
        let out = comp.process(input)
        XCTAssertEqual(out.walking.sdDeg, 25, accuracy: 1e-9)
        XCTAssertEqual(out.horizon.headingSD, 25 * .pi / 180, accuracy: 1e-12)
    }
}
