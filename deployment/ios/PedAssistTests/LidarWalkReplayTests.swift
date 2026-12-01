import QuartzCore
import XCTest
@testable import PedAssist

/// The Swift LiDAR geometry on real depth maps: every frame of make_lidar_replay.py's output (Python lidar.observe at
/// 450bf90 on a recorded walk) is recomputed from the session's PNGs, rotated by LidarSource.rotated (the phone's code
/// path), and compared: no evidence vs observations, kinds, metric values within 1 mm, regions within 1 px. Also
/// times the geometry per frame (simulator). Runs when
///   TEST_RUNNER_PEDASSIST_LIDAR_REPLAY=<folder of <session>.jsonl>
///   TEST_RUNNER_PEDASSIST_RECORDINGS=<folder of the session folders>
/// are set; TEST_RUNNER_PEDASSIST_LIDAR_REPLAY_OUT=<folder> writes lidar_walk_replay.json there.
final class LidarWalkReplayTests: XCTestCase {
    func testRealWalksAgainstPython() throws {
        let env = ProcessInfo.processInfo.environment
        guard let replay = env["PEDASSIST_LIDAR_REPLAY"], let sessions = env["PEDASSIST_RECORDINGS"] else {
            throw XCTSkip("TEST_RUNNER_PEDASSIST_LIDAR_REPLAY / _RECORDINGS not set")
        }
        var summary: [String: Any] = [:], allSame = true
        for file in try FileManager.default.contentsOfDirectory(atPath: replay).filter({ $0.hasSuffix(".jsonl") }).sorted() {
            let session = URL(fileURLWithPath: sessions).appendingPathComponent(String(file.dropLast(6)))
            let text = try String(contentsOf: URL(fileURLWithPath: replay).appendingPathComponent(file), encoding: .utf8)
            var frames = 0, same = 0, first = "none", ms: [Double] = [], counts = (none: 0, obs: 0)
            for line in text.split(whereSeparator: \.isNewline) {
                let r = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
                let id = r["frame_id"] as! Int
                let d = try DepthHazardsFixtureTests.pixels(session.appendingPathComponent("depth/\(id).png"))
                let c = try DepthHazardsFixtureTests.pixels(session.appendingPathComponent("confidence/\(id).png"))
                let map = LidarSource.rotated(sensorWidth: d.width, sensorHeight: d.height,
                                              depth: { x, y in Double(d.values[y * d.width + x]) / 1000 },
                                              confidence: { x, y in UInt8(c.values[y * c.width + x]) })
                let g = r["gravity"] as! [Double], size = r["rgb_size"] as! [Double]
                let t0 = CACurrentMediaTime()
                let obs = LidarSource.observe(map, kDepth: r["K_depth"] as! [Double], gravity: SIMD3(g[0], g[1], g[2]),
                                              k: r["K"] as! [Double], width: size[0], height: size[1])
                ms.append((CACurrentMediaTime() - t0) * 1000)
                frames += 1
                if obs == nil { counts.none += 1 } else { counts.obs += obs!.count }
                let problem = compare(obs, r["observations"] as? [[String: Any]])
                if problem == nil { same += 1 } else if first == "none" { first = "frame \(id): \(problem!)" }
            }
            let s = ms.sorted()
            summary[String(file.dropLast(6))] = [
                "frames": frames, "identical": same, "first_difference": first, "no_evidence": counts.none,
                "observations": counts.obs, "geometry_ms_simulator": ["mean": ms.reduce(0, +) / Double(ms.count),
                                                                      "p95": s[Int(0.95 * Double(s.count))], "max": s.last!]]
            allSame = allSame && same == frames
        }
        let json = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        print("LIDAR WALK REPLAY " + String(decoding: json, as: UTF8.self))
        if let out = env["PEDASSIST_LIDAR_REPLAY_OUT"] {
            try json.write(to: URL(fileURLWithPath: out).appendingPathComponent("lidar_walk_replay.json"))
        }
        XCTAssert(allSame, "Swift differs from Python on real depth maps")
    }

    /// nil when equal; observations compared sorted by (kind, distance, region left).
    private func compare(_ mine: [LidarSource.Observation]?, _ ref: [[String: Any]]?) -> String? {
        guard let mine, let ref else { return (mine == nil) == (ref == nil) ? nil : "evidence differs" }
        guard mine.count == ref.count else { return "count \(mine.count) != \(ref.count)" }
        let a = mine.sorted { ($0.kind, $0.distanceM, $0.regionPx?.x1 ?? -1) < ($1.kind, $1.distanceM, $1.regionPx?.x1 ?? -1) }
        let b = ref.sorted {
            ($0["kind"] as! String, $0["distance_m"] as! Double, ($0["region_px"] as? [Double])?[0] ?? -1)
                < ($1["kind"] as! String, $1["distance_m"] as! Double, ($1["region_px"] as? [Double])?[0] ?? -1)
        }
        for (o, e) in zip(a, b) {
            guard o.kind == e["kind"] as! String else { return "kind" }
            for (v, key) in [(o.distanceM, "distance_m"), (o.heightChangeM, "height_change_m"), (o.widthM, "width_m")]
            where abs(v - (e[key] as! Double)) > 0.001 { return key }
            let reg = e["region_px"] as? [Double], mineReg = o.regionPx.map { [$0.x1, $0.y1, $0.x2, $0.y2] }
            guard (reg == nil) == (mineReg == nil),
                  zip(reg ?? [], mineReg ?? []).allSatisfy({ abs($0 - $1) <= 1 }) else { return "region_px" }
        }
        return nil
    }
}
