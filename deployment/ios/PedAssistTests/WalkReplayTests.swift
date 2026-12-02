import QuartzCore
import XCTest
@testable import PedAssist

/// The Swift Model 3 component and PoseFilter on the first real walk (25,460 frames), against the Windows Phase 6C.1
/// Python runs (models/hazards/experiments/model3_ios_eval.py, configurations "reference" = pose filtered and degraded,
/// and "pose_raw"), replaying the same cached detections and image shifts. Also measures what the live bridge's sigma
/// floor changes, the frame-to-frame motion of the walking direction around rejected steps, and the overhead.
/// Runs when TEST_RUNNER_PEDASSIST_WALK_REPLAY=<folder with replay_input.jsonl (make_walk_replay.py), reference.jsonl,
/// pose_raw.jsonl>; TEST_RUNNER_PEDASSIST_WALK_REPLAY_OUT=<folder> also writes walk_replay.json there.
final class WalkReplayTests: XCTestCase {
    struct Frame {
        let t: Double, input: Model3Input, yaw: Double, position: (Double, Double), normal: Bool
    }

    struct Run {
        var rows: [[String: Any]] = []          // per frame: walk, sd, psi, degraded, hazards
        var ms: [Double] = []
        var poseMs: [Double] = []
    }

    private func load(_ dir: URL) throws -> [Frame] {
        let text = try String(contentsOf: dir.appendingPathComponent("replay_input.jsonl"), encoding: .utf8)
        return text.split(whereSeparator: \.isNewline).map { line in
            let d = try! JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
            let dets = { (key: String) -> [SpatialDetection] in
                (d[key] as! [[Any]]).map {
                    SpatialDetection(cls: $0[0] as! String, conf: ($0[1] as! NSNumber).doubleValue,
                                     box: Box(x1: ($0[2] as! NSNumber).doubleValue, y1: ($0[3] as! NSNumber).doubleValue,
                                              x2: ($0[4] as! NSNumber).doubleValue, y2: ($0[5] as! NSNumber).doubleValue), tag: key)
                }
            }
            let p = d["position"] as! [Double], s = d["shift"] as! [Double]
            let input = Model3Input(frameID: d["frame_id"] as! Int, t: d["t"] as! Double,
                                    results: [("3a", SourceResult(status: .ran, detections: dets("3a"))),
                                              ("3b", SourceResult(status: .ran, detections: dets("3b")))],
                                    width: 1440, height: 1920, intrinsics: d["K"] as? [Double], gravity: d["gravity"] as? [Double],
                                    pose: nil, imageShift: (s[0], s[1]))
            return Frame(t: d["t"] as! Double, input: input, yaw: d["yaw"] as! Double, position: (p[0], p[1]),
                         normal: d["tracking"] as! String == "normal")
        }
    }

    /// pose: "raw" | "degraded" (the reference composition) ; floor: the live bridge's sigma floor while degraded.
    private func run(_ frames: [Frame], pose: String, floor: Bool) -> Run {
        let comp = Model3Perception(width: 1440, height: 1920), pf = PoseFilter()
        var out = Run()
        for f in frames {
            var input = f.input
            let t0 = CACurrentMediaTime()
            var position = f.position, degraded = false
            if pose != "raw" {
                position = pf.update(t: f.t, position: f.position).0
                degraded = pf.degraded(t: f.t)
            }
            let t1 = CACurrentMediaTime()
            input.pose = Pose(yaw: f.yaw, position: position, valid: f.normal && !degraded)
            input.walkingSigmaFloor = floor && degraded ? Model3Live.degradedSigma : 0
            let o = comp.process(input)
            out.ms.append((CACurrentMediaTime() - t0) * 1000)
            out.poseMs.append((t1 - t0) * 1000)
            out.rows.append(["walk": o.walking.state, "sd": o.walking.sdDeg, "psi": o.walking.psiDeg, "degraded": degraded,
                             "h": o.hazards.map { h in [h.trackID, h.cls, h.status, h.path, h.eligible, h.newlyEligible, h.hits,
                                                        [h.box.x1, h.box.y1, h.box.x2, h.box.y2], h.conf] as [Any] }])
        }
        return out
    }

    /// Frames whose walking state, sigma and hazards (id, class, status, path, eligibility, hits, box +/- 1 px) equal Python's.
    private func compare(_ run: Run, _ file: URL) throws -> [String: Any] {
        // The Python runs were written on Windows (CRLF); "\r\n" is one Character in Swift
        let lines = try String(contentsOf: file, encoding: .utf8).split(whereSeparator: \.isNewline).dropFirst()
        var same = 0, first: String?, fields: [String: Int] = [:]
        for (i, line) in lines.enumerated() {
            // Python's json writes NaN / Infinity (distances, not compared here), which JSONSerialization rejects
            let clean = line.replacingOccurrences(of: "-Infinity", with: "null").replacingOccurrences(of: "Infinity", with: "null")
                .replacingOccurrences(of: "NaN", with: "null")
            let py = try JSONSerialization.jsonObject(with: Data(clean.utf8)) as! [String: Any]
            let sw = run.rows[i]
            var bad: [String] = []
            if py["walk"] as! String != sw["walk"] as! String { bad.append("walk") }
            if abs((py["sd"] as! Double) - (sw["sd"] as! Double)) > 0.006 { bad.append("sd") }
            let ph = (py["h"] as! [[Any]]).sorted { ($0[0] as! String) < ($1[0] as! String) }
            let sh = (sw["h"] as! [[Any]]).sorted { ($0[0] as! String) < ($1[0] as! String) }
            if ph.map({ $0[0] as! String }) != sh.map({ $0[0] as! String }) {
                bad.append("ids")
            } else {
                for (p, s) in zip(ph, sh) {
                    if p[1] as! String != s[1] as! String { bad.append("cls") }
                    if p[2] as! String != s[2] as! String { bad.append("status") }
                    if p[3] as! String != s[3] as! String { bad.append("path") }
                    if (p[5] as! Int == 1) != (s[4] as! Bool) { bad.append("eligible") }
                    if (p[6] as! Int == 1) != (s[5] as! Bool) { bad.append("newly") }
                    if p[11] as! Int != s[6] as! Int { bad.append("hits") }
                    let pb = (p[4] as! [Int]).map(Double.init), sb = s[7] as! [Double]
                    if zip(pb, sb).contains(where: { abs($0 - $1) > 1.0 }) { bad.append("box") }
                }
            }
            if bad.isEmpty { same += 1 } else {
                for b in Set(bad) { fields[b, default: 0] += 1 }
                if first == nil { first = "frame \(i): \(Set(bad).sorted())" }
            }
        }
        return ["frames": lines.count, "identical": same, "first_difference": first ?? "none", "differing_fields": fields]
    }

    /// Newly eligible events (the alert manager's trigger), those on degraded frames, and the tracks they belong to.
    private func events(_ run: Run) -> (all: Int, inDegraded: Int, keys: Set<String>) {
        var all = 0, inDeg = 0, keys = Set<String>()
        for r in run.rows {
            for h in r["h"] as! [[Any]] where h[5] as! Bool {
                all += 1
                keys.insert(h[0] as! String)
                if r["degraded"] as! Bool { inDeg += 1 }
            }
        }
        return (all, inDeg, keys)
    }

    /// |change of psi| per frame (degrees) near rejected steps (degraded frames and the 2 s after) and elsewhere.
    private func psiSteps(_ run: Run, near: [Bool]) -> [String: Double] {
        var a: [Double] = [], b: [Double] = []
        for i in 1..<run.rows.count {
            let d = abs(WalkingEstimator.wrap(((run.rows[i]["psi"] as! Double) - (run.rows[i - 1]["psi"] as! Double)) * .pi / 180)) * 180 / .pi
            near[i] ? a.append(d) : b.append(d)
        }
        func pct(_ x: [Double], _ q: Double) -> Double { x.isEmpty ? .nan : x.sorted()[min(Int(q * Double(x.count)), x.count - 1)] }
        return ["near_p95": pct(a, 0.95), "near_max": a.max() ?? .nan, "elsewhere_p95": pct(b, 0.95), "elsewhere_max": b.max() ?? .nan,
                "near_frames": Double(a.count)]
    }

    /// Steps of psi above 10 degrees, by the walking-state transition (previous -> current) on which they happen.
    private func bigSteps(_ run: Run) -> [String: Int] {
        var out: [String: Int] = [:]
        for i in 1..<run.rows.count {
            let d = abs(WalkingEstimator.wrap(((run.rows[i]["psi"] as! Double) - (run.rows[i - 1]["psi"] as! Double)) * .pi / 180)) * 180 / .pi
            guard d > 10 else { continue }
            let key = "\(run.rows[i - 1]["walk"] as! String)->\(run.rows[i]["walk"] as! String)" + ((run.rows[i]["degraded"] as! Bool) ? " (degraded)" : "")
            out[key, default: 0] += 1
        }
        return out
    }

    func testRealWalkAgainstPython() throws {
        guard let path = ProcessInfo.processInfo.environment["PEDASSIST_WALK_REPLAY"] else {
            throw XCTSkip("TEST_RUNNER_PEDASSIST_WALK_REPLAY not set")
        }
        let dir = URL(fileURLWithPath: path)
        let frames = try load(dir)
        let degraded = run(frames, pose: "degraded", floor: false)
        let raw = run(frames, pose: "raw", floor: false)
        let live = run(frames, pose: "degraded", floor: true)
        let eqRef = try compare(degraded, dir.appendingPathComponent("reference.jsonl"))
        let eqRaw = try compare(raw, dir.appendingPathComponent("pose_raw.jsonl"))
        // Frames within 2 s after a degraded frame count as "near" a rejection
        var near = [Bool](repeating: false, count: frames.count), lastDeg = -1e9
        for (i, r) in degraded.rows.enumerated() {
            if r["degraded"] as! Bool { lastDeg = frames[i].t }
            near[i] = frames[i].t - lastDeg <= 2
        }
        let (eRef, eLive, eRaw) = (events(degraded), events(live), events(raw))
        func stats(_ x: [Double]) -> [String: Double] {
            let s = x.sorted()
            return ["mean": x.reduce(0, +) / Double(x.count), "p99": s[Int(0.99 * Double(s.count))], "max": s.last!]
        }
        let summary: [String: Any] = [
            "equivalence_reference": eqRef, "equivalence_pose_raw": eqRaw,
            "degraded_frames": degraded.rows.filter { $0["degraded"] as! Bool }.count,
            "newly_eligible_events": ["raw": eRaw.all, "reference (filtered, degraded)": eRef.all, "live (+ sigma floor)": eLive.all],
            "newly_eligible_while_degraded": ["reference": eRef.inDegraded, "live": eLive.inDegraded],
            "eligible_tracks": ["reference": eRef.keys.count, "live": eLive.keys.count,
                                "live_not_in_reference": eLive.keys.subtracting(eRef.keys).count],
            "psi_step_deg": ["raw": psiSteps(raw, near: near), "reference": psiSteps(degraded, near: near),
                             "live": psiSteps(live, near: near)],
            "psi_steps_over_10deg": ["raw": bigSteps(raw), "live": bigSteps(live)],
            "component_ms_simulator_debug": stats(live.ms), "pose_filter_ms_simulator_debug": stats(live.poseMs)]
        let json = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        print("WALK REPLAY " + String(decoding: json, as: UTF8.self))
        if let out = ProcessInfo.processInfo.environment["PEDASSIST_WALK_REPLAY_OUT"] {
            try json.write(to: URL(fileURLWithPath: out).appendingPathComponent("walk_replay.json"))
        }
        XCTAssertEqual(eqRef["identical"] as! Int, frames.count, "Swift differs from the Python reference run")
        XCTAssertEqual(eLive.keys.subtracting(eRef.keys).count, 0, "the sigma floor created eligibility")
    }
}
