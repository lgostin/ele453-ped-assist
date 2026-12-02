import QuartzCore
import XCTest
@testable import PedAssist

/// Matched-observation replay of a recorded walk: the Swift interpretation is given exactly what Lola's Python
/// reference saw on every frame (deployment/ios/m12_replay_dump.py around models/signals/replay_m12.py at 5376743:
/// Model 1 probability maps, Model 2 detections, horizon, focal ratio, walking estimate, camera yaw), so any
/// difference is the interpretation's, not Core ML's. Per frame it compares the crossing mode and the subsystems due,
/// per run the CrossingObservation and SignalObservation, and it counts stale refreshes of crossing mode by the
/// alert loop (expected 0). Also times each call (simulator CPU, not the phone).
/// Runs when TEST_RUNNER_PEDASSIST_M12_REPLAY=<folder with one dump folder per session>;
/// TEST_RUNNER_PEDASSIST_M12_REPLAY_OUT=<folder> writes interpretation_replay.json there.
final class InterpretationReplayTests: XCTestCase {
    private func lines(_ url: URL) throws -> [[String: Any]] {
        try String(contentsOf: url, encoding: .utf8).split(whereSeparator: \.isNewline).map {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any]
        }
    }

    private func num(_ v: Any?) -> Double { (v as? NSNumber)?.doubleValue ?? .nan }

    private func horizon(_ v: Any?) -> Horizon? {
        guard let h = v as? [String: Any] else { return nil }
        return Horizon(y: num(h["y"]), roll: num(h["roll"]), conf: num(h["conf"]), source: h["source"] as! String)
    }

    private func walking(_ v: Any?) -> Walking {
        guard let w = v as? [String: Any] else { return Walking() }
        return Walking(psi: num(w["psi"]), sd: num(w["sd"]), state: w["state"] as! String, tracking: w["tracking"] as! String)
    }

    private func close(_ a: Double, _ e: Any?, _ tol: Double, axial: Bool = false) -> Bool {
        guard let e = e as? NSNumber else { return a.isNaN }
        if a.isNaN { return false }
        let d = abs(a - e.doubleValue)
        return axial ? min(d, abs(d - 180)) <= tol : d <= tol
    }

    private func percentiles(_ v: [Double]) -> [String: Double] {
        let s = v.sorted()
        guard !s.isEmpty else { return [:] }
        return ["n": Double(s.count), "mean": s.reduce(0, +) / Double(s.count), "p50": s[s.count / 2],
                "p95": s[min(s.count - 1, Int(0.95 * Double(s.count)))], "max": s.last!]
    }

    func testWalksAgainstPython() throws {
        guard let root = ProcessInfo.processInfo.environment["PEDASSIST_M12_REPLAY"] else {
            throw XCTSkip("TEST_RUNNER_PEDASSIST_M12_REPLAY not set")
        }
        var summary: [String: Any] = [:]
        let sessions = try FileManager.default.contentsOfDirectory(atPath: root).filter { $0.hasPrefix("2026") }.sorted()
        XCTAssertFalse(sessions.isEmpty)
        for session in sessions {
            summary[session] = try replay(URL(fileURLWithPath: root).appendingPathComponent(session))
        }
        // Model 1's logits -> probability map (512 x 512 softmax), done once per run in CrosswalkSegmenter.decode
        var logits = [Float](repeating: 0, count: 2 * 512 * 512)
        for i in logits.indices {
            let k: Int = (i * 7919) % 2000
            logits[i] = Float(k) / 100 - 10
        }
        var decodeMs: [Double] = []
        for _ in 0..<50 {
            let s0 = CACurrentMediaTime()
            _ = CrossingObserver.probability(logits: logits, S: 512)
            decodeMs.append((CACurrentMediaTime() - s0) * 1000)
        }
        summary["ms_probability_decode"] = percentiles(decodeMs)
        if let out = ProcessInfo.processInfo.environment["PEDASSIST_M12_REPLAY_OUT"] {
            let data = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: out).appendingPathComponent("interpretation_replay.json"))
        }
        print("REPLAY", String(data: try JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys]), encoding: .utf8)!)
    }

    private func replay(_ dir: URL) throws -> [String: Any] {
        let frames = try lines(dir.appendingPathComponent("frames.jsonl"))
        let m1 = try lines(dir.appendingPathComponent("model1.jsonl")), m2 = try lines(dir.appendingPathComponent("model2.jsonl"))
        let probs = try FileHandle(forReadingFrom: dir.appendingPathComponent("model1_prob.f32"))
        let ctx = ContextState(), sig = SignalInterpreter()
        let intervals: [(String, Int, Int)] = [("model1", 10, 6), ("model2", 30, 4), ("model3a", 2, 2), ("model3b", 6, 6),
                                               ("lidar", 1, 1)]
        var last: [String: UInt64] = [:]
        var i1 = 0, i2 = 0
        var modeBad = 0, dueBad = 0, staleRefreshes = 0, crossingAngleInputBad = 0
        var m1Bad: [String: Int] = [:], m2Bad: [String: Int] = [:], m2Examples: [String] = [], m1Examples: [String] = []
        var m1Ms: [Double] = [], m2Ms: [Double] = [], ctxMs: [Double] = []
        var states: [String: Int] = [:], walkRuns = 0
        for f in frames {
            let t = num(f["t"]), index = UInt64((f["i"] as! NSNumber).intValue)
            let c0 = CACurrentMediaTime()
            let mode = ctx.at(t).crossingMode
            ctxMs.append((CACurrentMediaTime() - c0) * 1000)
            if mode != (f["mode"] as! Bool) { modeBad += 1 }
            var due: [String] = []
            for (name, normal, crossing) in intervals where InferenceRunner.isDue(index, last: last[name], every: mode ? crossing : normal) {
                due.append(name)
                last[name] = index
            }
            let pyDue = f["due"] as! [String]
            if due != pyDue { dueBad += 1 }
            // Runs follow Python's schedule (the observations exist only there); a schedule difference is counted above
            if pyDue.contains("model1"), i1 < m1.count, num(m1[i1]["t"]) == t {
                let r = m1[i1]
                let S = (r["S"] as! NSNumber).intValue
                let data = try probs.read(upToCount: S * S * 4) ?? Data()
                let prob = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                var cfg = SpatialConfig()
                cfg.focalRatio = num(r["focal_ratio"])
                let s0 = CACurrentMediaTime()
                let o = CrossingObserver.observe(prob, S: S, W: num(r["W"]), H: num(r["H"]), t: t, hz: horizon(r["horizon"]),
                                                 cfg: cfg, walking: walking(r["walking"]))
                m1Ms.append((CACurrentMediaTime() - s0) * 1000)
                ctx.addModel1(o)
                let e = r["expected"] as! [String: Any]
                let checks: [(String, Bool)] = [
                    ("present", o.present == e["present"] as! Bool), ("fraction", close(o.fraction, e["fraction"], 1e-6)),
                    ("components", o.components == (e["components"] as! NSNumber).intValue),
                    ("near", close(o.near, e["near"], 1e-3)), ("far", close(o.far, e["far"], 1e-3)),
                    ("lateral", close(o.lateral, e["lateral"], 1e-3)), ("side", o.side == e["side"] as! String),
                    ("on_path", o.onPath == e["on_path"] as! Bool),
                    ("angle_deg", close(o.angleDeg, e["angle_deg"], 0.1, axial: true)),
                    ("elongation", close(o.elongation, e["elongation"], 1e-3)), ("aligned", o.aligned == e["aligned"] as? Bool),
                    ("truncated", o.truncated == e["truncated"] as! Bool), ("confidence", close(o.confidence, e["confidence"], 1e-3))]
                for (k, ok) in checks where !ok {
                    m1Bad[k, default: 0] += 1
                    if m1Examples.count < 10 { m1Examples.append("t \(t) \(k): swift \(o) python \(e)") }
                }
                i1 += 1
            }
            if pyDue.contains("model2"), i2 < m2.count, num(m2[i2]["t"]) == t {
                let r = m2[i2]
                let dets = (r["detections"] as! [[Any]]).map { d -> SpatialDetection in
                    let b = (d[2] as! [NSNumber]).map(\.doubleValue)
                    return SpatialDetection(cls: d[0] as! String, conf: num(d[1]), box: Box(x1: b[0], y1: b[1], x2: b[2], y2: b[3]))
                }
                var cfg = SpatialConfig()
                cfg.focalRatio = num(r["focal_ratio"])
                let crossingDeg = ctx.at(t).angleDeg
                if !close(crossingDeg, r["crossing_deg"], 0.1, axial: true) { crossingAngleInputBad += 1 }
                let s0 = CACurrentMediaTime()
                let o = sig.update(dets, t: t, W: num(r["W"]), H: num(r["H"]), hz: horizon(r["horizon"]), crossingDeg: crossingDeg,
                                   walking: walking(r["walking"]), cfg: cfg, cameraYaw: (r["camera_yaw"] as? NSNumber)?.doubleValue)
                m2Ms.append((CACurrentMediaTime() - s0) * 1000)
                ctx.addModel2(t: t, signal: o, dets: dets)
                states[o.state, default: 0] += 1
                if o.state == "walk" { walkRuns += 1 }
                let e = r["expected"] as! [String: Any]
                let checks: [(String, Bool)] = [
                    ("state", o.state == e["state"] as! String), ("flashing", o.flashing == e["flashing"] as! Bool),
                    ("countdown", o.countdown == e["countdown"] as! Bool),
                    ("head_id", o.headID == (e["head_id"] as? NSNumber)?.intValue),
                    ("bearing_deg", close(o.bearingDeg, e["bearing_deg"], 0.1)), ("heads", o.heads == (e["heads"] as! NSNumber).intValue),
                    ("reason", o.reason == e["reason"] as! String)]
                for (k, ok) in checks where !ok {
                    m2Bad[k, default: 0] += 1
                    if m2Examples.count < 10 { m2Examples.append("t \(t) \(k): swift \(o.state)/\(String(describing: o.headID))/\(o.reason) python \(e)") }
                }
                i2 += 1
            }
            // The alert loop reads the signal state every frame; a repeat must never refresh crossing mode
            let before = ctx.lastEvidenceT
            ctx.addModel2(t: t, signal: sig.stateAt(t))
            if ctx.lastEvidenceT != before { staleRefreshes += 1 }
        }
        try probs.close()
        XCTAssertEqual(i1, m1.count, "every Model 1 run replayed")
        XCTAssertEqual(i2, m2.count, "every Model 2 run replayed")
        XCTAssertEqual(modeBad, 0)
        XCTAssertEqual(dueBad, 0)
        XCTAssertEqual(staleRefreshes, 0)
        XCTAssertTrue(m1Bad.isEmpty, "\(m1Bad) \(m1Examples)")
        XCTAssertTrue(m2Bad.isEmpty, "\(m2Bad) \(m2Examples)")
        return ["frames": frames.count, "model1_runs": m1.count, "model2_runs": m2.count, "mode_mismatches": modeBad,
                "due_mismatches": dueBad, "stale_refreshes": staleRefreshes, "crossing_angle_input_mismatches": crossingAngleInputBad,
                "model1_field_mismatches": m1Bad, "model2_field_mismatches": m2Bad, "model1_examples": m1Examples,
                "model2_examples": m2Examples, "signal_states": states, "walk_runs": walkRuns,
                "ms_crossing_observer": percentiles(m1Ms), "ms_signal_interpreter": percentiles(m2Ms),
                "ms_context_at": percentiles(ctxMs)]
    }
}
