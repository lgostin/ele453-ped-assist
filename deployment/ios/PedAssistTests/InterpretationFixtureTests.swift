import XCTest
@testable import PedAssist

/// The Swift interpretation (SignalHeads, SignalInterpreter, CrossingObserver, ContextState, the scheduler's due rule)
/// against every committed fixture of the Python reference (feat/interpretation-m12 at 5376743, copied unchanged to
/// Fixtures/interpretation as m12_*.json). Times are used exactly as stored (full precision). Tolerances as the
/// fixtures' README: states, flags, reasons and ids equal; numbers within 1e-3, angles within 0.1 degree (axial
/// angles modulo 180).
final class InterpretationFixtureTests: XCTestCase {
    var report: [String] = []

    /// Fixture names of one kind ("signal", "crossing", "context"), sorted.
    private func names(_ kind: String) -> [String] {
        let urls = Bundle(for: Self.self).urls(forResourcesWithExtension: "json", subdirectory: nil) ?? []
        return urls.map { $0.deletingPathExtension().lastPathComponent }.filter { $0.hasPrefix("m12_\(kind)_") }.sorted()
    }

    private func json(_ name: String) throws -> Any {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"), "\(name) not bundled")
        return try JSONSerialization.jsonObject(with: Data(contentsOf: url))
    }

    private func num(_ v: Any?) -> Double { (v as? NSNumber)?.doubleValue ?? .nan }

    private func walking(_ v: Any?) -> Walking {
        guard let w = v as? [String: Any] else { return Walking() }
        return Walking(psi: num(w["psi_deg"]) * .pi / 180, sd: num(w["sd_deg"]) * .pi / 180,
                       state: w["state"] as! String, tracking: (w["tracking"] as? String) ?? "unknown")
    }

    private func close(_ a: Double, _ e: Any?, _ tol: Double, axial: Bool = false) -> Bool {
        guard let e = e as? NSNumber else { return a.isNaN }
        if a.isNaN { return false }
        let d = abs(a - e.doubleValue)
        return axial ? min(d, abs(d - 180)) <= tol : d <= tol
    }

    private func checkSignal(_ o: SignalObservation, _ e: [String: Any], _ label: String) -> Int {
        var bad = 0
        let fields: [(String, Bool)] = [("state", o.state == e["state"] as! String),
                                        ("flashing", o.flashing == e["flashing"] as! Bool),
                                        ("countdown", o.countdown == e["countdown"] as! Bool),
                                        ("head_id", o.headID == (e["head_id"] as? NSNumber)?.intValue),
                                        ("bearing_deg", close(o.bearingDeg, e["bearing_deg"], 0.1)),
                                        ("reason", o.reason == e["reason"] as! String)]
        for (k, ok) in fields where !ok {
            bad += 1
            report.append("\(label) \(k): got state \(o.state) head \(String(describing: o.headID)) bearing \(o.bearingDeg) reason '\(o.reason)'; expected \(e)")
        }
        return bad
    }

    func testSignalScenarios() throws {
        let files = names("signal")
        XCTAssertEqual(files.count, 26, "all 26 signal scenarios")
        var runs = 0, queries = 0, bad = 0
        for f in files {
            let d = try json(f) as! [String: Any]
            let frame = d["frame"] as! [NSNumber]
            let (W, H) = (frame[0].doubleValue, frame[1].doubleValue)
            let crossing = num(d["crossing_deg"])
            let s = SignalInterpreter()
            for r in d["runs"] as! [[String: Any]] {
                let dets = (r["detections"] as! [[String: Any]]).map { x -> SpatialDetection in
                    let b = (x["xyxy"] as! [NSNumber]).map(\.doubleValue)
                    return SpatialDetection(cls: x["cls"] as! String, conf: num(x["conf"]), box: Box(x1: b[0], y1: b[1], x2: b[2], y2: b[3]))
                }
                let w = r.keys.contains("walking") ? walking(r["walking"]) : walking(d["walking"])
                let yaw = (r["camera_yaw_deg"] as? NSNumber).map { $0.doubleValue * .pi / 180 }
                let o = s.update(dets, t: num(r["t"]), W: W, H: H, hz: nil, crossingDeg: crossing, walking: w,
                                 cfg: SpatialConfig(), cameraYaw: yaw)
                bad += checkSignal(o, r["expected"] as! [String: Any], "\(f) t=\(num(r["t"]))")
                runs += 1
            }
            for q in d["queries"] as! [[String: Any]] {
                bad += checkSignal(s.stateAt(num(q["t"])), q["expected"] as! [String: Any], "\(f) query t=\(num(q["t"]))")
                queries += 1
            }
        }
        print("SIGNALS: \(files.count) scenarios, \(runs) runs, \(queries) queries, \(bad) field mismatches")
        report.prefix(20).forEach { print("  ", $0) }
        XCTAssertEqual(bad, 0)
    }

    func testCrossingCases() throws {
        var bad = 0, cases = 0
        XCTAssertEqual(names("crossing").count, 6, "all 6 crossing cases")
        for f in names("crossing") {
            let d = try json(f) as! [String: Any]
            let frame = d["frame"] as! [NSNumber]
            let h = d["horizon"] as! [String: Any], c = d["spatial_config"] as! [String: Any]
            var cfg = SpatialConfig()
            cfg.focalRatio = num(c["focal_ratio"])
            cfg.corridorHalfWidth = num(c["corridor_half_width"])
            cfg.edgeMargin = num(c["edge_margin"])
            let rows = d["prob_percent"] as! [[NSNumber]]
            let prob = rows.flatMap { $0.map { Float($0.intValue) / 100 } }
            let o = CrossingObserver.observe(prob, S: rows.count, W: frame[0].doubleValue, H: frame[1].doubleValue, t: 0,
                                             hz: Horizon(y: num(h["y"]), roll: num(h["roll"])), cfg: cfg,
                                             walking: walking(d["walking"]))
            let e = d["expected"] as! [String: Any]
            let checks: [(String, Bool)] = [
                ("present", o.present == e["present"] as! Bool), ("fraction", close(o.fraction, e["fraction"], 1e-3)),
                ("confidence", close(o.confidence, e["confidence"], 1e-3)),
                ("components", o.components == (e["components"] as! NSNumber).intValue),
                ("near", close(o.near, e["near"], 1e-3)), ("far", close(o.far, e["far"], 1e-3)),
                ("lateral", close(o.lateral, e["lateral"], 1e-3)), ("side", o.side == e["side"] as! String),
                ("on_path", o.onPath == e["on_path"] as! Bool), ("angle_deg", close(o.angleDeg, e["angle_deg"], 0.1, axial: true)),
                ("elongation", close(o.elongation, e["elongation"], 1e-3)),
                ("aligned", o.aligned == e["aligned"] as? Bool), ("truncated", o.truncated == e["truncated"] as! Bool),
                ("walking_state", o.walkingState == e["walking_state"] as! String)]
            for (k, ok) in checks where !ok {
                bad += 1
                print("  CROSSING \(f) \(k): got \(o)")
            }
            cases += 1
        }
        print("CROSSING: \(cases) cases, \(bad) field mismatches")
        XCTAssertEqual(bad, 0)
    }

    func testContextCases() throws {
        var bad = 0, queries = 0
        XCTAssertEqual(names("context").count, 3, "all 3 context cases")
        for f in names("context") {
            let d = try json(f) as! [String: Any]
            let obs = (d["observations"] as! [[String: Any]]).map { o -> CrossingObservation in
                var c = CrossingObservation(t: num(o["t"]), present: o["present"] as! Bool, fraction: num(o["fraction"]))
                c.near = num(o["near"]); c.side = o["side"] as! String; c.angleDeg = num(o["angle_deg"])
                c.aligned = o["aligned"] as? Bool; c.truncated = o["truncated"] as! Bool
                return c
            }
            let ctx = ContextState()
            var i = 0
            for q in d["queries"] as! [[String: Any]] {
                let t = num(q["t"])
                while i < obs.count && obs[i].t <= t { ctx.addModel1(obs[i]); i += 1 }
                let c = ctx.at(t), e = q["expected"] as! [String: Any]
                let checks: [(String, Bool)] = [
                    ("crossing_mode", c.crossingMode == e["crossing_mode"] as! Bool), ("reason", c.reason == e["reason"] as! String),
                    ("near", close(c.near, e["near"], 1e-3)), ("angle_deg", close(c.angleDeg, e["angle_deg"], 0.1, axial: true)),
                    ("side", c.side == e["side"] as! String), ("aligned", c.aligned == e["aligned"] as? Bool),
                    ("angle_r", close(c.angleR, e["angle_r"], 1e-3)), ("truncated", c.truncated == e["truncated"] as! Bool)]
                for (k, ok) in checks where !ok { bad += 1; print("  CONTEXT \(f) t=\(t) \(k): got \(c)") }
                queries += 1
            }
        }
        print("CONTEXT: \(queries) queries, \(bad) field mismatches")
        XCTAssertEqual(bad, 0)
    }

    func testSchedule() throws {
        let expected = try json("m12_schedule") as! [[String]]
        // The app's own intervals: CrossingScheduler for Models 1 / 2, the demo preset for 3A / 3B, LiDAR every frame
        let demo = Dictionary(uniqueKeysWithValues: AppModel.demo.map { ($0.0, $0.1) })
        let intervals: [(String, Int, Int)] = [
            ("model1", CrossingScheduler.model1Every.normal, CrossingScheduler.model1Every.crossing),
            ("model2", CrossingScheduler.model2Every.normal, CrossingScheduler.model2Every.crossing),
            ("model3a", demo["model3a_e7_736x960"]!, demo["model3a_e7_736x960"]!),
            ("model3b", demo["model3b_e3_480x640"]!, demo["model3b_e3_480x640"]!), ("lidar", AppModel.demoLidarEvery, AppModel.demoLidarEvery)]
        XCTAssertEqual(expected.count, 300)
        var last: [String: UInt64] = [:], bad = 0
        for (i, e) in expected.enumerated() {
            var due: [String] = []
            for (name, normal, crossing) in intervals where InferenceRunner.isDue(UInt64(i), last: last[name], every: i >= 150 ? crossing : normal) {
                due.append(name)
                last[name] = UInt64(i)
            }
            if due != e { bad += 1 }
        }
        print("SCHEDULE: \(expected.count) frames, \(bad) mismatches")
        XCTAssertEqual(bad, 0)
    }
}
