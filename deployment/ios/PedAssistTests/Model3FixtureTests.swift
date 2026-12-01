import XCTest
@testable import PedAssist

/// The Swift Model 3 component against the 11 portable Python fixtures (tests/fixtures/model3 on the shared side,
/// reference commit eb61ee0), plus lidar_level_change (450bf90: the LiDAR source and class group level_change) when
/// the folder has it. Same comparison as models/hazards/perception/fixtures.py: hazards matched by track id,
/// discrete fields equal, numbers within tolerance.abs (boxes and the horizon row within 100 x that). Runs when
///   TEST_RUNNER_PEDASSIST_MODEL3_FIXTURES=<folder with the JSON files> xcodebuild test ...
final class Model3FixtureTests: XCTestCase {
    static let names = ["stationary_obstacles", "moving_obstacles", "camera_rotation", "walking_direction_change",
                        "skipped_runs", "delayed_results", "temporary_occlusion", "track_expiry",
                        "duplicate_detections", "surface_damage", "tracking_unavailable"]

    func testAllFixturesReplay() throws {
        guard let dir = ProcessInfo.processInfo.environment["PEDASSIST_MODEL3_FIXTURES"] else {
            throw XCTSkip("TEST_RUNNER_PEDASSIST_MODEL3_FIXTURES not set")
        }
        var failures: [String] = []
        let lidar = FileManager.default.fileExists(atPath: dir + "/lidar_level_change.json")
        for name in Self.names + (lidar ? ["lidar_level_change"] : []) {
            let url = URL(fileURLWithPath: dir).appendingPathComponent("\(name).json")
            let text = try String(contentsOf: url, encoding: .utf8)
            let data = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
            let bad = try replay(data, sourceOrders(text))
            print("FIXTURE \(name): \(bad.isEmpty ? "ok" : "\(bad.count) mismatches")")
            failures += bad.prefix(15).map { "\(name) \($0)" }
        }
        XCTAssert(failures.isEmpty, failures.prefix(60).joined(separator: "\n"))
    }

    /// Python processes a frame's sources in insertion order (frame.results.items()), which JSONSerialization loses:
    /// the order of the keys after each "results": {, frame by frame.
    private func sourceOrders(_ text: String) -> [[String]] {
        text.components(separatedBy: "\"results\": {").dropFirst().map { part in
            let body = part.components(separatedBy: "\"expected\"")[0]
            return ["3a", "3b", "lidar"].compactMap { key -> (String, String.Index)? in
                body.range(of: "\"\(key)\": {").map { (key, $0.lowerBound) }
            }.sorted { $0.1 < $1.1 }.map(\.0)
        }
    }

    private func replay(_ data: [String: Any], _ orders: [[String]]) throws -> [String] {
        let config = data["config"] as! [String: Any]
        let tol = (data["tolerance"] as! [String: Any])["abs"] as! Double
        let comp = Model3Perception(width: num(config["width"]), height: num(config["height"]))
        var bad: [String] = []
        let frames = data["frames"] as! [[String: Any]]
        XCTAssertEqual(orders.count, frames.count, "one results object per frame")
        for (f, order) in zip(frames, orders) {
            let out = comp.process(input(f, order))
            bad += compare(f["expected"] as! [String: Any], out, tol, "frame \(f["frame_id"]!)")
        }
        return bad
    }

    private func num(_ v: Any?) -> Double {
        if let s = v as? String { return s == "nan" ? .nan : (s == "inf" ? .infinity : -.infinity) }
        return (v as! NSNumber).doubleValue
    }

    private func input(_ f: [String: Any], _ order: [String]) -> Model3Input {
        var results: [(String, SourceResult)] = []
        let raw = f["results"] as! [String: Any]
        for source in order {
            guard let r = raw[source] as? [String: Any] else { continue }
            let dets = (r["detections"] as? [[String: Any]] ?? []).map { d -> SpatialDetection in
                let b = (d["xyxy"] as! [Any]).map(num)
                return SpatialDetection(cls: d["cls"] as! String, conf: num(d["conf"]),
                                        box: Box(x1: b[0], y1: b[1], x2: b[2], y2: b[3]), tag: d["tag"] as? String ?? "",
                                        meta: geoMeta(d["meta"]))
            }
            results.append((source, SourceResult(status: .init(rawValue: r["status"] as! String)!, detections: dets,
                                                 tCapture: r["t_capture"].flatMap { $0 is NSNull ? nil : num($0) },
                                                 error: r["error"] as? String ?? "")))
        }
        var pose: Pose?
        if let p = f["pose"] as? [String: Any] {
            let pos = (p["position"] as? [Any])?.map(num)
            pose = Pose(yaw: num(p["yaw"]), position: pos.map { ($0[0], $0[1]) }, valid: p["valid"] as! Bool)
        }
        let shift = (f["image_shift"] as? [Any])?.map(num) ?? [0, 0]
        return Model3Input(frameID: f["frame_id"] as! Int, t: num(f["t"]), results: results, width: num(f["width"]),
                           height: num(f["height"]), intrinsics: (f["intrinsics"] as? [Any])?.map(num),
                           gravity: (f["gravity"] as? [Any])?.map(num), pose: pose, imageShift: (shift[0], shift[1]))
    }

    private func close(_ e: Any?, _ a: Double, _ tol: Double) -> Bool {
        let x = num(e)
        if x.isNaN || a.isNaN { return x.isNaN && a.isNaN }
        if x.isInfinite || a.isInfinite { return x == a }
        return abs(x - a) <= tol
    }

    private func compare(_ exp: [String: Any], _ out: Model3Output, _ tol: Double, _ at: String) -> [String] {
        var bad: [String] = []
        let w = exp["walking"] as! [String: Any]
        if w["state"] as! String != out.walking.state { bad.append("\(at) walking.state \(w["state"]!) != \(out.walking.state)") }
        if !close(w["psi_deg"], out.walking.psiDeg, tol) { bad.append("\(at) walking.psi_deg \(w["psi_deg"]!) != \(out.walking.psiDeg)") }
        if !close(w["sd_deg"], out.walking.sdDeg, tol) { bad.append("\(at) walking.sd_deg \(w["sd_deg"]!) != \(out.walking.sdDeg)") }
        let h = exp["horizon"] as! [String: Any], hz = out.horizon
        for (k, v, t) in [("y", hz.y, 100 * tol), ("roll", hz.roll, tol), ("conf", hz.conf, tol),
                          ("heading", hz.heading, tol), ("heading_sd", hz.headingSD, tol)] where !close(h[k], v, t) {
            bad.append("\(at) horizon.\(k) \(h[k]!) != \(v)")
        }
        if h["source"] as! String != hz.source { bad.append("\(at) horizon.source \(h["source"]!) != \(hz.source)") }
        for (key, actual) in [("hazards", out.hazards), ("duplicates", out.duplicates)] {
            let e = (exp[key] as! [[String: Any]]).sorted { ($0["track_id"] as! String) < ($1["track_id"] as! String) }
            let a = actual.sorted { $0.trackID < $1.trackID }
            guard e.map({ $0["track_id"] as! String }) == a.map(\.trackID) else {
                bad.append("\(at) \(key) ids \(e.map { $0["track_id"]! }) != \(a.map(\.trackID))")
                continue
            }
            for (he, ha) in zip(e, a) { bad += compareHazard(he, ha, tol, "\(at) \(key) \(ha.trackID)") }
        }
        let ee = (exp["expired"] as! [[String: Any]]).sorted { ($0["track_id"] as! String) < ($1["track_id"] as! String) }
        let ea = out.expired.sorted { $0.trackID < $1.trackID }
        if ee.map({ $0["track_id"] as! String }) != ea.map(\.trackID) {
            bad.append("\(at) expired \(ee.map { $0["track_id"]! }) != \(ea.map(\.trackID))")
        } else {
            for (x, y) in zip(ee, ea) where x["cls"] as! String != y.cls || !close(x["age_s"], y.ageS, tol) {
                bad.append("\(at) expired \(y.trackID) \(x) != \(y.cls) \(y.ageS)")
            }
        }
        return bad
    }

    /// Optional detection / hazard metadata (d0bb296): {"height_change_m", "footprint_m": [[x, z]]}.
    private func geoMeta(_ v: Any?) -> GeoMeta? {
        guard let m = v as? [String: Any] else { return nil }
        return GeoMeta(heightChangeM: num(m["height_change_m"]),
                       footprintM: (m["footprint_m"] as! [[Any]]).map { (num($0[0]), num($0[1])) })
    }

    private func compareHazard(_ e: [String: Any], _ a: Hazard, _ tol: Double, _ at: String) -> [String] {
        var bad: [String] = []
        // meta: present exactly when expected (fixtures.compare checks the field set), values within tolerance
        let em = geoMeta(e["meta"])
        if (em == nil) != (a.meta == nil) {
            bad.append("\(at).meta present \(a.meta != nil), expected \(em != nil)")
        } else if let em, let am = a.meta {
            let ev = [em.heightChangeM] + em.footprintM.flatMap { [$0.0, $0.1] }
            let av = [am.heightChangeM] + am.footprintM.flatMap { [$0.0, $0.1] }
            if ev.count != av.count || zip(ev, av).contains(where: { abs($0 - $1) > tol }) {
                bad.append("\(at).meta \(av) != \(ev)")
            }
        }
        let discrete: [(String, Any?, Any?)] = [
            ("source", e["source"], a.source), ("cls", e["cls"], a.cls), ("status", e["status"], a.status),
            ("hits", e["hits"], a.hits), ("kind", e["kind"], a.kind), ("contact", e["contact"], a.contact),
            ("footprint", e["footprint"], a.footprint), ("band", e["band"], a.band), ("side", e["side"], a.side),
            ("in_path", e["in_path"] as? Bool, a.inPath), ("path", e["path"], a.path),
            ("duplicate_of", e["duplicate_of"] is NSNull ? nil : e["duplicate_of"], a.duplicateOf),
            ("eligible", e["eligible"] as? Bool, a.eligible), ("newly_eligible", e["newly_eligible"] as? Bool, a.newlyEligible),
            ("not_eligible", (e["not_eligible"] as? [String])?.joined(separator: ","), a.notEligible.joined(separator: ","))]
        for (k, x, y) in discrete where "\(x ?? "nil")" != "\(y ?? "nil")" { bad.append("\(at).\(k) \(x ?? "nil") != \(y ?? "nil")") }
        let box = e["box"] as! [Any]
        let numeric: [(String, Any?, Double, Double)] = [
            ("class_share", e["class_share"], a.classShare, tol), ("conf", e["conf"], a.conf, tol),
            ("age_s", e["age_s"], a.ageS, tol), ("distance", e["distance"], a.distance, tol), ("far", e["far"], a.far, tol),
            ("relevance", e["relevance"], a.relevance, tol), ("ttc_s", e["ttc_s"], a.ttc, tol),
            ("box.x1", box[0], a.box.x1, 100 * tol), ("box.y1", box[1], a.box.y1, 100 * tol),
            ("box.x2", box[2], a.box.x2, 100 * tol), ("box.y2", box[3], a.box.y2, 100 * tol),
            ("lateral.0", (e["lateral"] as! [Any])[0], a.lateral.0, tol), ("lateral.1", (e["lateral"] as! [Any])[1], a.lateral.1, tol),
            ("distance_range.0", (e["distance_range"] as! [Any])[0], a.distanceRange.0, tol),
            ("distance_range.1", (e["distance_range"] as! [Any])[1], a.distanceRange.1, tol),
            ("relevance_range.0", (e["relevance_range"] as! [Any])[0], a.relevanceRange.0, tol),
            ("relevance_range.1", (e["relevance_range"] as! [Any])[1], a.relevanceRange.1, tol)]
        for (k, x, y, t) in numeric where !close(x, y, t) { bad.append("\(at).\(k) \(x ?? "nil") != \(y)") }
        return bad
    }
}
