import ImageIO
import XCTest
@testable import PedAssist

/// DepthHazards + LidarSource against the 23 Python fixtures of the frozen LiDAR baseline (tests/fixtures/model3_depth
/// at 450bf90, format v2), stage by stage as the fixtures' README says: point count and edge cells exactly, metric
/// values within tolerance.m, regions within tolerance.px, components and observations sorted by (kind, near, left).
/// Runs when TEST_RUNNER_PEDASSIST_DEPTH_FIXTURES=<folder with the JSON and PNG files> xcodebuild test ...
final class DepthHazardsFixtureTests: XCTestCase {
    func testAllFixturesReplay() throws {
        guard let path = ProcessInfo.processInfo.environment["PEDASSIST_DEPTH_FIXTURES"] else {
            throw XCTSkip("TEST_RUNNER_PEDASSIST_DEPTH_FIXTURES not set")
        }
        let dir = URL(fileURLWithPath: path)
        let names = try FileManager.default.contentsOfDirectory(atPath: path).filter { $0.hasSuffix(".json") }.sorted()
        XCTAssertEqual(names.count, 24)   // the 450bf90 message says 23; its README table lists 24
        var failures: [String] = []
        for file in names {
            let data = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent(file)))
                                     as? [String: Any])
            let bad = try replay(data, dir)
            print("DEPTH FIXTURE \(data["name"]!): \(bad.isEmpty ? "ok" : "\(bad.count) mismatches")")
            failures += bad.prefix(10).map { "\(data["name"]!) \($0)" }
        }
        XCTAssert(failures.isEmpty, failures.prefix(60).joined(separator: "\n"))
    }

    /// Gray PNG samples (8 or 16 bit) as integers, read from the decoded bytes in their stated byte order.
    static func pixels(_ url: URL) throws -> (width: Int, height: Int, values: [Int]) {
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let bytes = [UInt8](try XCTUnwrap(img.dataProvider?.data) as Data)
        let bpc = img.bitsPerComponent, row = img.bytesPerRow
        XCTAssertEqual(img.bitsPerPixel, bpc, "expected a single-channel PNG")
        let little = img.bitmapInfo.contains(.byteOrder16Little)
        var values: [Int] = []
        for y in 0..<img.height {
            for x in 0..<img.width {
                let i = y * row + x * bpc / 8
                values.append(bpc == 8 ? Int(bytes[i]) : little ? Int(bytes[i]) | Int(bytes[i + 1]) << 8
                                                                : Int(bytes[i]) << 8 | Int(bytes[i + 1]))
            }
        }
        return (img.width, img.height, values)
    }

    private func replay(_ data: [String: Any], _ dir: URL) throws -> [String] {
        let name = data["name"] as! String
        let d = try Self.pixels(dir.appendingPathComponent("\(name)_depth.png"))
        let c = try Self.pixels(dir.appendingPathComponent("\(name)_confidence.png"))
        let map = DepthHazards.DepthMap(width: d.width, height: d.height, depth: d.values.map { Double($0) / 1000 },
                                        confidence: c.values.map { UInt8($0) })
        let kd = data["K_depth"] as! [[Double]], kr = data["K_rgb"] as! [[Double]], size = data["rgb_size"] as! [Double]
        let kDepth = [kd[0][0], kd[1][1], kd[0][2], kd[1][2]], k = [kr[0][0], kr[1][1], kr[0][2], kr[1][2]]
        let g = data["gravity"] as! [Double], gravity = SIMD3(g[0], g[1], g[2])
        let tol = data["tolerance"] as! [String: Double], tm = tol["m"]!, tpx = tol["px"]!
        let exp = data["expected"] as! [String: Any]
        let r = DepthHazards.detect(map, kDepth: kDepth, gravity: gravity)
        var bad: [String] = []
        func check(_ ok: Bool, _ what: @autoclosure () -> String) { if !ok { bad.append(what()) } }
        check(r.points == exp["confident_points"] as! Int, "points \(r.points) != \(exp["confident_points"]!)")
        let gy = exp["reference_ground_y"] as? Double
        check((gy == nil) == (r.groundY == nil) && abs((gy ?? 0) - (r.groundY ?? 0)) <= tm, "ground_y \(String(describing: r.groundY))")
        if let grid = exp["grid"] as? [[Any]] {
            for (iz, rowCells) in grid.enumerated() {
                for (ix, v) in rowCells.enumerated() {
                    let a = r.grid.isEmpty ? Double.nan : r.grid[iz * DepthHazards.nx + ix], e = v as? Double
                    check(e == nil ? a.isNaN : abs(a - e!) <= tm, "grid[\(iz)][\(ix)] \(a) != \(v)")
                }
            }
        }
        let cells = exp["edge_cells"] as? [String: [[Int]]] ?? ["drop": [], "rise": []]
        for (key, mask) in [("drop", r.drop), ("rise", r.rise)] {
            let got = mask.indices.filter { mask[$0] }.map { [$0 / DepthHazards.nx, $0 % DepthHazards.nx] }
            check(got == cells[key]!, "\(key) cells \(got) != \(cells[key]!)")
        }
        let comps = (exp["components"] as? [[String: Any]])?.sorted(by: Self.order(["kind", "z_near", "x_left"]))
        let mine = r.components?.sorted { ($0.kind, $0.zNear, $0.xLeft) < ($1.kind, $1.zNear, $1.xLeft) }
        check((comps == nil) == (mine == nil) && comps?.count ?? 0 == mine?.count ?? 0,
              "components \(mine?.count ?? -1) != \(comps?.count ?? -1)")
        for (e, a) in zip(comps ?? [], mine ?? []) {
            check(e["kind"] as! String == a.kind, "kind \(a.kind)")
            for (key, v) in [("z_near", a.zNear), ("z_far", a.zFar), ("x_left", a.xLeft), ("x_right", a.xRight),
                             ("dh", a.dh), ("width_m", a.widthM), ("ground_y", a.groundY)] {
                check(abs(e[key] as! Double - v) <= tm, "component \(key) \(v) != \(e[key]!)")
            }
        }
        let obs = LidarSource.observe(map, kDepth: kDepth, gravity: gravity, k: k, width: size[0], height: size[1])?
            .sorted { ($0.kind, $0.distanceM, $0.footprintM[0].0) < ($1.kind, $1.distanceM, $1.footprintM[0].0) }
        let eobs = (exp["observations"] as? [[String: Any]])?.sorted {
            ($0["kind"] as! String, $0["distance_m"] as! Double, ($0["footprint_m"] as! [[Double]])[0][0])
                < ($1["kind"] as! String, $1["distance_m"] as! Double, ($1["footprint_m"] as! [[Double]])[0][0])
        }
        check((obs == nil) == (eobs == nil) && obs?.count ?? 0 == eobs?.count ?? 0, "observations count")
        for (e, a) in zip(eobs ?? [], obs ?? []) {
            for (key, v) in [("distance_m", a.distanceM), ("height_change_m", a.heightChangeM), ("width_m", a.widthM),
                             ("confidence", a.confidence)] {
                check(abs(e[key] as! Double - v) <= tm, "observation \(key) \(v) != \(e[key]!)")
            }
            let fp = (e["footprint_m"] as! [[Double]]).flatMap { $0 }, afp = a.footprintM.flatMap { [$0.0, $0.1] }
            check(zip(fp, afp).allSatisfy { abs($0 - $1) <= tm }, "footprint \(afp) != \(fp)")
            let reg = e["region_px"] as? [Double]
            let areg = a.regionPx.map { [$0.x1, $0.y1, $0.x2, $0.y2] }
            check((reg == nil) == (areg == nil) && zip(reg ?? [], areg ?? []).allSatisfy { abs($0 - $1) <= tpx },
                  "region_px \(String(describing: areg)) != \(String(describing: reg))")
        }
        return bad
    }

    private static func order(_ keys: [String]) -> ([String: Any], [String: Any]) -> Bool {
        { a, b in
            if a["kind"] as! String != b["kind"] as! String { return (a["kind"] as! String) < (b["kind"] as! String) }
            for key in keys.dropFirst() where a[key] as! Double != b[key] as! Double {
                return (a[key] as! Double) < (b[key] as! Double)
            }
            return false
        }
    }
}
