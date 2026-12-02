import XCTest
@testable import PedAssist

final class BenchmarkPlanTests: XCTestCase {
    func testRatesOnA30fpsCamera() {
        let seg = BenchSegment(label: "pair", models: ["a", "b"], every: ["a": 2, "b": 6], computeUnits: "all",
                               depth: true, record: false, duration: 60, warmup: 5)
        let frames = (1...300).map { UInt64($0) }   // 10 s at 30 fps
        XCTAssertEqual(frames.filter { BenchmarkPlan.due(seg, frameID: $0).contains("a") }.count, 150)   // 15 Hz
        XCTAssertEqual(frames.filter { BenchmarkPlan.due(seg, frameID: $0).contains("b") }.count, 50)    // 5 Hz
        XCTAssertEqual(BenchmarkPlan.due(seg, frameID: 6), ["a", "b"])                                 // both on 6, 12, ...
    }

    func testStandardPlanCoversShapesUnitsAndRates() {
        let ids: Set = ["model3a_e7_960", "model3a_e7_736x960", "model3b_e3_epoch70", "model3b_e3_480x640",
                        "model3a_e1_640", "model3a_e1_480x640", "model3b_e4_epoch30", "model3b_e4_480x640"]
        let plan = BenchmarkPlan.standard(available: ids)
        XCTAssertEqual(Set(plan.map(\.computeUnits)), ["all", "cpuAndNeuralEngine", "cpuAndGPU", "cpuOnly"])
        XCTAssertEqual(plan.filter { $0.models.count == 1 }.count, 28)
        XCTAssertEqual(plan.filter(BenchmarkPlan.saturates).count, 4)
        let pairs = plan.filter { $0.models.count == 2 }
        XCTAssertEqual(pairs.count, 5)
        XCTAssertTrue(pairs.contains { !$0.depth } && pairs.contains { $0.record })
        XCTAssertTrue(plan.allSatisfy { Set($0.models).isSubset(of: ids) })
        XCTAssertTrue(BenchmarkPlan.standard(available: []).isEmpty)
    }
}
