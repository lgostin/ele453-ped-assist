import CoreGraphics
import XCTest
@testable import PedAssist

/// UnifiedRuntime with the Models 1 / 2 interpretation: only completed runs are interpreted (a skipped or failed run
/// is absent from the frame's outputs and adds nothing), a stale signal state reads as unknown and never refreshes
/// crossing mode, a present crosswalk enters crossing mode through the scheduler, and signal alerts stay unspoken.
final class RuntimeInterpretationTests: XCTestCase {
    private let roles = ["m1": "context", "m2": "signals"]

    private func frame(_ t: Double) -> UnifiedRuntime.FrameInfo {
        UnifiedRuntime.FrameInfo(t: t, width: 1440, height: 1920, focalRatio: 0.75, gravity: nil, cameraYaw: 0,
                                 tracking: "normal")
    }

    private func stop(_ conf: Float = 0.8) -> ModelOutput {
        .detections([Detection(cls: "ped_stop", classIndex: 1, conf: conf, box: CGRect(x: 700, y: 680, width: 40, height: 40))])
    }

    /// A Model 1 output whose whole letterbox reads crosswalk (P = 0.9).
    private func crosswalk() -> ModelOutput {
        .segmentation(SegmentationMask(width: 384, height: 512, mask: [], crosswalkFraction: 1, meanProbability: 0.9,
                                       probability: [Float](repeating: 0.9, count: 512 * 512), inputSize: 512))
    }

    func testOnlyCompletedRunsCountAndStaleStateIsUnknown() {
        let rt = UnifiedRuntime(roles: roles)
        // Frames where Model 2 was skipped or failed carry no output for it: nothing is interpreted
        XCTAssertNil(rt.step(frame(0), outputs: [:], model3: nil).signal, "no Model 2 run yet")
        XCTAssertEqual(rt.step(frame(0.1), outputs: ["m2": stop()], model3: nil).signal?.state, "unknown", "one stop")
        let s = rt.step(frame(0.233), outputs: ["m2": stop()], model3: nil)
        XCTAssertEqual(s.signal?.state, "dont_walk", "two stops in the window")
        XCTAssertTrue(s.crossing, "a fresh decided signal is crossing evidence")
        XCTAssertEqual(s.context?.reason, "signal")
        // No completed Model 2 run for 1.5 s: the last state is reported as unknown, never repeated as DON'T WALK
        let stale = rt.step(frame(1.8), outputs: [:], model3: nil)
        XCTAssertEqual(stale.signal?.state, "unknown")
        XCTAssertEqual(stale.signal?.reason, "stale: no recent Model 2 run")
        // Reading the stale state every frame never refreshes crossing mode: it ends 3 s after the last fresh run
        for t in stride(from: 1.9, to: 3.2, by: 0.1) { _ = rt.step(frame(t), outputs: [:], model3: nil) }
        XCTAssertTrue(rt.step(frame(3.2), outputs: [:], model3: nil).crossing)
        XCTAssertFalse(rt.step(frame(3.3), outputs: [:], model3: nil).crossing)
    }

    func testCrosswalkEntersCrossingModeThroughTheScheduler() {
        let rt = UnifiedRuntime(roles: roles)
        XCTAssertNil(rt.schedule(t: 0))
        let s = rt.step(frame(0), outputs: ["m1": crosswalk()], model3: nil)
        XCTAssertEqual(s.crossingObservation?.present, true)
        XCTAssertTrue(s.crossing)
        XCTAssertEqual(s.context?.reason, "crosswalk")
        XCTAssert(rt.schedule(t: 0.033)! == (6, 4), "the next frame runs at the crossing-mode rates")
        XCTAssertNil(rt.schedule(t: 2.9))
        XCTAssert(rt.schedule(t: 3.1)! == (10, 30), "normal rates 3 s after the last evidence")
        rt.reset()
        XCTAssertNil(rt.schedule(t: 3.2), "a new demo starts in normal mode with fresh state")
        XCTAssertNil(rt.step(frame(3.2), outputs: [:], model3: nil).signal)
    }

    func testSignalAlertsAreProducedButNeverSpoken() {
        let rt = UnifiedRuntime(roles: roles)
        var gates = SpeechGates()
        for c in Capability.allCases { gates.set(c, true) }
        rt.alerts.setGates(gates)
        _ = rt.step(frame(0.1), outputs: ["m2": stop()], model3: nil)
        let alerts = rt.step(frame(0.233), outputs: ["m2": stop()], model3: nil).alerts
        let dontWalk = alerts.filter { $0.message == "Don't walk signal detected" }
        XCTAssertEqual(dontWalk.map(\.capability), [.signal])
        let speaker = Speaker()
        speaker.speechOn = true
        speaker.gates = gates
        speaker.push(dontWalk)
        XCTAssertNotNil(speaker.tick(t: 0.25), "logged for the developer view")
        XCTAssertEqual(speaker.withheld, 1, "never spoken, even with speech and every gate on")
    }
}
