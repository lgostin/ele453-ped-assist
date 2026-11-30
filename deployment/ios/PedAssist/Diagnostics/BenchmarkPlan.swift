import CoreML
import Foundation

/// One benchmark segment: which models run, how often, on which compute units, with LiDAR depth and recording on or
/// off. `every[id] = n` requests the model on every n-th camera frame (30 fps camera: 2 = 15 Hz, 6 = 5 Hz); 1 means
/// every frame (at most the camera's 30 Hz); 0 means saturation: back to back on the newest frame, never waiting.
struct BenchSegment: Codable {
    let label: String
    let models: [String]
    let every: [String: Int]
    let computeUnits: String
    let depth: Bool
    let record: Bool
    let duration: TimeInterval
    let warmup: TimeInterval
}

enum BenchmarkPlan {
    static let units: [String: MLComputeUnits] = ["all": .all, "cpuAndNeuralEngine": .cpuAndNeuralEngine,
                                                  "cpuAndGPU": .cpuAndGPU, "cpuOnly": .cpuOnly]

    /// The models requested on a camera frame.
    static func due(_ segment: BenchSegment, frameID: UInt64) -> [String] {
        segment.models.filter { frameID % UInt64(max(segment.every[$0] ?? 1, 1)) == 0 }
    }

    static func saturates(_ segment: BenchSegment) -> Bool {
        segment.models.count == 1 && segment.every[segment.models[0]] == 0
    }

    /// Single models first (A B B A per square / camera-shaped pair on all compute units, A B on the others), then
    /// 3A at 15 Hz with 3B at 5 Hz, then a sustained run. `scale` shortens every segment (validation runs).
    static func standard(available: Set<String>, scale: Double = 1) -> [BenchSegment] {
        func single(_ id: String, _ cu: String, _ s: Double = 15) -> BenchSegment {
            BenchSegment(label: "\(id) [\(cu)]", models: [id], every: [id: 1], computeUnits: cu, depth: true,
                         record: false, duration: s * scale, warmup: 3 * scale)
        }
        func pair(_ a: String, _ b: String, depth: Bool = true, record: Bool = false, _ s: Double = 60,
                  tag: String = "") -> BenchSegment {
            BenchSegment(label: "\(a) 15 Hz + \(b) 5 Hz\(tag)", models: [a, b], every: [a: 2, b: 6], computeUnits: "all",
                         depth: depth, record: record, duration: s * scale, warmup: 5 * scale)
        }
        let selected = [("model3a_e7_960", "model3a_e7_736x960"), ("model3b_e3_epoch70", "model3b_e3_480x640")]
        let alternatives = ["model3a_e1_640", "model3a_e1_480x640", "model3b_e4_epoch30", "model3b_e4_480x640"]
        var plan: [BenchSegment] = []
        for (square, rect) in selected where available.contains(square) && available.contains(rect) {
            plan += [square, rect, rect, square].map { single($0, "all") }
        }
        for cu in ["cpuAndNeuralEngine", "cpuAndGPU", "cpuOnly"] {
            for (square, rect) in selected where available.contains(square) && available.contains(rect) {
                plan += [single(square, cu), single(rect, cu)]
            }
        }
        plan += alternatives.filter(available.contains).map { single($0, "all") }
        // Throughput ceiling (no camera limit) and a heavier thermal load
        for (square, rect) in selected where available.contains(square) && available.contains(rect) {
            plan += [square, rect].map {
                BenchSegment(label: "\($0) saturation", models: [$0], every: [$0: 0], computeUnits: "all", depth: true,
                             record: false, duration: 15 * scale, warmup: 3 * scale)
            }
        }
        let rect = ("model3a_e7_736x960", "model3b_e3_480x640"), square = ("model3a_e7_960", "model3b_e3_epoch70")
        if available.isSuperset(of: [rect.0, rect.1, square.0, square.1]) {
            plan += [pair(rect.0, rect.1), pair(square.0, square.1),
                     pair(rect.0, rect.1, depth: false, tag: ", no LiDAR"),
                     pair(rect.0, rect.1, record: true, tag: ", recording"),
                     pair(rect.0, rect.1, 300, tag: ", sustained")]
        }
        return plan
    }
}
