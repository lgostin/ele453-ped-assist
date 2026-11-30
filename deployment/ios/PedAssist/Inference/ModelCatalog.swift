import CoreML
import Foundation

/// One entry of ModelCatalog.json (shared with deployment/ios/export_coreml.py).
struct ModelSpec: Decodable, Identifiable {
    let id: String
    let role: String
    let task: String
    let status: String
    let sha256: String?
    let imgsz: Int
    let inputWH: [Int]?      // camera-shaped variants: fixed Core ML input [width, height]; nil = imgsz x imgsz
    let conf: Double?
    let iou: Double?
    let classes: [String]?   // nil when the catalog says "from_checkpoint" (fixtures)

    enum CodingKeys: String, CodingKey { case id, role, task, status, sha256, imgsz, conf, iou, classes, inputWH = "input_wh" }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        role = try c.decode(String.self, forKey: .role)
        task = try c.decode(String.self, forKey: .task)
        status = try c.decode(String.self, forKey: .status)
        sha256 = try c.decodeIfPresent(String.self, forKey: .sha256)
        imgsz = try c.decode(Int.self, forKey: .imgsz)
        inputWH = try c.decodeIfPresent([Int].self, forKey: .inputWH)
        conf = try c.decodeIfPresent(Double.self, forKey: .conf)
        iou = try c.decodeIfPresent(Double.self, forKey: .iou)
        classes = try? c.decode([String].self, forKey: .classes)
    }
}

/// The metadata export_coreml.py writes into every model ("ped_assist" in the creator-defined metadata).
struct EmbeddedModelInfo: Decodable {
    let id: String
    let task: String
    let imgsz: Int
    let input_wh: [Int]?
    let classes: [String]
    let source_sha256: String
}

enum ModelCatalog {
    static func load(from data: Data) throws -> [ModelSpec] {
        struct File: Decodable { let models: [ModelSpec] }
        return try JSONDecoder().decode(File.self, from: data).models
    }

    static func bundled() -> [ModelSpec] {
        guard let url = Bundle.main.url(forResource: "ModelCatalog", withExtension: "json"),
              let data = try? Data(contentsOf: url) else { return [] }
        return (try? load(from: data)) ?? []
    }

    /// Compiled models are copied into the app bundle's Models/ folder at build time, when they exist.
    static func compiledModelURL(_ id: String, bundle: Bundle = .main) -> URL? {
        bundle.url(forResource: id, withExtension: "mlmodelc", subdirectory: "Models")
    }

    static func embeddedInfo(_ model: MLModel) -> EmbeddedModelInfo? {
        let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        return meta?["ped_assist"].flatMap { try? JSONDecoder().decode(EmbeddedModelInfo.self, from: Data($0.utf8)) }
    }

    /// Refuses a model whose embedded metadata disagrees with the catalog: a wrong file must never run silently.
    static func check(_ info: EmbeddedModelInfo?, against spec: ModelSpec) -> String? {
        guard let info else { return "no ped_assist metadata (not exported by export_coreml.py)" }
        if info.id != spec.id { return "model id \(info.id) is not \(spec.id)" }
        if info.task != spec.task || info.imgsz != spec.imgsz { return "task or input size differs from the catalog" }
        let expected = spec.inputWH ?? [spec.imgsz, spec.imgsz]
        if let wh = info.input_wh, wh != expected { return "input shape \(wh) differs from the catalog \(expected)" }
        if let classes = spec.classes, classes != info.classes { return "class order differs from the catalog" }
        if let sha = spec.sha256, sha != info.source_sha256 { return "source checksum differs from the catalog" }
        return nil
    }
}
