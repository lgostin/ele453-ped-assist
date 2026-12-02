import Foundation

/// What an alert announces, by the model output it comes from: one runtime gate per capability (team decision
/// 2026-12-01: every capability is off until its controlled demonstration configuration is approved).
enum Capability: String, CaseIterable {
    case model1Crosswalk = "model1-crosswalk"           // "Crossing ahead" from Model 1's crosswalk presence
    case model2Crossing = "model2-crossing"             // "Crossing ahead" from confirmed Model 2 signal / button tracks
    case model2Pushbutton = "model2-pushbutton"         // "Pedestrian button detected ..."
    case model3aPeopleVehicles = "model3a-people-vehicles"  // person, crowd, person moved, vehicle (3A)
    case model3aObstacles = "model3a-obstacles"         // 3A's other classes (pole, bollard, stairs, ...)
    case model3bSurfaceDamage = "model3b-surface-damage"
    case lidarLevelChange = "lidar-level-change"        // LiDAR v1 elevation_drop / elevation_rise
    case signal                                         // pedestrian WALK / DON'T WALK / uncertain: hard-disabled

    var label: String {
        switch self {
        case .model1Crosswalk: return "Model 1 crosswalk"
        case .model2Crossing: return "Model 2 crossing"
        case .model2Pushbutton: return "Model 2 pushbutton"
        case .model3aPeopleVehicles: return "Model 3A people and vehicles"
        case .model3aObstacles: return "Model 3A common obstacles"
        case .model3bSurfaceDamage: return "Model 3B surface damage"
        case .lidarLevelChange: return "LiDAR v1 level changes"
        case .signal: return "Pedestrian signal (WALK / DON'T WALK)"
        }
    }

    /// Hazard capabilities whose classes have no agreed phrase (Phrases.swift): enabling them says nothing until
    /// the team agrees a phrase in ped_assist/alerts/phrases.py.
    var hasAgreedPhrase: Bool { ![.model3aObstacles, .model3bSurfaceDamage, .lidarLevelChange].contains(self) }

    /// The capability of a Model 3 hazard by its source and class.
    static func hazard(source: String, cls: String) -> Capability {
        switch source {
        case "3b": return .model3bSurfaceDamage
        case "lidar": return .lidarLevelChange
        default:
            return cls == "person" || AlertManager.vehicles.contains(cls) ? .model3aPeopleVehicles : .model3aObstacles
        }
    }
}

/// Runtime speech gates. Every gate is independent and off by default; nothing persists between launches. The
/// pedestrian signal capability is hard-disabled: it can never be switched on, so WALK / DON'T WALK and any crossing
/// guidance stay silent even with speech on. Set from the developer panel, or for measurements with the launch
/// argument "-speech-gates model1-crosswalk,model3a-people-vehicles" (unknown or hard-disabled names are ignored).
struct SpeechGates: Equatable {
    static let switchable = Capability.allCases.filter { $0 != .signal }
    static let hardDisabled: Set<Capability> = [.signal]

    /// The only classes a hazard capability may ever speak (team selection after the Windows spatial audit,
    /// 2026-12-01): 3A person and vehicle; pole as the only 3A obstacle candidate; LiDAR v1 drops and rises; no 3B
    /// class (diagnostic view only). Other classes stay visual only, whatever their gate says. Capabilities that are
    /// not class-based (Models 1 and 2) are not listed.
    static let spokenClasses: [Capability: Set<String>] = [
        .model3aPeopleVehicles: ["person", "vehicle"], .model3aObstacles: ["pole"], .model3bSurfaceDamage: [],
        .lidarLevelChange: ["elevation_drop", "elevation_rise"],
    ]

    private(set) var enabled: Set<Capability> = []

    func allows(_ c: Capability) -> Bool { enabled.contains(c) && !Self.hardDisabled.contains(c) }

    /// A hazard class may be spoken only when its capability's gate is on and the class is selected for speech.
    func allows(_ c: Capability, cls: String) -> Bool { allows(c) && (Self.spokenClasses[c]?.contains(cls) ?? true) }

    mutating func set(_ c: Capability, _ on: Bool) {
        guard !Self.hardDisabled.contains(c) else { return }
        if on { enabled.insert(c) } else { enabled.remove(c) }
    }

    static func fromArguments(_ args: [String]) -> SpeechGates {
        var gates = SpeechGates()
        guard let i = args.firstIndex(of: "-speech-gates"), args.indices.contains(i + 1) else { return gates }
        for name in args[i + 1].split(separator: ",") {
            if let c = Capability(rawValue: String(name)) { gates.set(c, true) }
        }
        return gates
    }

    /// The effective state of one capability, as the developer panel shows it.
    func describe(_ c: Capability) -> String {
        if Self.hardDisabled.contains(c) { return "HARD-DISABLED (logged, never spoken)" }
        if !allows(c) { return "off" }
        let classes = Self.spokenClasses[c].map { $0.isEmpty ? " (no class selected for speech)" : " for "
            + $0.sorted().joined(separator: ", ") } ?? ""
        if Self.spokenClasses[c]?.isEmpty == true { return "on\(classes): silent" }
        return c.hasAgreedPhrase ? "ON\(classes) (spoken when speech is on)" : "on\(classes), but no agreed phrase: silent"
    }
}
