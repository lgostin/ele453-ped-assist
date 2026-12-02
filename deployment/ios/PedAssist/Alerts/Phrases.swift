import Foundation

/// Swift port of ped_assist/alerts/phrases.py: the ONLY sentences the app may say. Report positive observations and
/// uncertainty, never safety: there is deliberately no phrase for "clear", "safe" or "no cars", and the absence of a
/// detection is never spoken. Adding or changing a phrase is a team decision, made in phrases.py first; the test
/// PhrasesTests checks that this list equals the one Python generates.
enum Phrases {
    static let dirs = ["left", "ahead", "right"], sides = ["left", "right"]
    static let templates: [String: String] = [
        "crossing_ahead": "Crossing ahead",
        "aps": "Pedestrian button detected {dir_aps}",
        "walk": "Pedestrian walk signal detected",
        "dont_walk": "Don't walk signal detected",
        "signal_unknown": "Unable to confidently determine pedestrian signal state",
        "vehicle": "Vehicle detected {dir_rel}",
        "person": "Person ahead",
        "person_moved": "Previously detected person moved {side}",
        "crowd": "Crowded area ahead",
        "level_drop": "Drop ahead",
        "level_rise": "Raised surface ahead",
        "pole": "Pole ahead",
    ]
    static let bannedWords = ["clear", "safe", "no car", "no vehicle", "nothing", "empty"]
    private static let dirAps = ["left": "ahead left", "ahead": "ahead", "right": "ahead right"]
    private static let dirRel = ["left": "to your left", "ahead": "ahead", "right": "to your right"]

    static func render(_ key: String, dir: String = "", side: String = "") -> String {
        templates[key]!.replacingOccurrences(of: "{dir_aps}", with: dirAps[dir] ?? "")
            .replacingOccurrences(of: "{dir_rel}", with: dirRel[dir] ?? "")
            .replacingOccurrences(of: "{side}", with: side)
    }

    /// Every message the app can say (phrases.ALLOWED_MESSAGES); checked against the banned words when first used.
    static let allowed: Set<String> = {
        var out = Set<String>()
        for (key, template) in templates {
            if template.contains("{side}") {
                sides.forEach { out.insert(render(key, side: $0)) }
            } else if template.contains("{dir_") {
                dirs.forEach { out.insert(render(key, dir: $0)) }
            } else {
                out.insert(render(key))
            }
        }
        for m in out { precondition(!bannedWords.contains { m.lowercased().contains($0) }, "unsafe phrase: \(m)") }
        return out
    }()

    /// The speaker refuses anything else.
    static func isAllowed(_ message: String) -> Bool { allowed.contains(message) }
}
