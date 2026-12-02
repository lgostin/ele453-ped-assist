import Foundation

// Swift port of models/hazards/spatial/{geometry,classes}.py (reference: branch feat/model3-integration, eb61ee0).
// Ground-plane geometry: pinhole camera at height h_c above flat ground, pitched by theta, rolled by phi, focal f.
// Image coordinates are rotated so u runs along the horizon and v points down from it, origin at the apex. A ground
// point at lateral X and distance Z (camera heights) then satisfies X = (u / v) / cos(theta) and
// Z = (f / v - sin(theta) cos(theta)) / cos^2(theta); the walking frame is this frame turned by psi on the ground.
// Everything is in camera heights; Double throughout, as the Python reference computes in float64.

struct SpatialConfig {
    var focalRatio = 0.75          // f / long image side
    var corridorHalfWidth = 0.45   // k, camera heights
    var pathMargin = 0.5           // relevance falls from 1 to 0 over this lateral gap
    var lookahead = 10.0
    var near = 3.0
    var mid = 6.0
    var edgeMargin = 0.02          // box bottom this close to the image bottom (fraction of H): truncated
}

struct Horizon: Equatable {
    var y: Double                  // row where the horizon crosses the vertical centre line
    var roll = 0.0                 // radians, positive when it descends to the right
    var conf = 0.0
    var source = "prior"           // prior | vp | depth | imu
    var heading = 0.0              // walking direction's vanishing point offset along the horizon (pixels)
    var headingSD = 0.0            // 1-sigma walking-direction uncertainty (radians)
}

struct Box: Equatable {
    var x1, y1, x2, y2: Double
    var cx: Double { (x1 + x2) / 2 }
    func moved(_ dx: Double, _ dy: Double) -> Box { Box(x1: x1 + dx, y1: y1 + dy, x2: x2 + dx, y2: y2 + dy) }
}

/// classes.py: how a class is interpreted geometrically, independent of the network.
struct ClassProfile {
    var kind = "upright"           // upright | flat | elevated
    var mobile = false
    var weight = 1.0
    var known = true
    var group = ""                 // association group; empty = the class itself
}

enum SpatialClasses {
    static let classes3A = ["person", "two_wheeler", "vehicle", "dog", "pole", "bollard", "cone_barrel", "barrier",
                            "stairs", "trash_bin", "fire_hydrant", "tree"]
    static let unified = classes3A + ["surface_damage"]
    static let profiles: [String: ClassProfile] = [
        "person": ClassProfile(mobile: true), "two_wheeler": ClassProfile(mobile: true),
        "vehicle": ClassProfile(mobile: true), "dog": ClassProfile(mobile: true), "tree": ClassProfile(weight: 0.5),
        "surface_damage": ClassProfile(kind: "flat"), "bollard": ClassProfile(group: "post"),
        "cone_barrel": ClassProfile(group: "post"),
        "car": ClassProfile(mobile: true, group: "car"), "bus": ClassProfile(mobile: true, group: "car"),
        "truck": ClassProfile(mobile: true, group: "car"), "motorcycle": ClassProfile(mobile: true, group: "cycle"),
        "bicycle": ClassProfile(mobile: true, group: "cycle"), "traffic light": ClassProfile(kind: "elevated"),
        "stop sign": ClassProfile(kind: "elevated"), "parking meter": ClassProfile(kind: "elevated"),
        // LiDAR level changes (LidarSource): the near edge lies on the ground. 3A's stairs share their group, so a
        // staircase seen by both is one hazard (the other track is reported as a duplicate), as classes.py at 450bf90
        "elevation_drop": ClassProfile(kind: "flat", group: "level_change"),
        "elevation_rise": ClassProfile(kind: "flat", group: "level_change"),
        "stairs": ClassProfile(group: "level_change"),
    ]

    /// An unknown class is a static upright object, marked unknown.
    static func profile(_ cls: String) -> ClassProfile {
        if let p = profiles[cls] { return p }
        return unified.contains(cls) ? ClassProfile() : ClassProfile(known: false)
    }

    static func group(_ cls: String) -> String {
        let g = profile(cls).group
        return g.isEmpty ? cls : g
    }
}

enum Geo {
    static func focalPx(_ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Double { cfg.focalRatio * max(W, H) }

    static func priorHorizon(_ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Horizon { Horizon(y: H / 2) }

    /// Vanishing point of the walking direction: the foot of the perpendicular from the image centre to the horizon,
    /// moved along the horizon by the heading offset.
    static func apex(_ hz: Horizon, _ W: Double, _ H: Double) -> (Double, Double) {
        let c = cos(hz.roll), s = sin(hz.roll)
        let t = (H / 2 - hz.y) * s + hz.heading
        return (W / 2 + t * c, hz.y + t * s)
    }

    static func imageToHorizon(_ x: Double, _ y: Double, _ hz: Horizon, _ W: Double, _ H: Double) -> (u: Double, v: Double) {
        let (ax, ay) = apex(hz, W, H)
        let c = cos(hz.roll), s = sin(hz.roll)
        let dx = x - ax, dy = y - ay
        return (dx * c + dy * s, -dx * s + dy * c)
    }

    /// The inverse of imageToHorizon (geometry.py horizon_to_image; used by the signal interpreter's yaw compensation).
    static func horizonToImage(_ u: Double, _ v: Double, _ hz: Horizon, _ W: Double, _ H: Double) -> (Double, Double) {
        let (ax, ay) = apex(hz, W, H)
        let c = cos(hz.roll), s = sin(hz.roll)
        return (ax + u * c - v * s, ay + u * s + v * c)
    }

    static func pitch(_ hz: Horizon, _ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Double {
        atan2(imageToHorizon(W / 2, H / 2, hz, W, H).v, focalPx(W, H, cfg))
    }

    /// Angle psi from the camera's forward direction to the walking direction, on the ground (right positive).
    static func yaw(_ hz: Horizon, _ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Double {
        atan(hz.heading * cos(pitch(hz, W, H, cfg)) / focalPx(W, H, cfg))
    }

    /// Heading offset along the horizon of a walking direction at angle psi: the inverse of yaw.
    static func headingFor(_ hz: Horizon, _ psi: Double, _ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Double {
        focalPx(W, H, cfg) * tan(psi) / cos(pitch(hz, W, H, cfg))
    }

    /// Lateral offset X and forward distance Z (walking frame, camera heights) of a ground pixel; nan above the horizon.
    static func groundPosition(_ x: Double, _ y: Double, _ hz: Horizon, _ W: Double, _ H: Double,
                               _ cfg: SpatialConfig) -> (X: Double, Z: Double) {
        var level = hz
        level.heading = 0
        var (u, v) = imageToHorizon(x, y, level, W, H)
        let theta = pitch(hz, W, H, cfg), f = focalPx(W, H, cfg), psi = yaw(hz, W, H, cfg)
        if !(v > 1e-6) { v = .nan }
        let lateral = u / v / cos(theta)
        let distance = (f / v - sin(theta) * cos(theta)) / pow(cos(theta), 2)
        return (lateral * cos(psi) - distance * sin(psi), lateral * sin(psi) + distance * cos(psi))
    }

    /// Pixels of a ground point given in the walking frame (camera heights): the inverse of groundPosition.
    static func groundToImage(_ X: Double, _ Z: Double, _ hz: Horizon, _ W: Double, _ H: Double,
                              _ cfg: SpatialConfig) -> (Double, Double) {
        let theta = pitch(hz, W, H, cfg), f = focalPx(W, H, cfg), psi = yaw(hz, W, H, cfg)
        let xCam = X * cos(psi) + Z * sin(psi), zCam = -X * sin(psi) + Z * cos(psi)
        let depth = zCam * cos(theta) + sin(theta)
        let (u, v) = (f * xCam / depth, f / (depth * cos(theta)))
        var level = hz
        level.heading = 0
        let (ax, ay) = apex(level, W, H)
        let c = cos(hz.roll), s = sin(hz.roll)
        return (ax + u * c - v * s, ay + u * s + v * c)
    }

    /// The walking corridor |X| <= k, 0 <= Z <= lookahead as an image polygon; the part behind or level with the
    /// camera (depth below 0.05 camera heights) is cut off first (Sutherland-Hodgman). Not clipped to the image.
    static func corridor(_ hz: Horizon, _ W: Double, _ H: Double, _ cfg: SpatialConfig) -> [(Double, Double)] {
        let k = cfg.corridorHalfWidth, theta = pitch(hz, W, H, cfg), psi = yaw(hz, W, H, cfg)
        func depth(_ p: (Double, Double)) -> Double { (-p.0 * sin(psi) + p.1 * cos(psi)) * cos(theta) + sin(theta) - 0.05 }
        let quad = [(-k, 0.0), (k, 0.0), (k, cfg.lookahead), (-k, cfg.lookahead)]
        var front: [(Double, Double)] = []
        for i in quad.indices {
            let a = quad[i], b = quad[(i + 1) % 4], da = depth(a), db = depth(b)
            if da >= 0 { front.append(a) }
            if da * db < 0 { front.append((a.0 + (b.0 - a.0) * da / (da - db), a.1 + (b.1 - a.1) * da / (da - db))) }
        }
        return front.count < 3 ? [] : front.map { groundToImage($0.0, $0.1, hz, W, H, cfg) }
    }

    /// walking.horizon_from_gravity: the horizon is the vanishing line l = K^-T g of the ground plane, with g the unit
    /// gravity vector in camera axes (x right, y down, z forward) and K built from the focal ratio.
    static func horizonFromGravity(_ g: [Double], _ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Horizon {
        let f = focalPx(W, H, cfg)
        var a = g[0] / f, b = g[1] / f, c = -(W / 2) * g[0] / f - (H / 2) * g[1] / f + g[2]
        if b < 0 { (a, b, c) = (-a, -b, -c) }
        return Horizon(y: -(a * W / 2 + c) / b, roll: atan2(-a, b), conf: 1.0, source: "imu")
    }

    /// 1-sigma error of the horizon row (pixels) for a pitch error that depends on the horizon's source.
    static func horizonSigma(_ hz: Horizon, _ W: Double, _ H: Double, _ cfg: SpatialConfig) -> Double {
        let sigmaDeg: [String: Double] = ["prior": 5.0, "fixed": 5.0, "imu": 0.5, "depth": 0.5, "truth": 0.0]
        let deg = hz.source == "vp" ? 0.7 + 3.0 * (1 - hz.conf) : (sigmaDeg[hz.source] ?? 5.0)
        let theta = min(abs(pitch(hz, W, H, cfg)), 80 * .pi / 180)
        return focalPx(W, H, cfg) * (tan(theta + deg * .pi / 180) - tan(theta))
    }
}
