import Foundation

/// Swift port of models/context/crossing.py (feat/interpretation-m12, 44d34ab): crosswalk presence and crossing
/// geometry from one Model 1 run, measured on the ground with Model 3's ground-plane model.
///   presence  fraction of the letterbox's valid (non-padding) pixels with P(crosswalk) >= 0.5
///   geometry  a ground grid in the walking frame (camera heights) is projected into the image (horizon from gravity,
///             walking direction from Model 3's estimator) and samples the S x S probability map bilinearly
/// The crossing direction is the long axis (PCA) of the chosen footprint, an axis folded into -90..90 degrees from
/// the walking direction; below minElongation (a footprint cut off by the image) it is unknown, not guessed.

/// Walking direction relative to the camera from Model 3's estimator (WalkingEstimator + PoseFilter): psi and sd in
/// radians, right positive; state walking | stationary | assumed | unknown; ARKit's tracking state travels with it.
struct Walking {
    var psi = 0.0
    var sd = 25.0 * Double.pi / 180
    var state = "unknown"
    var tracking = "unknown"

    var known: Bool { (state == "walking" || state == "stationary") && sd * 180 / .pi < CrossingObserver.alignedDeg }
}

struct CrossingObservation {
    var t: Double                  // capture time of the frame the run used
    var present: Bool
    var fraction: Double           // crosswalk pixels / valid letterbox pixels
    var confidence = 0.0           // mean probability over the chosen footprint
    var components = 0             // separate footprints of at least minCells on the ground grid
    var near = Double.nan          // near / far edge of the chosen footprint (camera heights)
    var far = Double.nan
    var lateral = Double.nan       // X of its centroid (camera heights, negative = left)
    var side = "unknown"           // left | ahead | right of the walking corridor
    var onPath = false
    var angleDeg = Double.nan      // crossing direction relative to the walking direction (axial, right positive)
    var elongation = Double.nan
    var aligned: Bool?             // nil when the crossing or the walking direction is unknown
    var truncated = false          // the footprint reaches the image bottom: the user may already be on it
    var walkingState = "unknown"
}

enum CrossingObserver {
    static let pixelProb: Float = 0.5, presenceThreshold = 0.005, gridX = (-6.0, 6.0), gridZ = (0.5, 12.0),
               gridStep = 0.1, minCells = 30, minElongation = 1.4, alignedDeg = 20.0

    /// Python's float modulo (result has the sign of m), used to fold axial angles.
    static func pyMod(_ x: Double, _ m: Double) -> Double {
        let r = fmod(x, m)
        return r != 0 && (r < 0) != (m < 0) ? r + m : r
    }

    /// np.arange(start, stop + 1e-6, step): numpy fills start + i * (x1 - start) with a fused multiply-add.
    static func arange(_ start: Double, _ stop: Double, _ step: Double) -> [Double] {
        let n = Int(((stop + 1e-6 - start) / step).rounded(.up)), delta = (start + step) - start
        return (0..<n).map { $0 == 0 ? start : $0 == 1 ? start + step : start.addingProduct(Double($0), delta) }
    }

    /// (scale, left, top, width, height) of the image inside the S x S letterbox, as training rounded it.
    static func letterboxBox(_ S: Int, _ W: Double, _ H: Double) -> (Double, Int, Int, Int, Int) {
        let r = Double(S) / max(W, H)
        let nw = Int((W * r).rounded(.toNearestOrEven)), nh = Int((H * r).rounded(.toNearestOrEven))
        return (r, (S - nw) / 2, (S - nh) / 2, nw, nh)
    }

    /// cv2.remap with INTER_LINEAR and BORDER_REPLICATE on a float map: positions are rounded to 1/32 pixel and the
    /// four neighbours weighted with that fixed-point table, as OpenCV does.
    static func sample(_ prob: [Float], _ S: Int, _ x: Float, _ y: Float) -> Float {
        // OpenCV 5.1 samples float maps exactly (checked: 8e-8 against cv2.remap), not on a 1/32 grid
        let x0 = Int(x.rounded(.down)), y0 = Int(y.rounded(.down))
        let ax = x - Float(x0), ay = y - Float(y0)
        func at(_ r: Int, _ c: Int) -> Float { prob[min(max(r, 0), S - 1) * S + min(max(c, 0), S - 1)] }
        let w0 = (1 - ay) * (1 - ax), w1 = (1 - ay) * ax, w2 = ay * (1 - ax), w3 = ay * ax
        return at(y0, x0) * w0 + at(y0, x0 + 1) * w1 + at(y0 + 1, x0) * w2 + at(y0 + 1, x0 + 1) * w3
    }

    /// numpy.percentile with linear interpolation.
    static func percentile(_ sorted: [Double], _ q: Double) -> Double {
        let i = q / 100 * Double(sorted.count - 1), lo = Int(i.rounded(.down)), hi = min(lo + 1, sorted.count - 1)
        let t = i - Double(lo), a = sorted[lo], b = sorted[hi]
        return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t
    }

    /// prob: the S x S P(crosswalk) map in model-input (letterbox) coordinates, row-major. W, H: the canonical camera
    /// image; t its capture time; hz its horizon from gravity (nil: level-camera prior); cfg with the frame's focal ratio.
    static func observe(_ prob: [Float], S: Int, W: Double, H: Double, t: Double, hz: Horizon?, cfg: SpatialConfig,
                        walking: Walking) -> CrossingObservation {
        let hz = WalkingEstimator.withWalking(hz ?? Geo.priorHorizon(W, H, cfg), psi: walking.psi, sd: walking.sd, W, H, cfg)
        let (r, left, top, nw, nh) = letterboxBox(S, W, H)
        var positives = 0
        for v in top..<(top + nh) { for u in left..<(left + nw) where prob[v * S + u] >= pixelProb { positives += 1 } }
        let fraction = Double(positives) / Double(nw * nh)
        var obs = CrossingObservation(t: t, present: fraction >= presenceThreshold, fraction: fraction,
                                      walkingState: walking.state)
        // Ground grid: rows = distance Z, columns = lateral X; p is nil outside the image or above the horizon
        let xs = arange(gridX.0, gridX.1, gridStep), zs = arange(gridZ.0, gridZ.1, gridStep)
        let cols = xs.count, rows = zs.count
        var p = [Float?](repeating: nil, count: rows * cols), bottom = [Bool](repeating: false, count: rows * cols)
        for i in 0..<rows {
            for j in 0..<cols {
                let (u, v) = Geo.groundToImage(xs[j], zs[i], hz, W, H, cfg)
                guard u.isFinite && v.isFinite && u >= 0 && u < W && v >= 0 && v < H else { continue }
                p[i * cols + j] = sample(prob, S, Float(Double(left) + (u + 0.5) * r - 0.5),
                                         Float(Double(top) + (v + 0.5) * r - 0.5))
                bottom[i * cols + j] = v >= H * (1 - cfg.edgeMargin)
            }
        }
        let components = labelComponents(p.map { ($0 ?? 0) >= pixelProb }, rows: rows, cols: cols)
        let k = cfg.corridorHalfWidth
        obs.components = components.filter { $0.count >= minCells }.count
        // Prefer the footprint that overlaps the walking corridor and starts nearest; otherwise the largest
        var best: [Int]?, bestKey: (Int, Double)?      // (on path as 0 / 1, then nearest or largest)
        for cells in components where cells.count >= minCells {
            let onPath = cells.contains { abs(xs[$0 % cols]) <= k }
            let key = (onPath ? 1 : 0, onPath ? -cells.map { zs[$0 / cols] }.min()! : Double(cells.count))
            if bestKey == nil || key > bestKey! { (best, bestKey) = (cells, key) }
        }
        guard obs.present, let cells = best else { return obs }
        let X = cells.map { xs[$0 % cols] }, Z = cells.map { zs[$0 / cols] }, n = Double(cells.count)
        obs.confidence = cells.map { Double(p[$0]!) }.reduce(0, +) / n
        let zSorted = Z.sorted()
        (obs.near, obs.far) = (percentile(zSorted, 5), percentile(zSorted, 95))
        obs.lateral = X.reduce(0, +) / n
        obs.onPath = X.contains { abs($0) <= k }
        obs.side = obs.onPath ? "ahead" : (obs.lateral < 0 ? "left" : "right")
        obs.truncated = cells.contains { bottom[$0] }
        // Long axis of the footprint on the ground (2 x 2 covariance, closed-form eigen decomposition); an axis has no
        // sign, so it is folded into -90..90 degrees
        let mz = Z.reduce(0, +) / n
        var a = 0.0, b = 0.0, c = 0.0
        for (x, z) in zip(X, Z) { a += (x - obs.lateral) * (x - obs.lateral); b += (x - obs.lateral) * (z - mz); c += (z - mz) * (z - mz) }
        (a, b, c) = (a / (n - 1), b / (n - 1), c / (n - 1))
        let half = ((a - c) * (a - c) / 4 + b * b).squareRoot()
        let (major, minor) = ((a + c) / 2 + half, (a + c) / 2 - half)
        obs.elongation = (major / max(minor, 1e-9)).squareRoot()
        let phi = 0.5 * atan2(2 * b, a - c)              // direction of the major axis in (X, Z)
        obs.angleDeg = pyMod(atan2(cos(phi), sin(phi)) * 180 / .pi + 90, 180) - 90
        if obs.elongation < minElongation {
            obs.angleDeg = .nan
        } else if walking.known {
            obs.aligned = abs(obs.angleDeg) <= alignedDeg
        }
        return obs
    }

    /// 8-connected components of a rows x cols mask, as lists of cell indices, in the order cv2.connectedComponents
    /// numbers them: by the first 2 x 2 block (block raster order) each component occupies.
    static func labelComponents(_ mask: [Bool], rows: Int, cols: Int) -> [[Int]] {
        var label = [Int](repeating: -1, count: mask.count), out: [[Int]] = []
        for start in mask.indices where mask[start] && label[start] < 0 {
            var cells = [start], i = 0
            label[start] = out.count
            while i < cells.count {
                let (r, c) = (cells[i] / cols, cells[i] % cols)
                i += 1
                for dr in -1...1 {
                    for dc in -1...1 {
                        let (rr, cc) = (r + dr, c + dc)
                        guard rr >= 0, rr < rows, cc >= 0, cc < cols, mask[rr * cols + cc], label[rr * cols + cc] < 0
                        else { continue }
                        label[rr * cols + cc] = out.count
                        cells.append(rr * cols + cc)
                    }
                }
            }
            out.append(cells)
        }
        let blockCols = (cols + 1) / 2
        func firstBlock(_ cells: [Int]) -> Int { cells.map { ($0 / cols / 2) * blockCols + ($0 % cols) / 2 }.min()! }
        return out.sorted { firstBlock($0) < firstBlock($1) }
    }

    /// P(crosswalk) of the Core ML logits (2 planes of S x S): 1 / (1 + exp(l0 - l1)), clipped as prob_from_logits.
    static func probability(logits: [Float], S: Int) -> [Float] {
        (0..<(S * S)).map { 1 / (1 + exp(min(max(logits[$0] - logits[S * S + $0], -60), 60))) }
    }
}
