import Foundation

/// Sections 6 and 7 of DEPTH_HAZARDS_SPEC.md: level changes along each lateral column of the height grid, then the
/// laterally closed connected components of the edge cells (depth_hazards.edges / edge_cell / components).
extension DepthHazards {
    /// Drop and rise masks (nz x nx) and the components: all drops, then all rises.
    static func levelChanges(_ h: [Double], _ groundY: Double) -> ([Bool], [Bool], [Component]) {
        var drop = [Bool](repeating: false, count: nz * nx), rise = drop
        var dhMap = [Double](repeating: 0, count: nz * nx)
        for x in 0..<nx {
            let height = { (z: Int) in h[z * nx + x] }
            let col = (0..<nz).filter { height($0).isFinite }
            var connected = !col.isEmpty && abs(height(col[0]) - groundY) <= groundTol
            for k in 0..<max(col.count - 1, 0) {
                let a = col[k], b = col[k + 1]
                let ahead = col[(k + 1)...].filter { $0 - a <= gap }
                let far = col[(k + 1)...].filter { $0 - a <= gapDrop }
                if connected && !ahead.isEmpty {
                    // First index of the minimum (maximum), as NumPy's argmin (argmax)
                    var lo = far[0], hi = ahead[0]
                    for j in far where height(j) < height(lo) { lo = j }
                    for j in ahead where height(j) > height(hi) { hi = j }
                    let dLo = height(lo) - height(a), dHi = height(hi) - height(a)
                    let need = lo - a <= gap ? minGrade : minGradeHidden
                    if dLo <= -minDrop && -dLo / (Double(lo - a) * cell) >= need {
                        let e = edgeCell(height, a, far, -1)
                        drop[e * nx + x] = true
                        dhMap[e * nx + x] = dLo
                        break                                  // the first level change of a column is the one ahead
                    } else if minRise <= dHi && dHi <= maxRise && dHi / (Double(hi - a) * cell) >= minGrade {
                        // A kerb or step has a flat top: >= 2 of the next 3 rows within `plateau` (empty rows fail)
                        let flat = (hi + 1..<min(hi + 4, nz)).filter { abs(height($0) - height(hi)) <= plateau }.count
                        if flat >= 2 {
                            let e = edgeCell(height, a, ahead, 1)
                            rise[e * nx + x] = true
                            dhMap[e * nx + x] = dHi
                            break
                        }
                    }
                }
                // The user's surface continues through gentle changes only (a slope, or less than groundTol)
                let dh = height(b) - height(a), dz = Double(b - a) * cell
                connected = connected && b - a <= gap && (abs(dh) / dz < minGrade || abs(dh) < groundTol)
            }
        }
        let comps = components(drop, dhMap, groundY, "elevation_drop") + components(rise, dhMap, groundY, "elevation_rise")
        return (drop, rise, comps)
    }

    /// The last cell (a or one of `cells`) before the first that is more than groundTol below (sign -1) or above (+1) a.
    static func edgeCell(_ height: (Int) -> Double, _ a: Int, _ cells: [Int], _ sign: Double) -> Int {
        var last = a
        for b in cells {
            if sign * (height(b) - height(a)) > groundTol { break }
            last = b
        }
        return last
    }

    /// Closing with a 1 x closeCells lateral kernel (cells outside the grid ignored), 8-connected components, width
    /// filter; dh = median over the component's cells that were in the unclosed mask.
    static func components(_ mask: [Bool], _ dhMap: [Double], _ groundY: Double, _ kind: String) -> [Component] {
        let r = closeCells / 2
        func lateral(_ m: [Bool], any: Bool) -> [Bool] {
            (0..<nz * nx).map { i in
                let z = i / nx, x = i % nx
                let window = (max(x - r, 0)...min(x + r, nx - 1)).map { m[z * nx + $0] }
                return any ? window.contains(true) : !window.contains(false)
            }
        }
        let closed = lateral(lateral(mask, any: true), any: false)
        var label = [Int](repeating: 0, count: nz * nx), out: [Component] = []
        for seed in 0..<nz * nx where closed[seed] && label[seed] == 0 {
            // Flood fill one component, tracking its bounding box
            label[seed] = 1
            var stack = [seed], members: [Int] = []
            var (left, top, rightX, bottom) = (nx, nz, -1, -1)
            while let i = stack.popLast() {
                members.append(i)
                let z = i / nx, x = i % nx
                (left, rightX, top, bottom) = (min(left, x), max(rightX, x), min(top, z), max(bottom, z))
                for dz in -1...1 {
                    for dx in -1...1 {
                        let zz = z + dz, xx = x + dx, j = zz * nx + xx
                        guard zz >= 0, zz < nz, xx >= 0, xx < nx, closed[j], label[j] == 0 else { continue }
                        label[j] = 1
                        stack.append(j)
                    }
                }
            }
            let w = rightX - left + 1, n = bottom - top + 1
            guard Double(w) * cell >= minWidth else { continue }
            let dh = members.filter { mask[$0] }.map { dhMap[$0] }.sorted()
            let median = dh.count % 2 == 1 ? dh[dh.count / 2] : (dh[dh.count / 2 - 1] + dh[dh.count / 2]) / 2
            out.append(Component(kind: kind, zNear: z0 + cell * Double(top), zFar: z0 + cell * Double(top + n),
                                 xLeft: -xHalf + cell * Double(left), xRight: -xHalf + cell * Double(left + w),
                                 dh: median, widthM: Double(w) * cell, groundY: groundY))
        }
        return out
    }
}
