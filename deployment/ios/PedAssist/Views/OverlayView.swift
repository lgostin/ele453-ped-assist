import SwiftUI

/// Boxes and masks of the enabled models over the preview, in the preview's aspect-fill placement. With Model 3
/// running, its spatial result replaces the raw 3A / 3B boxes: the walking corridor, and each hazard coloured by path
/// state (in red, uncertain orange, out grey), dashed while persisted or predicted (not seen on this frame), with
/// class, distance in camera heights and age. "!" marks announcement eligibility (developer view; nothing is spoken).
/// Results older than `staleAfter` are grey with their age: an old observation is never shown as current.
struct OverlayView: View {
    let model: AppModel
    var staleAfter: TimeInterval = 1.0

    private static let colors: [Color] = [.yellow, .orange, .cyan, .pink, .mint, .purple]
    // Model 2 classes by meaning; vehicle lights are context only (never a pedestrian signal) and drawn dashed
    private static let signalColors: [String: Color] = ["ped_go": .green, "ped_stop": .red, "ped_countdown": .orange,
                                                        "ped_unknown": .white, "aps_button": .cyan, "veh_red": .red,
                                                        "veh_yellow": .yellow, "veh_green": .green, "veh_unknown": .gray]

    var body: some View {
        Canvas { ctx, size in
            let m3 = model.model3.flatMap { model.now - $0.t < staleAfter ? $0 : nil }
            if let m3 { drawModel3(m3, in: &ctx, size: size) }
            for (n, spec) in model.specs.enumerated() {
                guard model.statuses[spec.id]?.enabled == true, let result = model.results[spec.id] else { continue }
                if m3 != nil && model.model3Live.sources[spec.id] != nil { continue }
                let frame = CGSize(width: result.frameWidth, height: result.frameHeight)
                let fill = FrameGeometry.aspectFill(image: frame, view: size)
                let age = model.now - result.captureTimestamp
                let stale = age > staleAfter
                let color = stale ? Color.gray : Self.colors[n % Self.colors.count]
                switch result.output {
                case .detections(let dets):
                    for d in dets {
                        let r = place(d.box, fill)
                        let c = stale ? color : (spec.role == "signals" ? Self.signalColors[d.cls] ?? color : color)
                        let dash: [CGFloat] = d.cls.hasPrefix("veh_") ? [4, 3] : []
                        ctx.stroke(Path(r), with: .color(c), style: StrokeStyle(lineWidth: 2, dash: dash))
                        let label = "\(d.cls) \(String(format: "%.2f", d.conf))" + (stale ? String(format: " stale %.1fs", age) : "")
                        ctx.draw(Text(label).font(.caption2.bold()).foregroundColor(c),
                                 at: CGPoint(x: r.minX + 2, y: r.minY - 2), anchor: .bottomLeading)
                    }
                case .segmentation(let m):
                    // The mask covers the whole canonical frame (padding already removed)
                    guard !stale, let image = model.maskImages[spec.id] else { continue }
                    ctx.draw(Image(decorative: image, scale: 1),
                             in: CGRect(x: fill.offset.x, y: fill.offset.y,
                                        width: frame.width * fill.scale, height: frame.height * fill.scale))
                    // The measured fraction of valid pixels against Lola's presence threshold (developer view)
                    let label = String(format: "crosswalk %.2f%% of image (presence ≥ 0.50%%)", 100 * m.crosswalkFraction)
                    ctx.draw(Text(label).font(.caption.bold()).foregroundColor(.green),
                             at: CGPoint(x: 12, y: size.height * 0.2), anchor: .leading)
                }
            }
        }
        .allowsHitTesting(false)
    }

    private func place(_ b: CGRect, _ fill: (scale: CGFloat, offset: CGPoint)) -> CGRect {
        CGRect(x: fill.offset.x + b.minX * fill.scale, y: fill.offset.y + b.minY * fill.scale,
               width: b.width * fill.scale, height: b.height * fill.scale)
    }

    private func drawModel3(_ out: Model3Output, in ctx: inout GraphicsContext, size: CGSize) {
        let fill = FrameGeometry.aspectFill(image: CGSize(width: out.width, height: out.height), view: size)
        var cfg = SpatialConfig()
        cfg.focalRatio = out.focalRatio
        let corridor = Geo.corridor(out.horizon, out.width, out.height, cfg)
        if corridor.count >= 3 {
            var path = Path()
            path.addLines(corridor.map { CGPoint(x: fill.offset.x + $0.0 * fill.scale, y: fill.offset.y + $0.1 * fill.scale) })
            path.closeSubpath()
            ctx.fill(path, with: .color(.white.opacity(0.12)))
            ctx.stroke(path, with: .color(.white.opacity(0.5)), lineWidth: 1)
        }
        for h in out.hazards {
            let color: Color = h.path == "in" ? .red : (h.path == "uncertain" ? .orange : .gray)
            let r = place(CGRect(x: h.box.x1, y: h.box.y1, width: h.box.x2 - h.box.x1, height: h.box.y2 - h.box.y1), fill)
            let fresh = h.status == "observed"
            ctx.stroke(Path(r), with: .color(color), style: StrokeStyle(lineWidth: h.eligible ? 4 : 2, dash: fresh ? [] : [6, 4]))
            let d = h.distance.isFinite ? String(format: " %.1fh", h.distance) : ""
            let age = fresh ? "" : String(format: " %@ %.1fs", h.status, h.ageS)
            // LiDAR edges carry their measured height change (metadata of the observation the track last matched)
            let dh = h.meta.map { String(format: " %+.2fm", $0.heightChangeM) } ?? ""
            let label = (h.eligible ? "! " : "") + h.cls + dh + d + " \(h.path)" + age
            ctx.draw(Text(label).font(.caption2.bold()).foregroundColor(color),
                     at: CGPoint(x: r.minX + 2, y: r.minY - 2), anchor: .bottomLeading)
        }
    }
}
