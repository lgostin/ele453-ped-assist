import SwiftUI

/// Boxes and masks of the enabled models over the preview, in the preview's aspect-fill placement.
/// Results older than `staleAfter` are drawn grey and labelled with their age: an old box is never shown as current.
struct OverlayView: View {
    let model: AppModel
    var staleAfter: TimeInterval = 1.0

    private static let colors: [Color] = [.yellow, .orange, .cyan, .pink, .mint, .purple]

    var body: some View {
        Canvas { ctx, size in
            for (n, spec) in model.specs.enumerated() {
                guard model.statuses[spec.id]?.enabled == true, let result = model.results[spec.id] else { continue }
                let frame = CGSize(width: result.frameWidth, height: result.frameHeight)
                let fill = FrameGeometry.aspectFill(image: frame, view: size)
                let age = model.now - result.captureTimestamp
                let stale = age > staleAfter
                let color = stale ? Color.gray : Self.colors[n % Self.colors.count]
                switch result.output {
                case .detections(let dets):
                    for d in dets {
                        let r = CGRect(x: fill.offset.x + d.box.minX * fill.scale, y: fill.offset.y + d.box.minY * fill.scale,
                                       width: d.box.width * fill.scale, height: d.box.height * fill.scale)
                        ctx.stroke(Path(r), with: .color(color), lineWidth: 2)
                        let label = "\(d.cls) \(String(format: "%.2f", d.conf))" + (stale ? String(format: " stale %.1fs", age) : "")
                        ctx.draw(Text(label).font(.caption2.bold()).foregroundColor(color),
                                 at: CGPoint(x: r.minX + 2, y: r.minY - 2), anchor: .bottomLeading)
                    }
                case .segmentation:
                    // The mask covers the whole canonical frame (padding already removed)
                    guard !stale, let image = model.maskImages[spec.id] else { continue }
                    ctx.draw(Image(decorative: image, scale: 1),
                             in: CGRect(x: fill.offset.x, y: fill.offset.y,
                                        width: frame.width * fill.scale, height: frame.height * fill.scale))
                }
            }
        }
        .allowsHitTesting(false)
    }
}
