import CoreImage
import MetalKit
import SwiftUI

/// The newest camera buffer for the preview. Holding one buffer keeps ARKit's buffer pool free.
final class PreviewFrameSlot {
    private let lock = NSLock()
    private var buffer: CVPixelBuffer?

    func update(_ b: CVPixelBuffer) {
        lock.lock()
        buffer = b
        lock.unlock()
    }

    func latest() -> CVPixelBuffer? {
        lock.lock()
        defer { lock.unlock() }
        return buffer
    }
}

/// Live preview of the canonical image, aspect-filled exactly as OverlayView maps boxes
/// (FrameGeometry.aspectFill), drawn with Core Image into a Metal view at display rate.
struct CameraPreview: UIViewRepresentable {
    let slot: PreviewFrameSlot

    func makeCoordinator() -> Renderer { Renderer(slot: slot) }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: context.coordinator.device)
        view.framebufferOnly = false
        view.preferredFramesPerSecond = 30
        view.backgroundColor = .black
        view.delegate = context.coordinator
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {}

    final class Renderer: NSObject, MTKViewDelegate {
        let device = MTLCreateSystemDefaultDevice()
        private let slot: PreviewFrameSlot
        private lazy var commands = device?.makeCommandQueue()
        private lazy var context = device.map { CIContext(mtlDevice: $0) }

        init(slot: PreviewFrameSlot) {
            self.slot = slot
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let buffer = slot.latest(), let context, let drawable = view.currentDrawable,
                  let commandBuffer = commands?.makeCommandBuffer() else { return }
            let image = CIImage(cvPixelBuffer: buffer).oriented(.right)
            let size = view.drawableSize
            let fill = FrameGeometry.aspectFill(image: image.extent.size, view: size)
            // The placement is centred, so the bottom-left origin of Core Image gives the same vertical offset
            let placed = image
                .transformed(by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
                .transformed(by: CGAffineTransform(scaleX: fill.scale, y: fill.scale))
                .transformed(by: CGAffineTransform(translationX: fill.offset.x, y: fill.offset.y))
            context.render(placed, to: drawable.texture, commandBuffer: commandBuffer,
                           bounds: CGRect(origin: .zero, size: size), colorSpace: CGColorSpaceCreateDeviceRGB())
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}
