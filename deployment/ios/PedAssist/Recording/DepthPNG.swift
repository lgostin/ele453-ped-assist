import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Depth and confidence maps as PNG files that OpenCV reads with cv2.IMREAD_UNCHANGED.
enum DepthPNG {
    /// Float32 metres -> uint16 millimetres, 0 for invalid or out-of-range values. Copies the data, so the ARKit
    /// buffer can be released before the file is written.
    static func millimetres(_ depth: CVPixelBuffer) -> (width: Int, height: Int, values: [UInt16]) {
        CVPixelBufferLockBaseAddress(depth, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depth, .readOnly) }
        let w = CVPixelBufferGetWidth(depth), h = CVPixelBufferGetHeight(depth)
        let rowBytes = CVPixelBufferGetBytesPerRow(depth)
        let base = CVPixelBufferGetBaseAddress(depth)!
        var out = [UInt16](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = (base + y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in 0..<w {
                let mm = row[x] * 1000
                out[y * w + x] = mm.isFinite && mm > 0 && mm < 65535 ? UInt16(mm.rounded()) : 0
            }
        }
        return (w, h, out)
    }

    /// 8-bit confidence map copied out of the ARKit buffer.
    static func bytes(_ buffer: CVPixelBuffer) -> (width: Int, height: Int, values: [UInt8]) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        var out = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w { out[y * w + x] = base[y * rowBytes + x] }
        }
        return (w, h, out)
    }

    static func write16(_ values: [UInt16], width: Int, height: Int, to url: URL) -> Bool {
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
        return write(data, width: width, height: height, bits: 16, info: info, to: url)
    }

    static func write8(_ values: [UInt8], width: Int, height: Int, to url: URL) -> Bool {
        write(Data(values), width: width, height: height, bits: 8, info: CGBitmapInfo(), to: url)
    }

    private static func write(_ data: Data, width: Int, height: Int, bits: Int, info: CGBitmapInfo, to url: URL) -> Bool {
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: bits, bitsPerPixel: bits,
                                  bytesPerRow: width * bits / 8, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: info,
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { return false }
        CGImageDestinationAddImage(dest, image, nil)
        return CGImageDestinationFinalize(dest)
    }
}
