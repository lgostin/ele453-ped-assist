import AVFoundation
import Foundation
import QuartzCore

/// Records one session folder: video.mov (sensor frames, HEVC), frames.csv (one row per camera frame, written or
/// dropped), motion.csv, optional depth/ and confidence/ PNGs, and session.json.
///
/// Threading: `append(frame:)` and `finish` run on the camera queue, which owns the video writer; `append(motion:)`
/// runs on the motion queue. All file writes happen on a private queue, so the camera loop never waits for storage.
final class SessionRecorder {
    let folder: URL
    private var info: SessionInfo
    // .workItem drains the autorelease pool after every write (ImageIO and FileHandle autorelease buffers; this queue
    // may never idle during a recording)
    private let io = DispatchQueue(label: "recording.io", qos: .utility, autoreleaseFrequency: .workItem)
    private let framesFile: FileHandle
    private let motionFile: FileHandle
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var nextVideoIndex = 0
    private var failure: String?

    // Shared between the camera, motion and io queues
    private let lock = NSLock()
    private var pendingDepthWrites = 0
    private var acceptingMotion = true
    private var counts: [String: UInt64] = [:]
    // 20 dropped 0.75 % of depth maps in a 14 min walk (storage stalls); 60 maps hold about 9 MB
    private let maxPendingDepthWrites = 60

    init(folder: URL, info: SessionInfo) throws {
        self.folder = folder
        self.info = info
        let fm = FileManager.default
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        if info.depthEnabled {
            try fm.createDirectory(at: folder.appendingPathComponent("depth"), withIntermediateDirectories: true)
            try fm.createDirectory(at: folder.appendingPathComponent("confidence"), withIntermediateDirectories: true)
        }
        framesFile = try Self.csv(folder.appendingPathComponent("frames.csv"), header: RecordingFormat.framesHeader)
        motionFile = try Self.csv(folder.appendingPathComponent("motion.csv"), header: RecordingFormat.motionHeader)
        try writeInfo()
    }

    private static func csv(_ url: URL, header: [String]) throws -> FileHandle {
        try (header.joined(separator: ",") + "\n").write(to: url, atomically: true, encoding: .utf8)
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        return handle
    }

    private func count(_ key: String, _ n: UInt64 = 1) {
        lock.lock()
        counts[key, default: 0] += n
        lock.unlock()
    }

    // Camera queue
    func append(frame: CameraFrame) {
        count("frames_received")
        if writer == nil && failure == nil { startWriter(with: frame) }
        var status = "written", index = -1
        if let input, let adaptor, let writer, writer.status == .writing {
            if !input.isReadyForMoreMediaData {
                status = "dropped_encoder_busy"
            } else if !adaptor.append(frame.pixelBuffer,
                                      withPresentationTime: CMTime(seconds: frame.timestamp, preferredTimescale: 1_000_000)) {
                status = "dropped_append_failed"
                failure = writer.error?.localizedDescription ?? "append failed"
            } else {
                index = nextVideoIndex
                nextVideoIndex += 1
            }
        } else {
            status = "dropped_writer_unavailable"
        }
        count(index >= 0 ? "frames_written" : "frames_dropped")
        let depth = saveDepth(frame)
        let row = RecordingFormat.frameRow(frame, videoIndex: index, status: status, depth: depth) + "\n"
        io.async { self.framesFile.write(Data(row.utf8)) }
    }

    private func startWriter(with frame: CameraFrame) {
        do {
            let writer = try AVAssetWriter(outputURL: folder.appendingPathComponent("video.mov"), fileType: .mov)
            // Fragments keep everything up to the last fragment readable if the app is killed mid-recording
            writer.movieFragmentInterval = CMTime(seconds: 2, preferredTimescale: 600)
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.hevc,
                AVVideoWidthKey: frame.sensorWidth, AVVideoHeightKey: frame.sensorHeight,
                AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 20_000_000,
                                                  AVVideoExpectedSourceFrameRateKey: 30]])
            input.expectsMediaDataInRealTime = true
            writer.add(input)
            // The adaptor appends ARKit's pixel buffers directly (no copy); it must exist before writing starts
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
            guard writer.startWriting() else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
            // Presentation times are the uptime timestamps, so the file starts at the first frame's timestamp
            writer.startSession(atSourceTime: CMTime(seconds: frame.timestamp, preferredTimescale: 1_000_000))
            self.writer = writer
            self.input = input
            self.adaptor = adaptor
            info.startUptime = frame.timestamp
            info.sensorWidth = frame.sensorWidth
            info.sensorHeight = frame.sensorHeight
        } catch {
            failure = "video writer: \(error.localizedDescription)"
        }
    }

    /// Copies depth out of the ARKit buffers now; the PNG encoding happens later, unless too much is queued.
    private func saveDepth(_ frame: CameraFrame) -> String {
        guard info.depthEnabled else { return "disabled" }
        guard let depthBuffer = frame.depth, let confBuffer = frame.depthConfidence else { return "none" }
        lock.lock()
        let busy = pendingDepthWrites >= maxPendingDepthWrites
        if !busy { pendingDepthWrites += 1 }
        // Logged in session.json, so a real recording shows how close the queue came to its limit
        counts["depth_queue_peak"] = max(counts["depth_queue_peak", default: 0], UInt64(pendingDepthWrites))
        lock.unlock()
        if busy {
            count("depth_dropped")
            return "dropped_backlog"
        }
        let depth = DepthPNG.millimetres(depthBuffer), conf = DepthPNG.bytes(confBuffer)
        let name = "\(frame.id).png"
        io.async {
            let ok = DepthPNG.write16(depth.values, width: depth.width, height: depth.height,
                                      to: self.folder.appendingPathComponent("depth/\(name)"))
                && DepthPNG.write8(conf.values, width: conf.width, height: conf.height,
                                   to: self.folder.appendingPathComponent("confidence/\(name)"))
            self.count(ok ? "depth_written" : "depth_write_failed")
            self.lock.lock()
            self.pendingDepthWrites -= 1
            self.lock.unlock()
        }
        return "ok"
    }

    // Motion queue
    func append(motion: MotionSample) {
        lock.lock()
        let open = acceptingMotion
        lock.unlock()
        guard open else { return }
        count("motion_samples")
        let row = RecordingFormat.motionRow(motion) + "\n"
        io.async { self.motionFile.write(Data(row.utf8)) }
    }

    /// Camera queue. Closes the video, flushes every pending write, then rewrites session.json.
    func finish(stopUptime: TimeInterval, extraCounts: [String: UInt64], completion: @escaping (SessionInfo) -> Void) {
        lock.lock()
        acceptingMotion = false
        lock.unlock()
        info.stopUptime = stopUptime
        let finishStart = CACurrentMediaTime()
        let done = {
            self.io.async {
                // Time from stop to the last pending write: the shutdown delay the user waits for
                self.count("finish_drain_ms", UInt64((CACurrentMediaTime() - finishStart) * 1000))
                try? self.framesFile.close()
                try? self.motionFile.close()
                self.lock.lock()
                self.info.counts = self.counts.merging(extraCounts) { $1 }
                self.lock.unlock()
                if let failure = self.failure ?? (self.writer?.status == .failed ? self.writer?.error?.localizedDescription : nil) {
                    self.info.status = "failed: \(failure)"
                } else {
                    self.info.status = self.nextVideoIndex > 0 ? "complete" : "failed: no frames written"
                }
                try? self.writeInfo()
                completion(self.info)
            }
        }
        guard let writer, writer.status == .writing else { return done() }
        input?.markAsFinished()
        writer.finishWriting(completionHandler: done)
    }

    private func writeInfo() throws {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(info).write(to: folder.appendingPathComponent("session.json"))
    }
}
