import Observation
import QuartzCore
import UIKit

/// Per-model diagnostics shown in the panel.
struct ModelStatus {
    var state: ModelState = .missing
    var enabled = false
    var runs = 0
    var timings = Timings()        // exponential moving averages, ms
    var rateHz = 0.0               // results per second (moving average)
    var lastFinished: TimeInterval?
}

/// Wires the single camera stream to its consumers: preview, recorder and inference. UI state lives on the main
/// thread; the frame path runs on the camera queue and only hands frames over.
@Observable
final class AppModel {
    @ObservationIgnored let camera = ARCameraSource()
    @ObservationIgnored let motion = MotionSource()
    @ObservationIgnored let inference = InferenceRunner(specs: ModelCatalog.bundled())
    @ObservationIgnored let preview = PreviewFrameSlot()

    var cameraStatus = ARCameraSource.isSupported ? "Starting camera" : "ARKit unavailable (simulator?)"
    var tracking = "-"
    var frameSize = CGSize(width: 1440, height: 1920)   // canonical, updated from the frames
    var cameraFPS = 0.0
    var framesReceived: UInt64 = 0
    var framesMissedByARKit: UInt64 = 0
    var inferenceSkipped: UInt64 = 0
    var depthAvailable = false
    var statuses: [String: ModelStatus] = [:]
    var results: [String: ModelResult] = [:]
    var maskImages: [String: CGImage] = [:]
    var isRecording = false
    var recordingMessage = ""
    var thermal = DeviceDiagnostics.thermalState
    var footprintMB = 0.0
    var availableMB = 0.0
    var now = CACurrentMediaTime()
    var videoFormat = "-"
    var benchmarkStatus = ""
    var loadTimesMs: [String: Double] = [:]

    // The recorder is shared by the camera and motion queues (guarded by `lock`); the rest is camera-queue only
    @ObservationIgnored private let lock = NSLock()
    @ObservationIgnored private var recorder: SessionRecorder?
    @ObservationIgnored private var missedAtRecordingStart: UInt64 = 0
    @ObservationIgnored private var fpsWindow: (frames: UInt64, time: TimeInterval)?
    @ObservationIgnored private var timer: Timer?
    @ObservationIgnored private var benchmark: Benchmark?
    // Launch arguments "-benchmark [seconds]" start a benchmark once the camera and the models are ready
    @ObservationIgnored private var autoBenchmark = ProcessInfo.processInfo.arguments.contains("-benchmark")

    var specs: [ModelSpec] { inference.specs }

    init() {
        for spec in specs { statuses[spec.id] = ModelStatus() }
        camera.onStatus = { message in DispatchQueue.main.async { self.cameraStatus = message } }
        camera.onFrame = { [weak self] frame in self?.handle(frame) }
        motion.onSample = { [weak self] sample in self?.activeRecorder()?.append(motion: sample) }
        inference.onState = { id, state in DispatchQueue.main.async { self.statuses[id]?.state = state } }
        inference.onLoaded = { id, ms in DispatchQueue.main.async { self.loadTimesMs[id] = ms } }
        inference.onResult = { result in
            let mask = Self.maskImage(result)
            DispatchQueue.main.async { self.store(result, mask: mask) }
        }
        inference.loadModels()
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in self?.refresh() }
    }

    private func activeRecorder() -> SessionRecorder? {
        lock.lock()
        defer { lock.unlock() }
        return recorder
    }

    // Camera queue: hand the frame to every consumer, never wait for one
    private func handle(_ frame: CameraFrame) {
        preview.update(frame.pixelBuffer)
        activeRecorder()?.append(frame: frame)
        inference.submit(frame)
        guard frame.id % 15 == 0 else { return }
        var fps = 0.0
        if let w = fpsWindow, frame.timestamp > w.time { fps = Double(frame.id - w.frames) / (frame.timestamp - w.time) }
        fpsWindow = (frame.id, frame.timestamp)
        let missed = camera.framesMissedByARKit, depth = frame.depth != nil
        let size = CGSize(width: frame.canonicalWidth, height: frame.canonicalHeight)
        let format = camera.videoFormat.map(ARCameraSource.describe) ?? "-"
        DispatchQueue.main.async {
            self.videoFormat = format
            self.cameraStatus = "Camera running"
            self.tracking = frame.tracking
            self.frameSize = size
            self.cameraFPS = fps
            self.framesReceived = frame.id
            self.framesMissedByARKit = missed
            self.depthAvailable = depth
        }
    }

    private func store(_ result: ModelResult, mask: CGImage?) {
        guard var s = statuses[result.modelID], s.enabled else { return }
        let a = 0.1   // smoothing of the moving averages
        s.timings.preprocessMs += a * (result.timings.preprocessMs - s.timings.preprocessMs)
        s.timings.inferenceMs += a * (result.timings.inferenceMs - s.timings.inferenceMs)
        s.timings.postprocessMs += a * (result.timings.postprocessMs - s.timings.postprocessMs)
        if let last = s.lastFinished, result.finishedTimestamp > last {
            s.rateHz += a * (1 / (result.finishedTimestamp - last) - s.rateHz)
        }
        s.lastFinished = result.finishedTimestamp
        s.runs += 1
        statuses[result.modelID] = s
        benchmark?.record(result)
        results[result.modelID] = result
        maskImages[result.modelID] = mask
    }

    private func refresh() {
        now = CACurrentMediaTime()
        thermal = DeviceDiagnostics.thermalState
        footprintMB = DeviceDiagnostics.footprintMB
        availableMB = DeviceDiagnostics.availableMB
        inferenceSkipped = inference.skippedFrames
        stepBenchmark()
    }

    func startBenchmark() {
        let ready = Set(statuses.filter { $0.value.state == .ready }.map(\.key))
        let segments = Benchmark.defaultSegments(ready: ready)
        guard !segments.isEmpty, !isRecording else {
            benchmarkStatus = "Benchmark needs the square and camera-shaped Model 3 exports, and no recording"
            return
        }
        let args = ProcessInfo.processInfo.arguments
        let seconds = args.firstIndex(of: "-benchmark").flatMap { args.indices.contains($0 + 1) ? Double(args[$0 + 1]) : nil }
        benchmark = Benchmark(segments: segments, duration: seconds ?? 20)
    }

    private func stepBenchmark() {
        if autoBenchmark, framesReceived > 90, !statuses.values.contains(where: { $0.state == .loading }) {
            autoBenchmark = false
            startBenchmark()
        }
        guard let b = benchmark else { return }
        if let models = b.advance(now: now) {
            for spec in specs { setModel(spec.id, enabled: models.contains(spec.id)) }
        }
        b.sample(now: now, cameraFPS: cameraFPS, skipped: inferenceSkipped)
        if let seg = b.current {
            benchmarkStatus = "Benchmark \(b.index + 1)/\(b.segments.count): \(seg.label) - keep the phone still and pointed at a scene"
        } else if b.isFinished {
            benchmark = nil
            do {
                try b.write(loadTimesMs: loadTimesMs, videoFormat: videoFormat)
                benchmarkStatus = "Benchmark saved: Benchmarks/\(b.folder.lastPathComponent)"
            } catch {
                benchmarkStatus = "Benchmark not saved: \(error.localizedDescription)"
            }
        }
    }

    func setModel(_ id: String, enabled: Bool) {
        statuses[id]?.enabled = enabled
        statuses[id]?.runs = 0
        statuses[id]?.lastFinished = nil
        results[id] = nil
        maskImages[id] = nil
        inference.setEnabled(id, enabled)
    }

    func setActive(_ active: Bool) {
        // Motion runs with the camera, so it is already streaming when a recording starts (it needs ~65 ms to start)
        if active {
            camera.start()
            motion.start()
        } else {
            stopRecording()
            camera.pause()
            motion.stop()
        }
    }

    func startRecording(mount: String, cameraHeightCm: Double?, notes: String) {
        let folder = RecordingLibrary.newSessionFolder()
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "?"
        let base = SessionInfo(recorder: "PedAssist \(version)", deviceModel: DeviceDiagnostics.modelIdentifier,
                               osVersion: UIDevice.current.systemVersion,
                               startWallClock: ISO8601DateFormatter().string(from: Date()),
                               depthEnabled: false, mount: mount, cameraHeightCm: cameraHeightCm, notes: notes)
        camera.queue.async {
            var info = base
            info.depthEnabled = self.camera.depthEnabled
            info.framesPerSecond = self.camera.videoFormat?.framesPerSecond
            info.videoFormat = self.camera.videoFormat.map(ARCameraSource.describe)
            info.availableVideoFormats = ARCameraSource.availableFormats
            do {
                let r = try SessionRecorder(folder: folder, info: info)
                self.lock.lock()
                self.recorder = r
                self.missedAtRecordingStart = self.camera.framesMissedByARKit
                self.lock.unlock()
                DispatchQueue.main.async {
                    // Auto-lock would send the app to the background, which ends the recording
                    UIApplication.shared.isIdleTimerDisabled = true
                    self.isRecording = true
                    self.recordingMessage = "Recording \(folder.lastPathComponent)"
                }
            } catch {
                DispatchQueue.main.async { self.recordingMessage = "Could not start: \(error.localizedDescription)" }
            }
        }
    }

    func stopRecording() {
        camera.queue.async {
            self.lock.lock()
            let r = self.recorder
            self.recorder = nil
            let missed = self.camera.framesMissedByARKit - self.missedAtRecordingStart
            self.lock.unlock()
            guard let r else { return }
            r.finish(stopUptime: CACurrentMediaTime(), extraCounts: ["frames_missed_by_arkit": missed]) { info in
                DispatchQueue.main.async {
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.isRecording = false
                    let c = info.counts
                    self.recordingMessage = "\(r.folder.lastPathComponent): \(info.status), "
                        + "\(c["frames_written"] ?? 0) frames written, \(c["frames_dropped"] ?? 0) dropped"
                }
            }
        }
    }

    /// Crosswalk pixels as a translucent overlay image (built off the main thread).
    private static func maskImage(_ result: ModelResult) -> CGImage? {
        guard case .segmentation(let m) = result.output else { return nil }
        var rgba = [UInt8](repeating: 0, count: m.width * m.height * 4)
        for i in 0..<m.mask.count where m.mask[i] == 1 {
            rgba[4 * i + 1] = 140   // premultiplied green at alpha 0.55
            rgba[4 * i + 3] = 140
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: m.width, height: m.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: m.width * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
