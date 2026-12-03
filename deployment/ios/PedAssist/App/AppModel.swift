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
    @ObservationIgnored let model3Live: Model3Live         // used on the inference queue only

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
    var recordingStarted: Date?                // for the elapsed time shown while recording
    var recordingMessage = ""
    var thermal = DeviceDiagnostics.thermalState
    var footprintMB = 0.0
    var availableMB = 0.0
    // Display clock (uptime, the clock of ARFrame.timestamp). Ages are now - capture time, so `now` is refreshed
    // whenever a result is stored, not only by the 0.5 s timer: otherwise a result captured after the last tick showed
    // a negative age
    var now = CACurrentMediaTime()
    var captureLatencyMs = 0.0                 // app time at frame arrival - ARFrame.timestamp (same-clock check)
    var videoFormat = "-"
    var benchmarkStatus = ""
    var loadTimesMs: [String: Double] = [:]
    var model3: Model3Output?                  // latest spatial / temporal Model 3 result (demo)
    var model3Ms = 0.0                         // its processing time (moving average)
    var poseStatus = Model3Live.PoseStatus()    // pose rejection (Phase 6C.1) on the live walking estimate
    var lidar = LidarStatus()                  // LiDAR level-change source (frozen lidar_levelchange_dev_v1)
    var alertLog: [Alert] = []                 // alerts taken by the speaker (spoken only with speech on)
    var crossing = false                       // crossing mode of the Model 1 / 2 scheduler
    var crossingReason = ""                    // what holds crossing mode (crosswalk, signal, pushbutton)
    var signalState = "no Model 2 run yet"     // interpreted pedestrian signal (never spoken)
    var interpretationMs = 0.0                 // Models 1 / 2 interpretation per processed frame (smoothed)
    var unspokenCount = 0                      // eligible hazards without an agreed phrase (not spoken)
    var speechOn = false { didSet { speaker.speechOn = speechOn } }
    /// Runtime speech gates, all off at every launch unless "-speech-gates a,b" names some (SpeechGates)
    private(set) var speechGates = SpeechGates.fromArguments(ProcessInfo.processInfo.arguments)
    @ObservationIgnored let runtime: UnifiedRuntime          // inference queue only
    @ObservationIgnored let speaker = Speaker()              // main thread
    @ObservationIgnored let pipelineLog = PipelineLog()      // "-pipeline-log" only (measurement)

    // The recorder is shared by the camera and motion queues (guarded by `lock`); the rest is camera-queue only
    @ObservationIgnored private let lock = NSLock()
    @ObservationIgnored private var recorder: SessionRecorder?
    @ObservationIgnored private var missedAtRecordingStart: UInt64 = 0
    @ObservationIgnored private var fpsWindow: (frames: UInt64, time: TimeInterval)?
    @ObservationIgnored private var timer: Timer?
    // Launch argument "-benchmark [scale]" runs BenchmarkPlan.standard once the camera runs (scale < 1 shortens it);
    // the diagnostics runner then loads no models, so memory and load times are the benchmark's own
    @ObservationIgnored private var benchmark: Benchmark?          // guarded by `lock` (camera queue reads it)
    @ObservationIgnored private var autoBenchmark = ProcessInfo.processInfo.arguments.contains("-benchmark")
    @ObservationIgnored private var depthOn = true
    @ObservationIgnored private var autoDemo = ProcessInfo.processInfo.arguments.contains("-demo")

    var specs: [ModelSpec] { inference.specs }

    init() {
        model3Live = Model3Live(sources: Dictionary(uniqueKeysWithValues: ModelCatalog.bundled()
            .filter { $0.role == "3a" || $0.role == "3b" }.map { ($0.id, $0.role) }))
        runtime = UnifiedRuntime(roles: Dictionary(uniqueKeysWithValues: ModelCatalog.bundled().map { ($0.id, $0.role) }))
        for spec in specs { statuses[spec.id] = ModelStatus() }
        camera.onStatus = { message in DispatchQueue.main.async { self.cameraStatus = message } }
        camera.onFrame = { [weak self] frame in self?.handle(frame) }
        motion.onSample = { [weak self] sample in self?.activeRecorder()?.append(motion: sample) }
        inference.onState = { id, state in DispatchQueue.main.async { self.statuses[id]?.state = state } }
        inference.onLoaded = { id, ms in DispatchQueue.main.async { self.loadTimesMs[id] = ms } }
        // Per processed frame (inference queue): Model 3's spatial / temporal step where 3A, 3B or the LiDAR geometry
        // ran, then the scheduler and the alert manager
        inference.onFrame = { [weak self] frame, outputs, lidar in
            guard let self else { return }
            var m3: Model3Output?
            if lidar != nil || outputs.keys.contains(where: { self.model3Live.sources[$0] != nil }) {
                let start = CACurrentMediaTime()
                let (out, pose) = self.model3Live.process(frame, outputs: outputs, lidar: lidar)
                let ms = (CACurrentMediaTime() - start) * 1000
                m3 = out
                DispatchQueue.main.async {
                    self.now = CACurrentMediaTime()
                    self.model3 = out
                    self.poseStatus = pose
                    self.model3Ms += 0.1 * (ms - self.model3Ms)
                }
            }
            let W = Double(frame.canonicalWidth), H = Double(frame.canonicalHeight)
            let available = frame.tracking != "not_available"
            let info = UnifiedRuntime.FrameInfo(
                t: frame.timestamp, width: W, height: H, focalRatio: frame.canonicalIntrinsics.fx / max(W, H),
                gravity: available ? [frame.gravity.x, frame.gravity.y, frame.gravity.z] : nil,
                cameraYaw: frame.tracking == "normal" ? Model3Live.cameraYaw(frame.cameraTransform) : nil,
                tracking: frame.tracking)
            let step = self.runtime.step(info, outputs: outputs, model3: m3)
            self.pipelineLog?.interpretation(id: frame.id, capture: frame.timestamp, ms: step.interpretationMs,
                                             model1: step.crossingObservation != nil,
                                             model2: step.signal.map { $0.t == frame.timestamp } ?? false,
                                             signal: step.signal?.state ?? "none", crossing: step.crossing)
            let unspoken = self.runtime.alerts.unspoken.count
            DispatchQueue.main.async {
                self.crossing = step.crossing
                self.crossingReason = step.context?.reason ?? ""
                self.signalState = step.signal.map { "\($0.state)\($0.flashing ? " (flashing)" : "")" + ($0.reason.isEmpty ? "" : ": \($0.reason)") } ?? "no Model 2 run yet"
                self.interpretationMs += 0.1 * (step.interpretationMs - self.interpretationMs)
                self.unspokenCount = unspoken
                self.speaker.push(step.alerts)
                self.tickSpeaker()
            }
        }
        // Crossing mode at each frame's capture time, before its models are chosen (ped_assist/scheduler.py)
        inference.beforeFrame = { [weak self] frame in
            guard let self, let rates = self.runtime.schedule(t: frame.timestamp), !Self.forceCrossing else { return }
            for spec in self.specs where spec.role == "context" { self.inference.setRate(spec.id, every: rates.model1) }
            for spec in self.specs where spec.role == "signals" { self.inference.setRate(spec.id, every: rates.model2) }
        }
        inference.onLidar = { [weak self] _, capture, ms, _, observations in
            DispatchQueue.main.async {
                self?.lidar.add(ms: ms, capture: capture, observations: observations)
                self?.now = CACurrentMediaTime()
            }
        }
        if let log = pipelineLog {
            inference.onRun = { log.run($0) }
            inference.onFrameDone = { frame, start, end, ran, lidar in
                log.frame(id: frame.id, capture: frame.timestamp, start: start, end: end, ran: ran, lidar: lidar)
            }
        }
        inference.onResult = { result in
            let mask = Self.maskImage(result)
            DispatchQueue.main.async { self.store(result, mask: mask) }
        }
        speaker.gates = speechGates
        runtime.alerts.setGates(speechGates)
        inference.loadModels()
        UIDevice.current.isBatteryMonitoringEnabled = true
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
        lock.lock()
        let bench = benchmark
        lock.unlock()
        if let bench { bench.submit(frame) } else { inference.submit(frame) }
        guard frame.id % 15 == 0 else { return }
        var fps = 0.0
        if let w = fpsWindow, frame.timestamp > w.time { fps = Double(frame.id - w.frames) / (frame.timestamp - w.time) }
        fpsWindow = (frame.id, frame.timestamp)
        let missed = camera.framesMissedByARKit, depth = frame.depth != nil
        let latencyMs = (CACurrentMediaTime() - frame.timestamp) * 1000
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
            self.captureLatencyMs = latencyMs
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
        results[result.modelID] = result
        maskImages[result.modelID] = mask
        now = CACurrentMediaTime()
    }

    private func tickSpeaker() {
        if speaker.tick(t: CACurrentMediaTime()) != nil { alertLog = speaker.log }
    }

    private func refresh() {
        now = CACurrentMediaTime()
        tickSpeaker()
        thermal = DeviceDiagnostics.thermalState
        footprintMB = DeviceDiagnostics.footprintMB
        availableMB = DeviceDiagnostics.availableMB
        inferenceSkipped = inference.skippedFrames
        stepBenchmark()
        if demoStarted != nil { writeDemoStatus() }
        if let log = pipelineLog, let started = demoStarted {
            let device = UIDevice.current
            log.sample([String(format: "%.6f", now), thermal, String(format: "%.1f", footprintMB), String(format: "%.1f", availableMB),
                        String(format: "%.2f", cameraFPS), String(framesReceived), String(framesMissedByARKit),
                        String(inferenceSkipped), crossing ? "1" : "0", String(format: "%.3f", device.batteryLevel),
                        device.batteryState == .charging || device.batteryState == .full ? "1" : "0"])
            log.flush()
            // "-pipeline-seconds n": stop every model after n seconds, so a measurement ends cleanly
            if let limit = Self.pipelineSeconds, now - started >= limit, statuses.values.contains(where: \.enabled) || lidar.enabled {
                for spec in specs { setModel(spec.id, enabled: false) }
                setLidar(every: 0)
                log.writeMeta(pipelineMeta(finished: true))
            }
        }
    }

    func startBenchmark() {
        guard benchmark == nil, !isRecording else { return }
        let args = ProcessInfo.processInfo.arguments
        let scale = args.firstIndex(of: "-benchmark").flatMap { args.indices.contains($0 + 1) ? Double(args[$0 + 1]) : nil } ?? 1
        let available = Set(specs.map(\.id).filter { ModelCatalog.compiledModelURL($0) != nil })
        let plan = BenchmarkPlan.standard(available: available, scale: scale)
        guard !plan.isEmpty else {
            benchmarkStatus = "Benchmark needs the Model 3 exports in the app"
            return
        }
        for spec in specs { setModel(spec.id, enabled: false) }
        setLidar(every: 0)
        demoStarted = nil
        UIApplication.shared.isIdleTimerDisabled = true
        lock.lock()
        benchmark = Benchmark(plan: plan)
        lock.unlock()
    }

    private func stepBenchmark() {
        if autoDemo, framesReceived > 30 {
            autoDemo = false
            startDemo()
        }
        if autoBenchmark, framesReceived > 90 {
            autoBenchmark = false
            startBenchmark()
        }
        lock.lock()
        let bench = benchmark
        lock.unlock()
        guard let b = bench else { return }
        let device = UIDevice.current
        let sample = [thermal, String(format: "%.1f", footprintMB), String(format: "%.1f", availableMB),
                      String(format: "%.2f", cameraFPS), String(framesReceived), String(framesMissedByARKit),
                      String(format: "%.3f", device.batteryLevel), device.batteryState == .charging || device.batteryState == .full ? "1" : "0"]
        if let seg = b.tick(now: now, sample: sample) {
            if seg.depth != depthOn {
                depthOn = seg.depth
                camera.setDepth(seg.depth)
            }
            if seg.record && !isRecording {
                startRecording(mount: "benchmark (static)", cameraHeightCm: nil, notes: "benchmark segment \(b.index)")
            } else if !seg.record && isRecording {
                stopRecording()
            }
        }
        if let seg = b.current, !b.isFinished {
            benchmarkStatus = "Benchmark \(b.index + 1)/\(b.plan.count): \(seg.label) [\(seg.computeUnits)]. Keep the phone still."
        } else if b.isFinished {
            lock.lock()
            benchmark = nil
            lock.unlock()
            if isRecording { stopRecording() }
            if !depthOn { depthOn = true; camera.setDepth(true) }
            UIApplication.shared.isIdleTimerDisabled = demoStarted != nil
            let info: [String: Any] = ["device_model": DeviceDiagnostics.modelIdentifier, "os_version": device.systemVersion,
                                       "camera_video_format": videoFormat,
                                       "app_version": Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") ?? "?",
                                       "note": "live ARKit camera; inference serialised on the newest frame"]
            do {
                try b.write(info: info)
                benchmarkStatus = "Benchmark saved: Benchmarks/\(b.folder.lastPathComponent)" + (b.aborted.map { " (stopped: \($0))" } ?? "")
            } catch {
                benchmarkStatus = "Benchmark not saved: \(error.localizedDescription)"
            }
        }
    }

    /// Demonstration preset: the provisional deployment pair at fixed rates (3A 15 Hz, 3B 5 Hz on the 30 fps camera),
    /// everything else off. Fixed rates only; the adaptive scheduler is a later, team-agreed milestone.
    /// Models 1 / 2 join at their normal provisional rates (3 Hz, 1 Hz) once bundled; the crossing scheduler raises
    /// them during a crossing. A model that is not bundled is skipped.
    /// Model 2 runs as its camera-shaped variant: the input shape of Ultralytics' rectangular letterbox, which Lola's
    /// evaluation used (results/ios/models12_parity_v1); the square 640 export differs on 62 of 200 walk frames.
    static let demo = [("model3a_e7_736x960", 2), ("model3b_e3_480x640", 6),
                       ("model1_lraspp_512", CrossingScheduler.model1Every.normal),
                       ("model2_yolov8s_480x640", CrossingScheduler.model2Every.normal)]
    /// Measurement launch arguments: "-force-crossing" holds the crossing-mode rates (Model 1 every 6th frame, Model 2
    /// every 4th) whatever the scene; "-demo-only id,id" runs only those preset models; "-pipeline-seconds n" stops
    /// everything after n seconds. Never used in a demonstration.
    static let forceCrossing = ProcessInfo.processInfo.arguments.contains("-force-crossing")
    static let demoOnly: Set<String>? = {
        let args = ProcessInfo.processInfo.arguments
        return args.firstIndex(of: "-demo-only").flatMap { args.indices.contains($0 + 1) ? Set(args[$0 + 1].split(separator: ",").map(String.init)) : nil }
    }()
    static let pipelineSeconds: Double? = {
        let args = ProcessInfo.processInfo.arguments
        return args.firstIndex(of: "-pipeline-seconds").flatMap { args.indices.contains($0 + 1) ? Double(args[$0 + 1]) : nil }
    }()
    /// LiDAR level changes in the demo: every frame (30 Hz), the team's provisional choice (2026-11-30: about 2 ms per
    /// run, no measured effect on the detectors, camera or ARKit, better coverage of short-lived edges); 15 Hz (every
    /// 2nd frame) stays the fallback, in the panel or with the launch argument "-lidar-every n" (0 = off).
    static let lidarFallbackEvery = 2
    static let demoLidarEvery: Int = {
        let args = ProcessInfo.processInfo.arguments
        return args.firstIndex(of: "-lidar-every").flatMap { args.indices.contains($0 + 1) ? Int(args[$0 + 1]) : nil } ?? 1
    }()

    @ObservationIgnored private var demoStarted: TimeInterval?

    /// Switches one speech gate; the others are untouched (a hard-disabled capability stays off).
    func setGate(_ c: Capability, _ on: Bool) {
        speechGates.set(c, on)
        speaker.gates = speechGates
        runtime.alerts.setGates(speechGates)
    }

    func startDemo() {
        demoStarted = now
        // Auto-Lock would send the app to the background, which stops the camera and every model
        UIApplication.shared.isIdleTimerDisabled = true
        for spec in specs { setModel(spec.id, enabled: false) }
        // Model 3's tracks start fresh with the demo pair
        inference.onQueue { [model3Live, runtime] in
            model3Live.reset()
            runtime.reset()
        }
        for (id, normal) in Self.demo where statuses[id]?.state != .missing && (Self.demoOnly?.contains(id) ?? true) {
            var every = normal
            let role = specs.first { $0.id == id }?.role
            if Self.forceCrossing && role == "context" { every = CrossingScheduler.model1Every.crossing }
            if Self.forceCrossing && role == "signals" { every = CrossingScheduler.model2Every.crossing }
            setModel(id, enabled: true, every: every)
        }
        setLidar(every: Self.demoLidarEvery)
        pipelineLog?.writeMeta(pipelineMeta(finished: false))
    }

    private func pipelineMeta(finished: Bool) -> [String: Any] {
        let device = UIDevice.current
        return ["device_model": DeviceDiagnostics.modelIdentifier, "os_version": device.systemVersion,
                "arguments": Array(ProcessInfo.processInfo.arguments.dropFirst()), "camera_video_format": videoFormat,
                "force_crossing": Self.forceCrossing, "lidar_every": lidar.every, "finished": finished,
                "load_ms": loadTimesMs, "models": statuses.filter(\.value.enabled).mapValues { "\($0.state)" }]
    }

    func setLidar(every: Int) {
        lidar = LidarStatus(every: every)
        inference.setLidar(every: every)
    }

    /// Documents/Diagnostics/demo_status.json every refresh while the demo runs, so a connected Mac can check the live
    /// demonstration without looking at the screen (xcrun devicectl device copy from ...).
    private func writeDemoStatus() {
        var models: [String: Any] = [:]
        for (id, _) in Self.demo {
            guard let st = statuses[id] else { continue }
            var m: [String: Any] = ["state": "\(st.state)", "enabled": st.enabled, "results": st.runs,
                                    "rate_hz": st.rateHz, "infer_ms": st.timings.inferenceMs]
            if let r = results[id] {
                m["age_s"] = now - r.captureTimestamp
                switch r.output {
                case .detections(let d):
                    m["boxes_latest"] = d.count
                    m["latest_classes"] = d.map(\.cls)
                case .segmentation(let mask):
                    m["crosswalk_fraction"] = mask.crosswalkFraction
                }
            }
            models[id] = m
        }
        if let m3 = model3 {
            models["model3"] = ["hazards": m3.hazards.count, "in_path": m3.hazards.filter { $0.path == "in" }.count,
                                "eligible": m3.hazards.filter(\.eligible).count, "expired": m3.expired.count,
                                "walking": m3.walking.state, "horizon": m3.horizon.source, "ms": model3Ms,
                                "pose_degraded": poseStatus.degraded, "pose_rejections": poseStatus.rejections,
                                "pose_offset_m": poseStatus.offsetM, "walking_sd_deg": m3.walking.sdDeg,
                                "age_s": now - m3.t, "classes": m3.hazards.map(\.cls)]
        }
        let status: [String: Any] = ["seconds_since_start": now - (demoStarted ?? now), "camera": cameraStatus,
                                     "camera_fps": cameraFPS, "capture_latency_ms": captureLatencyMs,
                                     "tracking": tracking, "thermal": thermal,
                                     "footprint_mb": footprintMB, "frames_missed_by_arkit": framesMissedByARKit,
                                     "inference_skipped": inferenceSkipped, "lidar": lidar.summary, "models": models,
                                     "crossing": crossing, "crossing_reason": crossingReason,
                                     "signal_state": signalState, "interpretation_ms": interpretationMs, "speech_on": speechOn, "signal_speech_withheld": speaker.withheld,
                                     "speech_gates": SpeechGates.switchable.filter { speechGates.allows($0) }.map(\.rawValue),
                                     "speech_gated": speaker.gated, "unspoken_hazards": unspokenCount,
                                     "alerts": alertLog.suffix(10).map { ["t": $0.t, "message": $0.message, "key": $0.key] }]
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Diagnostics")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        // JSONSerialization raises an Objective-C exception (not a Swift error) on NaN or infinity: check first
        guard JSONSerialization.isValidJSONObject(status) else { return }
        if let data = try? JSONSerialization.data(withJSONObject: status, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: dir.appendingPathComponent("demo_status.json"))
        }
    }

    /// `every` defaults to the model's accepted rate (the demo preset), or for a variant outside the preset (e.g. the
    /// square Model 2 or the alternative Model 3 exports) the preset rate of its role, so a model switched on by hand
    /// never runs unthrottled: unlimited inference starves ARKit (night walk 20261130-185958: 60 frames missed)
    func setModel(_ id: String, enabled: Bool, every: Int? = nil) {
        let role = specs.first { $0.id == id }?.role
        let every = every ?? Self.demo.first { $0.0 == id }?.1
            ?? Self.demo.first { d in specs.first { $0.id == d.0 }?.role == role }?.1 ?? 1
        statuses[id]?.enabled = enabled
        statuses[id]?.runs = 0
        statuses[id]?.lastFinished = nil
        results[id] = nil
        maskImages[id] = nil
        inference.setEnabled(id, enabled, every: every)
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
                    self.recordingStarted = Date()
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
                    // A demo still running keeps the screen awake after the recording ends
                    UIApplication.shared.isIdleTimerDisabled = self.demoStarted != nil
                    self.isRecording = false
                    self.recordingStarted = nil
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
