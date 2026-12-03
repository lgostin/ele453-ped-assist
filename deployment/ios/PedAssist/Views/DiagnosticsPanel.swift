import SwiftUI

/// Developer panel: camera and device health, and per-model state, latency, rate and observation age.
/// Every model's state is spelled out (missing, failed, off, no result yet) so an absent result is never read as
/// "nothing there".
struct DiagnosticsPanel: View {
    let model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(String(format: "Camera %.1f fps · frames %llu · ARKit gaps %llu · inference skipped %llu",
                        model.cameraFPS, model.framesReceived, model.framesMissedByARKit, model.inferenceSkipped))
            // Positive and small when ARKit and the app use the same uptime clock
            Text(String(format: "Capture to app %.0f ms", model.captureLatencyMs))
            Text("Format \(model.videoFormat) · canonical \(Int(model.frameSize.width))x\(Int(model.frameSize.height)) · tracking \(model.tracking)")
            Text("Depth \(model.depthAvailable ? "yes" : "no") · thermal \(model.thermal)")
            Text(String(format: "Memory %.0f MB used · %.0f MB available", model.footprintMB, model.availableMB))
            Button("Demo: Models 1, 2, 3A, 3B + LiDAR") { model.startDemo() }.buttonStyle(.bordered).tint(.white)
            if let m3 = model.model3 {
                let eligible = m3.hazards.filter(\.eligible).count
                Text(String(format: "Model 3: %d hazards (%d in path, %d eligible), %d expired · %.1f ms · age %.2f s",
                            m3.hazards.count, m3.hazards.filter { $0.path == "in" }.count, eligible, m3.expired.count,
                            model.model3Ms, model.now - m3.t))
                // psi: walking direction relative to where the camera points (negative = left), with its 1-sigma
                Text(String(format: "Walking %@ · psi %+.0f° ± %.0f° · horizon %@",
                            model.poseStatus.degraded ? "heading only (pose degraded)" : m3.walking.state,
                            m3.walking.psiDeg, m3.walking.sdDeg, m3.horizon.source))
                // Raw ARKit poses are kept as recorded; only the walking estimate uses the corrected position
                Text(String(format: "Pose %@ · %d jumps rejected · correction %.2f m",
                            model.poseStatus.degraded ? "DEGRADED (position not used)" : "ok",
                            model.poseStatus.rejections, model.poseStatus.offsetM))
                    .foregroundStyle(model.poseStatus.degraded ? .orange : .white)
            }
            alertsSection
            Divider()
            lidarRow
            // Only the models in this build, grouped: current (the demo preset), legacy / alternative, test fixtures.
            // Catalog entries left out of the build are counted in one line instead of listed as "not bundled".
            Text("Current models (the demo runs these)").bold()
            rows(model.specs.filter { Self.isCurrent($0) })
            let legacy = model.specs.filter { !Self.isCurrent($0) && $0.role != "fixture" && bundled($0) }
            if !legacy.isEmpty {
                DisclosureGroup("Legacy and alternative models (\(legacy.count), not in the demo)") { rows(legacy) }
                    .tint(.white)
            }
            let fixtures = model.specs.filter { $0.role == "fixture" && bundled($0) }
            if !fixtures.isEmpty {
                DisclosureGroup("Test fixtures (\(fixtures.count), tooling only, not project models)") { rows(fixtures) }
                    .tint(.white)
            }
            let notBundled = model.specs.filter { !bundled($0) && !Self.isCurrent($0) }.count
            if notBundled > 0 {
                Text("\(notBundled) other catalog models are not in this build").foregroundStyle(.white.opacity(0.6))
            }
            Divider()
            // Kept away from the Demo button: it switches every model off and runs a ~17 min plan
            HStack {
                Button("Benchmark (stops the demo, ~17 min)") { model.startBenchmark() }.buttonStyle(.bordered).tint(.gray)
                Text(model.benchmarkStatus).lineLimit(2)
            }
        }
        .font(.caption.monospacedDigit())
        .padding(10)
        .background(.black.opacity(0.7), in: RoundedRectangle(cornerRadius: 10))
        .foregroundStyle(.white)
    }

    /// Alerts: what the alert manager produced (spoken only with speech on), the crossing mode of the Model 1 / 2
    /// scheduler, and eligible hazards that have no agreed phrase yet (never spoken).
    private var alertsSection: some View {
        VStack(alignment: .leading, spacing: 2) {
            Toggle(isOn: Binding(get: { model.speechOn }, set: { model.speechOn = $0 })) {
                Text("Speech (agreed phrases only)").bold()
            }
            DisclosureGroup("Speech gates (\(SpeechGates.switchable.filter { model.speechGates.allows($0) }.count) of "
                            + "\(SpeechGates.switchable.count) on; each is independent)") { gateRows }
                .tint(.white)
            Text("Crossing mode \(model.crossing ? "ON (\(model.crossingReason); Model 1 5 Hz, Model 2 7.5 Hz)" : "off (3 Hz, 1 Hz)") · "
                 + "\(model.unspokenCount) hazards not spoken")
            Text(String(format: "Signal (never spoken): %@ · interpretation %.2f ms", model.signalState, model.interpretationMs))
            ForEach(Array(model.alertLog.suffix(4).enumerated()), id: \.offset) { _, a in
                Text(String(format: "%.1f s ago: %@", model.now - a.t, a.message)).foregroundStyle(.yellow)
            }
        }
    }

    /// The effective speech configuration: one toggle per capability, and the hard-disabled signal speech.
    private var gateRows: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(SpeechGates.switchable, id: \.self) { c in
                Toggle(isOn: Binding(get: { model.speechGates.allows(c) }, set: { model.setGate(c, $0) })) {
                    Text("\(c.label): \(model.speechGates.describe(c))")
                }
            }
            Text("\(Capability.signal.label): \(model.speechGates.describe(.signal))").foregroundStyle(.orange)
        }
    }

    /// LiDAR level changes: off, waiting, or rate, geometry time, share of runs with a ground reference (the rest
    /// are skipped: no evidence) and the latest edges.
    private var lidarRow: some View {
        let l = model.lidar
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("LiDAR level changes [lidar]").bold()
                // 30 Hz is the provisional choice; 15 Hz is the fallback if sustained load becomes a problem
                Picker("LiDAR rate", selection: Binding(get: { l.every }, set: { model.setLidar(every: $0) })) {
                    Text("off").tag(0)
                    Text("15 Hz").tag(AppModel.lidarFallbackEvery)
                    Text("30 Hz").tag(1)
                }
                .pickerStyle(.segmented)
            }
            Text(!l.enabled ? "off (lidar_levelchange_dev_v1, frozen)" : l.runs == 0 ? "on, no result yet" :
                    String(format: "%.1f Hz · geometry %.1f ms (p95 %.1f) · ground ref %.0f%% · edges: %@", l.rateHz,
                           l.msPercentile(0.5), l.msPercentile(0.95), 100 * Double(l.withEvidence) / Double(l.runs), l.describe))
                .foregroundStyle(.white.opacity(0.8))
        }
    }

    /// Current = in the demo preset (the agreed deployment models); a current model that is missing stays listed.
    private static func isCurrent(_ spec: ModelSpec) -> Bool { AppModel.demo.contains { $0.0 == spec.id } }

    private func bundled(_ spec: ModelSpec) -> Bool { model.statuses[spec.id]?.state != .missing }

    private func rows(_ specs: [ModelSpec]) -> some View {
        ForEach(specs) { spec in row(spec, model.statuses[spec.id] ?? ModelStatus()) }
    }

    @ViewBuilder
    private func row(_ spec: ModelSpec, _ s: ModelStatus) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Toggle(isOn: Binding(get: { s.enabled }, set: { model.setModel(spec.id, enabled: $0) })) {
                Text("\(spec.id) [\(spec.role)]").bold()
            }
            .disabled(s.state == .missing || s.state == .loading)
            Text(detail(spec, s)).foregroundStyle(.white.opacity(0.8))
        }
    }

    private func detail(_ spec: ModelSpec, _ s: ModelStatus) -> String {
        switch s.state {
        case .missing: return "not bundled: export it with export_coreml.py and rebuild"
        case .available: return "bundled, off (\(spec.status))"
        case .loading: return "loading"
        case .failed(let why): return "FAILED: \(why)"
        case .ready:
            guard s.enabled else { return "ready, off (\(spec.status))" }
            guard let r = model.results[spec.id] else { return "on, no result yet" }
            let load = model.loadTimesMs[spec.id].map { String(format: " · load %.0f ms", $0) } ?? ""
            let t = s.timings
            var text = String(format: "pre %.1f · infer %.1f · post %.1f ms · %.1f Hz · age %.2f s",
                              t.preprocessMs, t.inferenceMs, t.postprocessMs, s.rateHz, model.now - r.captureTimestamp) + load
            switch r.output {
            case .detections(let d):
                text += " · \(d.count) boxes ≥ conf \(spec.conf ?? 0)"
                if let top = d.max(by: { $0.conf < $1.conf }) { text += String(format: " · max %.2f", top.conf) }
            case .segmentation(let m):
                text += String(format: " · crosswalk %.1f%% of frame · mean p %.2f", 100 * m.crosswalkFraction, m.meanProbability)
            }
            return text
        }
    }
}
