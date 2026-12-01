import SwiftUI

/// Developer screen: live preview with model overlays, recording control, diagnostics and the recordings list.
/// This is not the accessibility interface; it gives no guidance to a pedestrian.
/// Layout: the status bar (with the recording indicator) and the control bar are safe-area insets, laid out before
/// the content, so the diagnostics panel can never push them off screen; the panel scrolls within the space left.
struct ContentView: View {
    let model: AppModel
    @AppStorage("mount") private var mount = RecordingsView.mounts[0]
    @AppStorage("cameraHeightCm") private var cameraHeightCm = ""
    @AppStorage("notes") private var notes = ""
    @State private var showDiagnostics = true
    @State private var showRecordings = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(slot: model.preview).ignoresSafeArea()
            OverlayView(model: model).ignoresSafeArea()
            // The panel at its own height when it fits above the controls, otherwise scrolling in the space left.
            // A VStack, not a Group: modifiers on a Group go to its children, so a hidden panel would take the bars along
            VStack {
                if showDiagnostics {
                    ViewThatFits(in: .vertical) {
                        DiagnosticsPanel(model: model)
                        ScrollView { DiagnosticsPanel(model: model) }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
            .clipped()   // a scroll view would otherwise draw under the bars
            .padding(.horizontal)
            .safeAreaInset(edge: .top) { statusBar }
            .safeAreaInset(edge: .bottom) { controlBar }
        }
        .sheet(isPresented: $showRecordings) { RecordingsView() }
    }

    private var statusBar: some View {
        VStack(spacing: 2) {
            if let start = model.recordingStarted {
                // Elapsed time from the wall clock, redrawn every second while recording
                TimelineView(.periodic(from: start, by: 1)) { context in
                    let s = Int(context.date.timeIntervalSince(start))
                    Label(String(format: "REC %d:%02d", s / 60, s % 60), systemImage: "record.circle.fill")
                        .foregroundStyle(.red).bold()
                }
            }
            Text("Developer diagnostics · not guidance").bold()
            Text(model.cameraStatus)
            if !model.recordingMessage.isEmpty { Text(model.recordingMessage) }
        }
        .font(.caption.monospacedDigit())
        .padding(6)
        .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 8))
        .foregroundStyle(.white)
        .padding(.bottom, 4)
    }

    private var controlBar: some View {
        HStack(spacing: 40) {
            Button { showDiagnostics.toggle() } label: {
                Image(systemName: showDiagnostics ? "chevron.down.circle" : "gauge.with.dots.needle.33percent")
            }
            .accessibilityLabel(showDiagnostics ? "Hide diagnostics" : "Show diagnostics")
            Button(action: toggleRecording) {
                Image(systemName: model.isRecording ? "stop.circle.fill" : "record.circle")
                    .font(.system(size: 56)).foregroundStyle(.red)
            }
            .accessibilityLabel(model.isRecording ? "Stop recording" : "Start recording")
            Button { showRecordings = true } label: { Image(systemName: "folder") }
                .accessibilityLabel("Recordings")
                .disabled(model.isRecording)
        }
        .font(.title)
        .foregroundStyle(.white)
        .frame(maxWidth: .infinity)
        .padding(.top, 8)
        .background(.black.opacity(0.4))
    }

    private func toggleRecording() {
        if model.isRecording {
            model.stopRecording()
        } else {
            model.startRecording(mount: mount, cameraHeightCm: Double(cameraHeightCm), notes: notes)
        }
    }
}
