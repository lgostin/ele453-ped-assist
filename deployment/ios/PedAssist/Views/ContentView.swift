import SwiftUI

/// Developer screen: live preview with model overlays, recording control, diagnostics and the recordings list.
/// This is not the accessibility interface; it gives no guidance to a pedestrian.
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
            VStack(spacing: 8) {
                VStack(spacing: 2) {
                    Text("Developer diagnostics · not guidance").bold()
                    Text(model.cameraStatus)
                    if !model.recordingMessage.isEmpty { Text(model.recordingMessage) }
                }
                .font(.caption)
                .padding(6)
                .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 8))
                .foregroundStyle(.white)
                Spacer()
                if showDiagnostics { DiagnosticsPanel(model: model) }
                HStack(spacing: 40) {
                    Button { showDiagnostics.toggle() } label: { Image(systemName: "gauge.with.dots.needle.33percent") }
                        .accessibilityLabel("Diagnostics")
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
            }
            .padding()
        }
        .sheet(isPresented: $showRecordings) { RecordingsView() }
    }

    private func toggleRecording() {
        if model.isRecording {
            model.stopRecording()
        } else {
            model.startRecording(mount: mount, cameraHeightCm: Double(cameraHeightCm), notes: notes)
        }
    }
}
