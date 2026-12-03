import SwiftUI

/// Session metadata for the next recording, and the list of recorded sessions with share (zip) and delete.
struct RecordingsView: View {
    @AppStorage("mount") private var mount = "hand-held chest"
    @AppStorage("cameraHeightCm") private var cameraHeightCm = ""
    @AppStorage("notes") private var notes = ""
    @State private var sessions = RecordingLibrary.sessions()
    @State private var shareItem: ShareItem?
    @State private var pendingDelete: RecordingLibrary.Entry?
    @State private var message = ""

    static let mounts = ["hand-held chest", "hand-held low", "chest strap", "lanyard"]

    var body: some View {
        NavigationStack {
            Form {
                Section("Next session") {
                    Picker("Mount", selection: $mount) { ForEach(Self.mounts, id: \.self) { Text($0) } }
                    TextField("Camera height (cm, tape-measured)", text: $cameraHeightCm).keyboardType(.decimalPad)
                    TextField("Notes (scenario, weather, lighting)", text: $notes)
                }
                Section {
                    ForEach(sessions) { s in
                        HStack {
                            VStack(alignment: .leading) {
                                Text(s.id).font(.body.monospacedDigit())
                                Text("\(s.status) · \(ByteCountFormatter.string(fromByteCount: s.bytes, countStyle: .file))")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button("Share") { share(s) }.buttonStyle(.borderless)
                        }
                        .swipeActions { Button("Delete", role: .destructive) { pendingDelete = s } }
                    }
                } header: {
                    Text("Sessions")
                } footer: {
                    Text("Also reachable from a Mac (Finder > iPhone > Files > PedAssist) or Windows (Apple Devices app). "
                         + "Recordings may show people: blur faces and plates before sharing beyond the team.\n\(message)")
                }
            }
            .navigationTitle("Recordings")
            .refreshable { sessions = RecordingLibrary.sessions() }
            .sheet(item: $shareItem) { ActivityView(items: [$0.url]) }
            .confirmationDialog("Delete \(pendingDelete?.id ?? "")? This cannot be undone.",
                                isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
                                titleVisibility: .visible) {
                Button("Delete session", role: .destructive) {
                    if let s = pendingDelete { try? RecordingLibrary.delete(s.url) }
                    sessions = RecordingLibrary.sessions()
                }
            }
        }
    }

    private func share(_ s: RecordingLibrary.Entry) {
        message = "Zipping \(s.id)…"
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result { try RecordingLibrary.zip(s.url) }
            DispatchQueue.main.async {
                switch result {
                case .success(let url): shareItem = ShareItem(url: url); message = ""
                case .failure(let e): message = "Zip failed: \(e.localizedDescription)"
                }
            }
        }
    }
}

struct ShareItem: Identifiable {
    let url: URL
    var id: URL { url }
}

struct ActivityView: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
