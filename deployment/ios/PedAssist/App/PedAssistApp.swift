import SwiftUI

@main
struct PedAssistApp: App {
    @State private var model = AppModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView(model: model)
                .onChange(of: scenePhase, initial: true) { _, phase in
                    // The camera runs only in the foreground; going to the background ends a recording cleanly.
                    // .inactive (Control Center, a call banner) keeps everything running.
                    if phase == .active { model.setActive(true) }
                    if phase == .background { model.setActive(false) }
                }
        }
    }
}
