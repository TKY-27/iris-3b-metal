import SwiftUI

@main
struct IrisApp: App {
    @NSApplicationDelegateAdaptor private var delegate: AppDelegate
    @AppStorage(AppAppearance.key) private var appearance = AppAppearance.system

    var body: some Scene {
        Window(String(localized: "Iris"), id: "main") {
            ContentView()
                .environment(\.locale, .iris)
                .environment(delegate.engine)
                .environment(delegate.models)
                .environment(delegate.installer)
                .environment(delegate.library)
                .environment(delegate.generator)
                .environment(delegate.workspace)
                .environment(delegate.updates)
                .frame(minWidth: 760, minHeight: 520)
                .task { if !AppDelegate.isTestHost { await delegate.engine.start() } }
                .task { if !AppDelegate.isTestHost { await delegate.updates.monitor() } }
                .onChange(of: appearance, initial: true) { NSApp.appearance = appearance.nsAppearance }
        }
        .defaultSize(width: 1180, height: 820)
        .commands {
            CommandGroup(after: .appInfo) {
                CheckForUpdatesButton().environment(delegate.updates)
            }
            CommandGroup(replacing: .newItem) {
                Button(String(localized: "New Image")) { delegate.workspace.newImage() }
                    .keyboardShortcut("n")
                Button(String(localized: "New Project…")) { delegate.workspace.naming = .newProject(moving: nil) }
                    .keyboardShortcut("n", modifiers: [.command, .shift])
            }
            CommandGroup(after: .sidebar) {
                GalleryVisibilityButton()
                    .environment(delegate.workspace)
                    .keyboardShortcut("g", modifiers: [.command, .shift])
            }
            CommandGroup(after: .textEditing) {
                Button(String(localized: "Find Images…")) { delegate.workspace.focusSearch() }
                    .keyboardShortcut("f")
                Button(String(localized: "Focus Prompt")) { delegate.workspace.focusPrompt() }
                    .keyboardShortcut("l")
                Button(String(localized: "Swap Orientation")) {
                    delegate.workspace.settings.size = delegate.workspace.settings.size.swapped
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])
            }
        }

        WindowGroup(String(localized: "Compare"), id: ComparisonWindow.id, for: UUID.self) { $entry in
            if let entry {
                ComparisonWindow(entryID: entry)
                    .environment(\.locale, .iris)
                    .environment(delegate.library)
            }
        }
        .defaultSize(width: 1100, height: 800)
        .commandsRemoved()  // opened from a result, never from File > New
        .restorationBehavior(.disabled)

        Window(String(localized: "Software Update"), id: "updates") {
            UpdateView()
                .environment(\.locale, .iris)
                .environment(delegate.updates)
                .environment(delegate.generator)
        }
        .windowResizability(.contentSize)
        .restorationBehavior(.disabled)

        Settings {
            SettingsView()
                .environment(\.locale, .iris)
                .environment(delegate.updates)
                .environment(delegate.engine)
                .environment(delegate.models)
                .environment(delegate.installer)
                .environment(delegate.library)
                .environment(delegate.generator)
        }
    }
}

/// Owns the app's state, and stops a running request and a launched engine on quit.
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// Unit tests run inside the app; they must not touch the user's library or start an engine.
    static let isTestHost = ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil

    @MainActor let engine = EngineController()
    @MainActor let models = ModelManager()
    @MainActor let installer = EngineInstaller()
    @MainActor let updates = UpdateChecker(
        defaults: isTestHost ? UserDefaults(suiteName: "IrisTestHost")! : .standard
    )
    @MainActor let library = Library(store: LibraryStore(
        root: isTestHost ? .temporaryDirectory.appending(path: "IrisTestHost-\(UUID().uuidString)") : LibraryStore.defaultRoot
    ))
    @MainActor let generator = Generator()
    @MainActor let workspace = Workspace(
        defaults: isTestHost ? UserDefaults(suiteName: "IrisTestHost") ?? .standard : .standard
    )

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true  // a launched engine holds several GB of memory
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            guard generator.isBusy else { return .terminateNow }
            let alert = NSAlert()
            alert.messageText = String(localized: "Stop the current request and quit?")
            alert.informativeText = generator.queued.isEmpty
                ? String(localized: "The image in progress will not be finished.")
                : String(localized: "The image in progress will not be finished, and the \(generator.queued.count) queued after it will not be made.")
            alert.addButton(withTitle: String(localized: "Quit"))
            alert.addButton(withTitle: String(localized: "Cancel"))
            guard alert.runModal() == .alertFirstButtonReturn else { return .terminateCancel }
            Task {
                await generator.cancelAndWait(engine: engine)
                sender.reply(toApplicationShouldTerminate: true)
            }
            return .terminateLater
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            engine.stop()
            library.flush()
        }
    }
}
