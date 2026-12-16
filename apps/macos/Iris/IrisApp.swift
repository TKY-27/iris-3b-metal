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
            // Settings… (⌘,) opens the panel inside the window, where every setting lives
            CommandGroup(replacing: .appSettings) {
                OpenControlsButton().environment(delegate.workspace)
            }
            CommandGroup(replacing: .newItem) {
                Button(String(localized: "New Image")) {
                    delegate.workspace.showsControls = false
                    delegate.workspace.newImage()
                }
                .keyboardShortcut("n")
                Button(String(localized: "New Project…")) {
                    delegate.workspace.showsControls = false
                    delegate.workspace.naming = .newProject(moving: nil)
                }
                .keyboardShortcut("n", modifiers: [.command, .shift])
            }
            CommandGroup(after: .sidebar) {
                GalleryVisibilityButton()
                    .environment(delegate.workspace)
                    .keyboardShortcut("g", modifiers: [.command, .shift])
                DetailsVisibilityButton()
                    .environment(delegate.workspace)
                    .keyboardShortcut("i")
            }
            CommandMenu(String(localized: "Image")) {
                RequestCommands()
                    .environment(delegate.workspace)
                    .environment(delegate.generator)
                    .environment(delegate.engine)
                    .environment(delegate.library)
            }
            CommandGroup(replacing: .help) {
                HelpLinks()
            }
            CommandGroup(after: .textEditing) {
                Button(String(localized: "Find Images…")) {
                    delegate.workspace.showsControls = false
                    delegate.workspace.focusSearch()
                }
                .keyboardShortcut("f")
                Button(String(localized: "Focus Prompt")) {
                    delegate.workspace.showsControls = false
                    delegate.workspace.focusPrompt()
                }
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
                .environment(delegate.workspace)
        }
        .windowResizability(.contentSize)
        .restorationBehavior(.disabled)
    }
}

/// Settings… in the app menu: the main window comes forward with its Settings panel open.
struct OpenControlsButton: View {
    @Environment(Workspace.self) private var workspace
    @Environment(\.openWindow) private var openWindow
    var section: ControlsSection?
    var title = String(localized: "Settings…")

    var body: some View {
        Button(title) {
            openWindow(id: "main")
            workspace.openControls(section)
        }
        .keyboardShortcut(section == nil ? KeyboardShortcut(",") : nil)
    }
}

/// View › Show Details (⌘I): the inspector beside the gallery.
struct DetailsVisibilityButton: View {
    @Environment(Workspace.self) private var workspace

    var body: some View {
        Button(workspace.showsDetails ? String(localized: "Hide Details") : String(localized: "Show Details")) {
            workspace.toggleDetails()
        }
        .disabled(workspace.showsControls)  // ⌘I must not change the window behind Settings
    }
}

/// Image › Generate (⌘↩) and Stop (⌘.), the prompt bar's send and stop as menu commands.
struct RequestCommands: View {
    @Environment(Workspace.self) private var workspace
    @Environment(Generator.self) private var generator
    @Environment(EngineController.self) private var engine
    @Environment(Library.self) private var library

    var body: some View {
        Button(workspace.workflow == .create ? String(localized: "Generate") : workspace.workflow.title) {
            workspace.send(generator: generator, library: library, engine: engine)
        }
        .keyboardShortcut(.return)
        .disabled(workspace.showsControls || !workspace.canSend(generator: generator, library: library, engine: engine))
        Button(String(localized: "Stop")) { generator.cancel(engine: engine) }
            .keyboardShortcut(".")
            .disabled(!generator.isBusy)
        Divider()
        OpenControlsButton(section: .generation, title: String(localized: "Generation Settings…"))
        OpenControlsButton(section: .processing, title: String(localized: "Image Processing Settings…"))
    }
}

/// Help: the guide, engine setup and updates on GitHub.
struct HelpLinks: View {
    @Environment(\.openURL) private var openURL

    static let guide = URL(string: "https://github.com/TKY-27/iris-3b-metal#readme")!
    static let updates = URL(string: "https://github.com/TKY-27/iris-3b-metal/blob/main/docs/macos-updates.md")!

    var body: some View {
        Button(String(localized: "Iris Help")) { openURL(Self.guide) }
        Button(String(localized: "Engine Setup Guide")) { openURL(EngineHealth.instructionsURL) }
        Button(String(localized: "Installing and Updating Iris")) { openURL(Self.updates) }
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
            guard let warning = QuitWarning(
                generating: generator.isBusy, queued: generator.queued.count,
                installing: installer.isRunning, downloading: models.download != nil
            ) else { return .terminateNow }
            let alert = NSAlert()
            alert.messageText = warning.title
            alert.informativeText = warning.message
            alert.addButton(withTitle: String(localized: "Quit"))
            alert.addButton(withTitle: String(localized: "Cancel"))
            guard alert.runModal() == .alertFirstButtonReturn else { return .terminateCancel }
            installer.cancel()
            if models.download != nil { models.cancelDownload(client: engine.client) }
            guard generator.isBusy else { return .terminateNow }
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

/// What quitting now would interrupt, worded for the confirmation alert; nil when nothing would.
struct QuitWarning: Equatable {
    let title: String
    let message: String

    init?(generating: Bool, queued: Int, installing: Bool, downloading: Bool) {
        var lines: [String] = []
        if generating {
            lines.append(queued == 0
                ? String(localized: "The image in progress will not be finished.")
                : String(localized: "The image in progress will not be finished, and the \(queued) queued after it will not be made."))
        }
        if installing {
            lines.append(String(localized: "The engine installation stops; the current engine stays as it was."))
        }
        if downloading {
            lines.append(String(localized: "The model download stops; start it again at any time."))
        }
        guard !lines.isEmpty else { return nil }
        title = generating && !installing && !downloading
            ? String(localized: "Stop the current request and quit?")
            : String(localized: "Quit while work is in progress?")
        message = lines.joined(separator: "\n")
    }
}
