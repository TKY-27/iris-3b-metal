import SwiftUI

// The pages of the Settings and Controls panel (`ControlsPanel`). Each is a grouped form, so the
// panel reads like a small System Settings: one topic per page, native controls, no cards.

/// Model, canvas, steps, guidance, seed and negative prompt for the next image.
struct GenerationPage: View {
    @Environment(Workspace.self) private var workspace
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var models
    @State private var showsStudio = false

    var body: some View {
        @Bindable var workspace = workspace
        let size = workspace.settings.size
        Form {
            Section {
                Picker(String(localized: "Model"), selection: $workspace.settings.model) {
                    ForEach(GenerationModel.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                ModelReadiness(model: workspace.settings.model)
            } header: {
                Text(String(localized: "Model"))
            } footer: {
                Text(String(localized: "Original: adjustable steps, prompt adherence and negative prompt. Turbo: the distilled checkpoint generates images in four fixed steps. Each model downloads when first used."))
                    .settingsFootnote()
            }
            Section(String(localized: "Canvas")) {
                LabeledContent(String(localized: "Size")) {
                    HStack(spacing: 8) {
                        Text(verbatim: "\(size.label) · \(size.ratioLabel)").monospacedDigit()
                        Button(String(localized: "Edit Canvas…")) { showsStudio = true }
                            .popover(isPresented: $showsStudio, arrowEdge: .trailing) { CanvasStudio() }
                        Button {
                            workspace.settings.size = size.swapped
                        } label: {
                            Image(systemName: "arrow.left.arrow.right")
                        }
                        .help(String(localized: "Swap width and height (⇧⌘R)"))
                        .accessibilityLabel(String(localized: "Swap Orientation"))
                    }
                }
            }
            Section(String(localized: "Sampling")) {
                GenerationControls(embedded: true)
            }
        }
        .formStyle(.grouped)
    }
}

/// Whether the model's weights are on disk, with a download when they are not.
private struct ModelReadiness: View {
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var models
    let model: GenerationModel

    var body: some View {
        if engine.state == .ready, engine.health?.supports(model) == false {
            Label(String(localized: "This engine does not offer Turbo. Update the engine to use it."), systemImage: "exclamationmark.triangle")
                .foregroundStyle(.secondary)
        } else if let download = models.download {
            DownloadProgress(download: download)
        } else {
            LabeledContent(String(localized: "Weights")) {
                switch models.isReady(model) {
                case true?:
                    StatusLabel(String(localized: "Ready"), ok: true)
                case false?:
                    HStack(spacing: 8) {
                        Text(String(localized: "Not downloaded (\(downloadSize))")).foregroundStyle(.secondary)
                        Button(String(localized: "Download")) {
                            models.startDownload([model.catalogID], client: engine.client)
                        }
                        .disabled(engine.state != .ready)
                    }
                case nil:
                    Text(String(localized: "Unknown")).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var downloadSize: String {
        (models.catalog?.bytesToDownload(for: model.catalogID) ?? 0).formatted(.byteCount(style: .file))
    }
}

/// Depth resolution and the restorer's options, sent with each request.
struct ProcessingPage: View {
    @Environment(Workspace.self) private var workspace

    var body: some View {
        @Bindable var workspace = workspace
        Form {
            Section {
                Picker(String(localized: "Depth resolution"), selection: $workspace.processing.depthMaxSide) {
                    ForEach(ProcessingOptions.depthSides, id: \.self) { side in
                        Text(verbatim: "\(side)").tag(side)
                    }
                }
                .pickerStyle(.segmented)
            } header: {
                Text(String(localized: "Depth Estimation"))
            } footer: {
                Text(String(localized: "The long side, in pixels, the depth model looks at. The map comes back at the image's own size. Higher values trace finer edges and take longer; 1024 is the engine's default."))
                    .settingsFootnote()
            }
            Section {
                Toggle(String(localized: "Wavelet color correction"), isOn: $workspace.processing.colorFix)
                Toggle(String(localized: "Automatic size budget"), isOn: $workspace.processing.upscaleBudget)
            } header: {
                Text(String(localized: "Restore and Upscale"))
            } footer: {
                VStack(alignment: .leading, spacing: 6) {
                    Text(String(localized: "Color correction keeps the result's colors true to the original."))
                    Text(workspace.processing.upscaleBudget
                        ? String(localized: "With the budget, a large image is first reduced to at most 512 pixels on the short side and 1024 on the long side, then enlarged 4×.")
                        : String(localized: "Without the budget, the image is enlarged 4× as it is. The engine accepts at most \(Upscaling.maxUnbudgetedPixels.formatted()) pixels (such as 512 × 1024), and large images take much longer."))
                }
                .settingsFootnote()
            }
        }
        .formStyle(.grouped)
    }
}

/// The engine's state, memory, location and port.
struct EnginePage: View {
    @Environment(EngineController.self) private var engine
    @Environment(Generator.self) private var generator
    @Environment(ModelManager.self) private var models
    @AppStorage(IdleMemoryRelease.key) private var idleRelease = IdleMemoryRelease.never
    @State private var path = ""
    // text, not a formatted value: that commits only on Return, so Apply would read the old port
    @State private var portText = ""
    @State private var found: [URL] = []
    @State private var resolved: URL?
    @State private var releasing = false
    @State private var releaseFailed = false

    var body: some View {
        Form {
            if engine.state != .ready, engine.state != .starting, !engine.stoppedToSaveMemory {
                Section { SetupCard(showsSettingsButton: false) }
            }
            Section {
                LabeledContent(String(localized: "Status")) { EngineStatus() }
                LabeledContent(String(localized: "Engine version"), value: engine.health?.engineVersion ?? String(localized: "Not reported"))
                if engine.state == .ready {
                    LabeledContent(String(localized: "Port")) {
                        Text(verbatim: String(engine.activePort ?? engine.port)).monospacedDigit()
                    }
                    LabeledContent(String(localized: "In memory"), value: residentTitle)
                }
                if let notice = engine.health?.compatibilityNotice {
                    Text(notice).foregroundStyle(.secondary)
                }
            }
            Section {
                LabeledContent(String(localized: "GPU memory")) {
                    HStack(spacing: 8) {
                        if releaseFailed {
                            Text(String(localized: "Not released. Try again when the engine is idle."))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .transition(.opacity)
                        }
                        Button(String(localized: "Release GPU Memory")) {
                            releasing = true
                            releaseFailed = false
                            Task {
                                releaseFailed = await !engine.releaseMemory()
                                releasing = false
                            }
                        }
                        .disabled(!engine.canReleaseMemory || generator.isBusy || models.download != nil || releasing)
                    }
                }
                Picker(String(localized: "Release when idle"), selection: $idleRelease) {
                    ForEach(IdleMemoryRelease.allCases) { Text($0.title).tag($0) }
                }
            } header: {
                Text(String(localized: "Memory"))
            } footer: {
                Text(memoryFootnote).settingsFootnote()
            }
            Section {
                LabeledContent(String(localized: "iris-metal location")) {
                    HStack(spacing: 8) {
                        TextField(
                            String(localized: "iris-metal location"), text: $path,
                            prompt: Text(resolved.map { AgentPrompt.tilde($0.path, home: NSHomeDirectory()) } ?? String(localized: "Not found"))
                        )
                        .labelsHidden()
                        .truncationMode(.middle)
                        Button(String(localized: "Choose…"), action: choose)
                    }
                }
                if !found.isEmpty {
                    DisclosureGroup(String(localized: "Engines found on this Mac")) {
                        ForEach(found, id: \.self) { url in
                            LabeledContent {
                                Button(String(localized: "Use")) {
                                    path = url.path
                                    Task { await engine.use(url) }
                                }
                                .disabled(generator.isBusy || models.download != nil)
                            } label: {
                                Text(AgentPrompt.tilde(url.path, home: NSHomeDirectory()))
                                    .font(.caption.monospaced())
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                    .help(url.path)
                            }
                        }
                    }
                }
                TextField(String(localized: "Preferred port"), text: $portText)
                    .help("\(EngineController.portRange.lowerBound)–\(EngineController.portRange.upperBound)")
                HStack {
                    Spacer()
                    Button(String(localized: "Apply and Restart Engine"), action: apply)
                        .disabled(generator.isBusy || models.download != nil || engine.state == .starting)
                        .help(generator.isBusy ? String(localized: "Wait for the current request to finish") : "")
                }
            } header: {
                Text(String(localized: "Location"))
            } footer: {
                Text(String(localized: "The Python engine runs as a separate process. Iris never changes your own Python installations; its installer uses a private environment in ~/Library/Application Support/Iris/Engine. Leave the path empty to detect the engine automatically."))
                    .settingsFootnote()
            }
            Section {
                DisclosureGroup(String(localized: "Engine update instructions")) {
                    Text(String(localized: "Use iris-metal 0.3.x, 0.5.x, 0.6.x, 0.7.x or 1.x with this app. Quit Iris before changing the engine. Install the chosen release into a new Python environment, then select its bin/iris-metal here. Keep the old environment until the new one works; select the old path again to roll back."))
                    Text(String(localized: "For pipx or another package manager, use the tool that owns the installation. App updates do not update Python packages. Checkpoints and the Hugging Face cache can stay where they are."))
                    Link(String(localized: "Official installation guide"), destination: EngineHealth.instructionsURL)
                }
            }
        }
        .formStyle(.grouped)
        .onAppear {
            path = engine.executablePath
            portText = String(engine.port)
        }
        // a disk scan; kept off the main thread
        .task(id: engine.state) {
            let setPath = engine.executablePath
            let scan = await Task.detached(priority: .utility) {
                (EngineController.discoveredExecutables(), EngineController.resolve(path: setPath))
            }.value
            found = scan.0
            resolved = scan.1
        }
    }

    private var residentTitle: String {
        if let model = engine.health?.loadedModel.flatMap(GenerationModel.init(rawValue:)) { return model.fullTitle }
        switch engine.health?.resident {
        case "depth"?: return String(localized: "Depth model")
        case "restoration"?: return String(localized: "Restoration model")
        case "text-to-image"?: return String(localized: "Image model")
        default: return String(localized: "Nothing")
        }
    }

    private var memoryFootnote: String {
        if engine.health?.supportsUnload == true {
            return String(localized: "Releasing unloads the model and frees its unified memory; the next request loads it again.")
        }
        return String(localized: "This engine cannot unload models, so Iris stops an engine it started and starts it again with the next request. An engine started elsewhere is left running.")
    }

    private func apply() {
        engine.executablePath = path
        // a port saved only when changed lets Iris pick a free one when the default is busy
        if let port = Int(portText.trimmingCharacters(in: .whitespaces)), port != engine.port { engine.port = port }
        portText = String(engine.port)  // an out-of-range or invalid entry shows the port that was saved
        Task { await engine.restart(launching: !path.isEmpty) }
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.showsHiddenFiles = true
        if panel.runModal() == .OK, let url = panel.url { path = url.path }
    }
}

/// Model downloads, the Hugging Face cache and the image library.
struct ModelsPage: View {
    @Environment(Library.self) private var library
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var manager
    @State private var cached: [ModelCache] = []
    @State private var libraryBytes: Int64?
    @State private var confirmsDelete = false

    var body: some View {
        Form {
            Section {
                if let catalog = manager.catalog {
                    ForEach(catalog.models) { ModelRow(model: $0, catalog: catalog) }
                    if let download = manager.download {
                        DownloadProgress(download: download)
                    }
                    if let free = catalog.freeBytes {
                        LabeledContent(String(localized: "Free disk space"), value: free.formatted(.byteCount(style: .file)))
                    }
                } else {
                    if cached.isEmpty {
                        Text(String(localized: "No model weights downloaded yet.")).foregroundStyle(.secondary)
                    }
                    ForEach(cached) { model in
                        LabeledContent(model.name) {
                            Text(model.bytes, format: .byteCount(style: .file))
                            Button(String(localized: "Show in Finder")) {
                                NSWorkspace.shared.activateFileViewerSelecting([model.url])
                            }
                        }
                    }
                }
                if let problem = manager.problem {
                    Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
                }
                CopyAgentPromptButton()
            } header: {
                Text(String(localized: "Models"))
            } footer: {
                // the Hugging Face cache can share files between repositories, so
                // removal is left to its own tool, which knows the layout
                Text(String(localized: "Models live in the Hugging Face cache. Remove one with `hf cache rm model/speridlabs/iris-3b`; the engine downloads it again when needed."))
                    .settingsFootnote()
                    .textSelection(.enabled)
            }
            Section(String(localized: "Library")) {
                LabeledContent(String(localized: "\(library.imageCount) images")) {
                    if let libraryBytes {
                        Text(libraryBytes, format: .byteCount(style: .file))
                    }
                    Button(String(localized: "Show in Finder")) {
                        NSWorkspace.shared.activateFileViewerSelecting([library.store.root])
                    }
                }
                HStack {
                    Spacer()
                    Button(String(localized: "Delete All Images…"), role: .destructive) { confirmsDelete = true }
                        .disabled(library.conversations.isEmpty || library.isReadOnly)
                }
            }
        }
        .formStyle(.grouped)
        .task {
            if engine.state == .ready { await manager.refresh(client: engine.client) }
            if manager.catalog == nil { cached = await ModelCache.scan() }
        }
        .task(id: library.fileRevision) {
            let bytes = await library.byteCount()
            // a newer scan has taken over
            guard !Task.isCancelled else { return }
            libraryBytes = bytes
        }
        .confirmationDialog(String(localized: "Delete all images?"), isPresented: $confirmsDelete) {
            Button(String(localized: "Delete All"), role: .destructive) {
                library.deleteAllImages()
            }
        } message: {
            Text(String(localized: "Their prompts and settings are deleted too. Projects are kept, and so are images still being made. This cannot be undone."))
        }
    }
}

/// One model's readiness, with a download, its files in Finder and its Hugging Face page.
private struct ModelRow: View {
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var manager
    @Environment(\.openURL) private var openURL
    let model: ModelInfo
    let catalog: ModelCatalog

    var body: some View {
        LabeledContent {
            HStack(spacing: 8) {
                if model.isInstalled {
                    StatusLabel(String(localized: "Ready"), ok: true)
                    if let bytes = model.installedBytes {
                        Text(bytes, format: .byteCount(style: .file)).foregroundStyle(.secondary)
                    }
                    Button {
                        showInFinder()
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.borderless)
                    .help(String(localized: "Show in Finder"))
                    .accessibilityLabel(String(localized: "Show \(model.displayTitle) in Finder"))
                } else {
                    Text(String(localized: "\(catalog.bytesToDownload(for: model.id).formatted(.byteCount(style: .file))) to download"))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                    Button(String(localized: "Download")) {
                        manager.startDownload([model.id], client: engine.client)
                    }
                    .disabled(manager.download != nil || engine.state != .ready)
                }
                if let url = model.url {
                    Button {
                        openURL(url)
                    } label: {
                        Image(systemName: "arrow.up.forward.square")
                    }
                    .buttonStyle(.borderless)
                    .help(url.absoluteString)
                    .accessibilityLabel(String(localized: "Open on Hugging Face"))
                }
            }
        } label: {
            Text(model.displayTitle)
            if let repo = model.repo {
                Text(model.revision.map { "\(repo) @ \($0.prefix(7))" } ?? repo)
                    .font(.caption.monospaced())
            }
        }
    }

    private func showInFinder() {
        let model = model, cacheDir = catalog.cacheDir
        Task {
            let folder = await Task.detached(priority: .userInitiated) { ModelManager.folder(for: model, cacheDir: cacheDir) }.value
            guard let folder else { return }
            NSWorkspace.shared.activateFileViewerSelecting([folder])
        }
    }
}

/// Appearance, the pointer-reactive canvas and app updates.
struct GeneralPage: View {
    @Environment(UpdateChecker.self) private var updates
    @AppStorage(AppAppearance.key) private var appearance = AppAppearance.system
    @AppStorage(FieldSettings.animatesKey) private var animates = true
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        @Bindable var updates = updates
        Form {
            Section {
                Picker(String(localized: "Appearance"), selection: $appearance) {
                    ForEach(AppAppearance.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                Toggle(String(localized: "Pointer-reactive background"), isOn: $animates)
                    .disabled(reduceMotion)
            } footer: {
                Text(reduceMotion
                    ? String(localized: "Reduce Motion is enabled in macOS Accessibility settings.")
                    : String(localized: "The iris behind the gallery follows the pointer. It holds still while an image is being made, leaving the GPU to the engine."))
                    .settingsFootnote()
            }
            Section(String(localized: "Updates")) {
                LabeledContent(String(localized: "App version"), value: "\(updates.appVersion) (\(UpdateChecker.installedBuild))")
                Toggle(String(localized: "Check automatically"), isOn: $updates.automatic)
                HStack {
                    Spacer()
                    CheckForUpdatesButton()
                }
            }
        }
        .formStyle(.grouped)
    }
}

/// A status word with a dot, or a symbol when color alone must not carry the meaning.
struct StatusLabel: View {
    let text: String
    let ok: Bool

    init(_ text: String, ok: Bool) {
        self.text = text
        self.ok = ok
    }

    var body: some View {
        HStack(spacing: 5) {
            StatusDot(ok: ok)
            Text(text)
        }
        .accessibilityElement(children: .combine)
    }
}

struct StatusDot: View {
    let ok: Bool
    @Environment(\.accessibilityDifferentiateWithoutColor) private var withoutColor

    var body: some View {
        Group {
            if withoutColor {
                Image(systemName: ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                    .imageScale(.small)
                    .foregroundStyle(ok ? .green : .orange)
            } else {
                Circle().fill(ok ? .green : .orange).frame(width: 7, height: 7)
            }
        }
        .accessibilityHidden(true)
    }
}

extension View {
    /// The small grey explanation under a settings section.
    func settingsFootnote() -> some View {
        font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// A model downloaded into the Hugging Face cache by the engine.
struct ModelCache: Identifiable, Sendable {
    let name: String
    let url: URL
    let bytes: Int64

    var id: URL { url }

    static let known = [
        ("Iris-3B", "models--speridlabs--iris-3b"),
        (String(localized: "Qwen3-VL-4B text encoder"), "models--Qwen--Qwen3-VL-4B-Instruct"),
    ]

    static func scan() async -> [ModelCache] {
        await Task.detached(priority: .utility) {
            let hub = hubCache(environment: ProcessInfo.processInfo.environment)
            return known.compactMap { name, folder in
                let url = hub.appending(path: folder)
                guard FileManager.default.fileExists(atPath: url.path) else { return nil }
                return ModelCache(name: name, url: url, bytes: allocatedSize(of: url))
            }
        }.value
    }

    /// `HF_HUB_CACHE` as huggingface_hub 2.2 resolves it.
    static func hubCache(environment: [String: String]) -> URL {
        let home = environment["HOME"] ?? NSHomeDirectory()
        func expand(_ path: String) -> String {
            // Python's expanduser + expandvars: unknown variables stay
            // shortcut: no ~user form, add if reported
            var path = path
            if path == "~" || path.hasPrefix("~/") { path = home + path.dropFirst() }
            return path.replacing(/\$(\w+|\{[^}]*\})/) { match in
                var name = match.output.1
                if name.hasPrefix("{") { name = name.dropFirst().dropLast() }
                return environment[String(name)] ?? String(match.output.0)
            }
        }
        let hfHome = expand(environment["HF_HOME"] ?? ((environment["XDG_CACHE_HOME"] ?? home + "/.cache") as NSString).appendingPathComponent("huggingface"))
        let legacy = environment["HUGGINGFACE_HUB_CACHE"] ?? (hfHome as NSString).appendingPathComponent("hub")
        return URL(fileURLWithPath: expand(environment["HF_HUB_CACHE"] ?? legacy), isDirectory: true)
    }

    /// Bytes of the distinct files reachable from the folder; the cache links
    /// snapshots to blobs, and blobs may live in a store shared by all models.
    private static func allocatedSize(of directory: URL) -> Int64 {
        let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil)
        var seen = Set<URL>()
        var total: Int64 = 0
        while let file = files?.nextObject() as? URL {
            let target = file.resolvingSymlinksInPath()
            let values = try? target.resourceValues(forKeys: [.isRegularFileKey, .totalFileAllocatedSizeKey])
            guard values?.isRegularFile == true, seen.insert(target).inserted else { continue }
            total += Int64(values?.totalFileAllocatedSize ?? 0)
        }
        return total
    }
}

/// Light, dark, or as the system is set.
enum AppAppearance: String, CaseIterable, Identifiable {
    case system, light, dark

    static let key = "appearance"

    var id: Self { self }

    var title: String {
        switch self {
        case .system: String(localized: "System")
        case .light: String(localized: "Light")
        case .dark: String(localized: "Dark")
        }
    }

    var nsAppearance: NSAppearance? {
        switch self {
        case .system: nil
        case .light: NSAppearance(named: .aqua)
        case .dark: NSAppearance(named: .darkAqua)
        }
    }
}
