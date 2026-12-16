import SwiftUI

struct EngineStatus: View {
    @Environment(EngineController.self) private var engine
    @Environment(Workspace.self) private var workspace

    var body: some View {
        switch engine.state {
        case .ready:
            status(String(localized: "Engine ready"), ok: true)
        case .starting:
            HStack(spacing: 6) {
                ProgressView().controlSize(.mini)
                Text(String(localized: "Starting engine"))
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .accessibilityElement(children: .combine)
        case .stopped where engine.stoppedToSaveMemory:
            Text(String(localized: "Engine sleeping"))
                .font(.caption)
                .foregroundStyle(.secondary)
                .help(String(localized: "Stopped to free memory; it starts again with the next request."))
        case .stopped, .failed:
            Button { workspace.openControls(.engine) } label: {
                status(String(localized: "Engine offline"), ok: false)
            }
            .buttonStyle(.plain)
            .help(String(localized: "Open the engine settings"))
        }
    }

    private func status(_ text: String, ok: Bool) -> some View {
        StatusLabel(text, ok: ok)
            .font(.caption)
            .foregroundStyle(.secondary)
    }
}

/// App-wide engine chores with nothing to show: the Dock badge, what the engine reports after
/// each request, reconnecting after activation or sleep, and releasing memory when idle. A leaf
/// view, so progress updates re-render only it and not the window's gallery.
struct EngineHousekeeping: View {
    @Environment(EngineController.self) private var engine
    @Environment(Generator.self) private var generator
    @Environment(ModelManager.self) private var models
    @AppStorage(IdleMemoryRelease.key) private var idleRelease = IdleMemoryRelease.never

    private struct IdleState: Equatable {
        let release: IdleMemoryRelease
        let idle: Bool
    }

    var body: some View {
        Color.clear
            .frame(width: 0, height: 0)
            .accessibilityHidden(true)
            .onChange(of: dockBadge, initial: true) { _, badge in NSApp.dockTile.badgeLabel = badge }
            .task(id: engine.state) {
                if engine.state == .ready { await models.refresh(client: engine.client) }
            }
            .onChange(of: generator.isBusy) { _, busy in
                // a request may have loaded a model or downloaded weights
                guard !busy else { return }
                Task {
                    await engine.refreshHealth()
                    await models.refresh(client: engine.client)
                }
            }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                guard !AppDelegate.isTestHost else { return }
                Task { await engine.reprobeIfOffline() }
            }
            .onReceive(NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.didWakeNotification)) { _ in
                guard !AppDelegate.isTestHost else { return }
                Task { await engine.verifyAfterWake() }
            }
            .task(id: IdleState(release: idleRelease, idle: holdsIdleModel)) {
                guard let delay = idleRelease.delay, holdsIdleModel else { return }
                do {
                    try await Task.sleep(for: delay)
                } catch {
                    return  // work started or the setting changed
                }
                // a request may have begun as the timer fired; never stop an engine it needs
                guard !Task.isCancelled, holdsIdleModel else { return }
                await engine.releaseMemory()
            }
    }

    /// "42%" while a request reports progress.
    private var dockBadge: String? {
        guard generator.isBusy, let fraction = generator.progress.fraction else { return nil }
        return fraction.formatted(.percent.precision(.fractionLength(0)).locale(.iris))
    }

    /// A model is resident and nothing is using or fetching it.
    private var holdsIdleModel: Bool {
        engine.state == .ready && !generator.isBusy && models.download == nil
            && (engine.health?.resident != nil || engine.health?.loadedModel != nil)
    }
}

/// The engine's state above the composer: a small toast while it starts, the setup card when
/// it is missing or stopped.
struct EngineBanner: View {
    @Environment(EngineController.self) private var engine

    var body: some View {
        switch engine.state {
        case .ready:
            EmptyView()
        case .stopped where engine.stoppedToSaveMemory:
            HStack(spacing: 10) {
                Label(String(localized: "The engine was stopped to free memory. It starts again with your next request."), systemImage: "moon.zzz")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 4)
                Button(String(localized: "Start Now")) { Task { await engine.start() } }
                    .controlSize(.small)
            }
            .toast()
            .transition(.move(edge: .bottom).combined(with: .opacity))
        case .starting:
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                ProgressView().controlSize(.small)
                VStack(alignment: .leading, spacing: 3) {
                    Text(String(localized: "Starting the engine"))
                    Text(String(localized: "Model weights download when first used."))
                        .foregroundStyle(.secondary)
                    if let line = engine.logTail.last {
                        Text(AgentPrompt.tilde(line, home: NSHomeDirectory()))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.tertiary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                Spacer(minLength: 0)
            }
            .toast()
            .transition(.move(edge: .bottom).combined(with: .opacity))
        case .stopped, .failed:
            SetupCard()
                .padding(16)
                .floatingSurface(radius: 16)
                .transition(.move(edge: .bottom).combined(with: .opacity))
        }
    }
}

/// Everything needed to get from no engine to a running one without Terminal: engines found
/// elsewhere, a one-click installer, the Python download when there is no Python, a setup
/// prompt for an AI agent, and a drop target for a checkout folder.
struct SetupCard: View {
    @Environment(EngineController.self) private var engine
    @Environment(EngineInstaller.self) private var installer
    @Environment(Workspace.self) private var workspace
    @Environment(\.openURL) private var openURL
    var showsSettingsButton = true
    @State private var dropTargeted = false
    /// Engines found on disk other than the one that failed; scanned off the main thread.
    @State private var alternatives: [URL] = []

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Label(String(localized: "Set up the Iris engine"), systemImage: "cpu")
                    .font(.headline)
                Text(failure)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if !alternatives.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text(String(localized: "Engines found on this Mac")).font(.subheadline.weight(.semibold))
                    ForEach(alternatives, id: \.self) { url in
                        HStack {
                            Text(AgentPrompt.tilde(url.path, home: NSHomeDirectory()))
                                .font(.caption.monospaced())
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 8)
                            Button(String(localized: "Use")) { Task { await engine.use(url) } }
                                .controlSize(.small)
                        }
                    }
                }
            }
            installerSection
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) { secondaryButtons }.fixedSize(horizontal: true, vertical: false)
                VStack(alignment: .leading, spacing: 8) { secondaryButtons }
            }
            .controlSize(.small)
            if !engine.logTail.isEmpty {
                DisclosureGroup(String(localized: "Details")) {
                    Text(AgentPrompt.tilde(engine.logTail.suffix(6).joined(separator: "\n"), home: NSHomeDirectory()))
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.top, 4)
                }
            }
            Text(String(localized: "Already have a checkout of iris-3b-metal? Drop its folder here to use its .venv."))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .font(.callout)
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                    .padding(-8)
                    .allowsHitTesting(false)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard let executable = urls.lazy.compactMap(Self.engine(inFolder:)).first else { return false }
            Task { await engine.use(executable) }
            return true
        } isTargeted: { dropTargeted = $0 }
        .task(id: engine.state) {
            let path = engine.executablePath
            alternatives = await Task.detached(priority: .utility) {
                let current = EngineController.resolve(path: path)?.resolvingSymlinksInPath()
                return EngineController.discoveredExecutables().filter { $0.resolvingSymlinksInPath() != current }
            }.value
        }
    }

    @ViewBuilder private var installerSection: some View {
        switch installer.phase {
        case .running:
            VStack(alignment: .leading, spacing: 6) {
                ForEach(EngineInstaller.Step.allCases) { step in
                    HStack(spacing: 8) {
                        stepIcon(step).frame(width: 14)
                        Text(step.title).foregroundStyle(stepIsDone(step) || installer.step == step ? .primary : .secondary)
                    }
                }
                installLog
                Button(String(localized: "Cancel"), action: installer.cancel).controlSize(.small)
            }
        case .idle, .finished, .failed:
            VStack(alignment: .leading, spacing: 8) {
                if case let .failed(message) = installer.phase {
                    Label(message, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                    installLog
                }
                Button {
                    installer.install(engine: engine)
                } label: {
                    Label(String(localized: "Install Engine Automatically"), systemImage: "arrow.down.circle.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .help(String(localized: "Creates a private Python environment in ~/Library/Application Support/Iris/Engine and installs the engine release matching this app. Your other Python installations are not changed."))
                if installer.needsPython {
                    HStack(spacing: 12) {
                        Link(String(localized: "Download Python for macOS ↗"), destination: EngineInstaller.pythonDownloadURL)
                        Link(String(localized: "GitHub Releases ↗"), destination: EngineInstaller.releasesURL)
                    }
                }
            }
        }
    }

    @ViewBuilder private var installLog: some View {
        if !installer.log.isEmpty {
            DisclosureGroup(String(localized: "Log")) {
                ScrollView {
                    Text(installer.log.suffix(60).joined(separator: "\n"))
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: 120)
            }
        }
    }

    private func stepIsDone(_ step: EngineInstaller.Step) -> Bool {
        installer.step.map { step.rawValue < $0.rawValue } ?? false
    }

    @ViewBuilder private func stepIcon(_ step: EngineInstaller.Step) -> some View {
        if stepIsDone(step) {
            Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        } else if installer.step == step {
            ProgressView().controlSize(.mini)
        } else {
            Image(systemName: "circle").foregroundStyle(.tertiary)
        }
    }

    @ViewBuilder private var secondaryButtons: some View {
        Button(String(localized: "Try Again")) { Task { await engine.restart() } }
            .disabled(engine.isRestarting || installer.isRunning)
        CopyAgentPromptButton()
        if showsSettingsButton {
            Button(String(localized: "Engine Settings…")) { workspace.openControls(.engine) }
        }
    }

    private var failure: String {
        if case let .failed(message) = engine.state { message } else { String(localized: "The engine is not running.") }
    }

    /// `iris-metal` inside a dropped folder: a checkout's `.venv`, or an environment itself.
    static func engine(inFolder folder: URL) -> URL? {
        ["bin/iris-metal", ".venv/bin/iris-metal", "venv/bin/iris-metal"]
            .map { folder.appending(path: $0) }
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }
}

/// Copies a setup prompt for Codex or Claude Code with this Mac's details.
struct CopyAgentPromptButton: View {
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var models
    var compact = false
    @State private var copied = false

    var body: some View {
        Button {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(AgentPrompt.current(engine: engine, models: models), forType: .string)
            copied = true
        } label: {
            Label(
                copied ? String(localized: "Copied") : compact ? String(localized: "Copy AI Prompt") : String(localized: "Copy Setup Prompt for AI Agent"),
                systemImage: copied ? "checkmark" : "doc.on.clipboard"
            )
        }
        .help(String(localized: "Copies instructions for an AI coding agent such as Codex or Claude Code, with this Mac's details. Your home folder appears as ~."))
        .task(id: copied) {
            guard copied else { return }
            try? await Task.sleep(for: .seconds(2))
            copied = false
        }
    }
}
