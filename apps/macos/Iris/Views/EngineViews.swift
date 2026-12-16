import SwiftUI

struct EngineStatus: View {
    @Environment(EngineController.self) private var engine
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        switch engine.state {
        case .ready:
            status(Text(String(localized: "Engine ready")), dot: .green)
        case .starting:
            HStack(spacing: 6) {
                ProgressView().controlSize(.mini)
                Text(String(localized: "Starting engine"))
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .accessibilityElement(children: .combine)
        case .stopped, .failed:
            Button { openSettings() } label: {
                status(Text(String(localized: "Engine offline")), dot: .orange)
            }
            .buttonStyle(.plain)
            .help(String(localized: "Open the engine settings"))
        }
    }

    private func status(_ text: Text, dot: Color) -> some View {
        HStack(spacing: 6) {
            Circle().fill(dot).frame(width: 7, height: 7).accessibilityHidden(true)
            text
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .accessibilityElement(children: .combine)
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
        case .starting:
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                ProgressView().controlSize(.small)
                VStack(alignment: .leading, spacing: 3) {
                    Text(String(localized: "Starting the engine"))
                    Text(String(localized: "Model weights download when first used."))
                        .foregroundStyle(.secondary)
                    if let line = engine.logTail.last {
                        Text(line)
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
    @Environment(\.openSettings) private var openSettings
    @Environment(\.openURL) private var openURL
    var showsSettingsButton = true
    @State private var dropTargeted = false
    @State private var found: [URL] = []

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
                    Text(engine.logTail.suffix(6).joined(separator: "\n"))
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
        .task(id: engine.state) { found = EngineController.discoveredExecutables() }
    }

    /// Engines found that are not the one that failed.
    private var alternatives: [URL] {
        let current = engine.resolvedExecutable()?.resolvingSymlinksInPath()
        return found.filter { $0.resolvingSymlinksInPath() != current }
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
            Button(String(localized: "Engine Settings…")) { openSettings() }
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
