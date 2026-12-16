import SwiftUI

/// Prompt, attachment and settings for independent requests, on a pill that floats over the
/// gallery; notices float above it.
struct Composer: View {
    @Environment(Library.self) private var library
    @Environment(Generator.self) private var generator
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var models
    @Environment(Workspace.self) private var workspace
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @FocusState private var promptFocused: Bool
    @State private var showsTuning = false
    @State private var showsStudio = false

    var body: some View {
        VStack(spacing: 10) {
            notices
            pill
        }
        .frame(maxWidth: Theme.pillMaxWidth)
        .animation(Theme.motion(Theme.arrive, reduce: reduceMotion), value: noticeState)
        .onAppear { promptFocused = workspace.attachment == nil }
        .onChange(of: workspace.promptFocusRequests) { promptFocused = workspace.attachment == nil }
        // Settings (⌘,) is modal: popovers left open would float over it
        .onChange(of: workspace.showsControls) { _, shows in
            if shows {
                showsTuning = false
                showsStudio = false
            }
        }
    }

    // MARK: - Parts

    private var pill: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let attachment = workspace.attachment {
                AttachmentRow(attachment: attachment)
            } else {
                promptField
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    chips
                    Spacer(minLength: 8)
                    sendButton
                }
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 6) { inputChips }
                    HStack(spacing: 6) {
                        if workspace.attachment == nil { tuningChips }
                        Spacer(minLength: 8)
                        sendButton
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.top, 12)
        .padding(.bottom, 10)
        .floatingSurface(radius: Theme.pillRadius)
        .overlay {
            RoundedRectangle(cornerRadius: Theme.pillRadius, style: .continuous)
                .strokeBorder(Color.accentColor.opacity(promptFocused ? 0.45 : 0), lineWidth: 1)
                .animation(.easeOut(duration: 0.15), value: promptFocused)
        }
        .contentShape(RoundedRectangle(cornerRadius: Theme.pillRadius, style: .continuous))
    }

    /// Notices as floating toasts; each slides in instead of pushing the gallery.
    @ViewBuilder private var notices: some View {
        EngineBanner()
        if engine.state == .ready, workspace.attachment == nil {
            ModelToast(model: workspace.settings.model)
        }
        if library.isReadOnly {
            Notice(String(localized: "This library is read-only; see the message shown at launch."), systemImage: "lock")
                .transition(.move(edge: .bottom).combined(with: .opacity))
        }
        if let elsewhere = busyElsewhere {
            BusyElsewhere(entry: elsewhere.entry, project: library.project(elsewhere.project))
                .transition(.move(edge: .bottom).combined(with: .opacity))
        }
    }

    /// What decides which notices show, so their arrival animates.
    private var noticeState: [String] {
        [String(describing: engine.state), String(library.isReadOnly), String(busyElsewhere != nil),
         String(describing: models.isReady(workspace.settings.model)), String(models.download != nil)]
    }

    private var promptField: some View {
        @Bindable var workspace = workspace
        return HStack(alignment: .firstTextBaseline, spacing: 6) {
            TextField(placeholder, text: $workspace.prompt, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .lineSpacing(2)
                // Grow to eight lines, then scroll.
                .lineLimit(2...8)
                .focused($promptFocused)
                .onSubmit(submit)
                .accessibilityLabel(String(localized: "Prompt"))
            if !workspace.prompt.isEmpty {
                // Generation retains prompts; clear explicitly here.
                Button {
                    workspace.prompt = ""
                    promptFocused = true
                } label: {
                    Image(systemName: "xmark.circle.fill").foregroundStyle(.tertiary)
                }
                .buttonStyle(.borderless)
                .help(String(localized: "Clear Prompt"))
                .accessibilityLabel(String(localized: "Clear Prompt"))
            }
        }
        .padding(.horizontal, 2)
    }

    private var placeholder: String {
        library.project(workspace.project).map { String(localized: "Describe a new image for “\($0.name)”") } ?? String(localized: "Describe a new image")
    }

    @ViewBuilder private var chips: some View {
        inputChips
        if workspace.attachment == nil { tuningChips }
    }

    @ViewBuilder private var inputChips: some View {
        Button(action: chooseImage) {
            Image(systemName: "photo.badge.plus")
        }
        .buttonStyle(ChipStyle())
        .accessibilityLabel(String(localized: "Add Image"))
        .help(String(localized: "Restore and upscale an image, or estimate its depth"))
        if workspace.attachment == nil {
            modelMenu
            AspectChip(showsStudio: $showsStudio)
        }
    }

    @ViewBuilder private var tuningChips: some View {
        @Bindable var workspace = workspace
        Button { showsTuning.toggle() } label: {
            Label(tuningTitle, systemImage: "slider.horizontal.3")
        }
        .buttonStyle(ChipStyle(active: showsTuning))
        .scrubbing(step: stepQuality)
        .sensoryFeedback(.alignment, trigger: workspace.settings.steps)
        .help(workspace.settings.model == .turbo ? String(localized: "Seed settings; Turbo always uses four steps") : String(localized: "Steps, guidance, seed and negative prompt. Drag sideways to change the quality."))
        .accessibilityLabel(String(localized: "Generation settings: \(tuningTitle)"))
        .accessibilityAdjustableAction { direction in
            stepQuality(direction == .increment ? 1 : -1)
        }
        .popover(isPresented: $showsTuning, arrowEdge: .top) { GenerationControls() }
        CountChip()
    }

    private var modelMenu: some View {
        @Bindable var workspace = workspace
        return Menu {
            Picker(String(localized: "Model"), selection: $workspace.settings.model) {
                ForEach(GenerationModel.allCases) { model in
                    Text(modelItemTitle(model)).tag(model)
                        .disabled(engine.health?.supports(model) != true)
                }
            }
            .pickerStyle(.inline)
            let missing = GenerationModel.allCases.filter { models.isReady($0) == false && engine.health?.supports($0) == true }
            if !missing.isEmpty, models.download == nil {
                Divider()
                ForEach(missing) { model in
                    Button(String(localized: "Download \(model.title) (\(downloadSize(model)))")) {
                        models.startDownload([model.catalogID], client: engine.client)
                    }
                }
            }
        } label: {
            HStack(spacing: 5) {
                ReadinessDot(ready: models.isReady(workspace.settings.model), downloading: models.isDownloading(workspace.settings.model))
                Text(workspace.settings.model.title)
            }
            .chip()
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel(String(localized: "Model, \(workspace.settings.model.title)"))
        .accessibilityValue(readiness(workspace.settings.model) ?? "")
        .help(String(localized: "Original: adjustable steps, prompt adherence and negative prompt. Turbo: the distilled checkpoint generates images in four fixed steps. Each model downloads when first used."))
    }

    private func modelItemTitle(_ model: GenerationModel) -> String {
        let name = model == .turbo ? String(localized: "Turbo · 4 steps") : String(localized: "Original")
        guard let state = readiness(model) else { return name }
        return String(localized: "\(name) — \(state)")
    }

    /// "Ready" or "6 GB to download"; nil when the engine cannot say.
    private func readiness(_ model: GenerationModel) -> String? {
        if models.isDownloading(model) { return String(localized: "Downloading") }
        switch models.isReady(model) {
        case true?: return String(localized: "Ready")
        case false?: return String(localized: "\(downloadSize(model)) to download")
        case nil: return nil
        }
    }

    private func downloadSize(_ model: GenerationModel) -> String {
        (models.catalog?.bytesToDownload(for: model.catalogID) ?? 0).formatted(.byteCount(style: .file))
    }

    private var tuningTitle: String {
        String(localized: "\(workspace.settings.model == .turbo ? 4 : workspace.settings.steps) steps")
    }

    /// Moves Original's quality one preset up or down; Turbo's four steps are fixed.
    private func stepQuality(_ delta: Int) {
        guard workspace.settings.model == .original, delta != 0 else { return }
        let presets = QualityPreset.allCases
        let current = presets.firstIndex(of: QualityPreset.nearest(to: workspace.settings.steps)) ?? 2
        workspace.settings.steps = presets[(current + delta).clamped(to: 0...(presets.count - 1))].steps
    }

    /// One round button: send, morphing into stop with a progress ring while work runs.
    private var sendButton: some View {
        SendButton(
            isBusy: generator.isBusy,
            fraction: generator.progress.fraction,
            enabled: canSend,
            title: generator.isBusy ? String(localized: "Stop") : sendTitle,
            action: { generator.isBusy ? generator.cancel(engine: engine) : submit() }
        )
        .help(generator.isBusy ? String(localized: "Stop the current request and the rest of its batch (⌘.)") : sendHelp)
    }

    // MARK: - State

    /// Running work outside the current gallery scope.
    private var busyElsewhere: (entry: UUID, project: UUID?)? {
        guard let active = generator.active, let found = library.entry(active.entry),
              workspace.selection?.contains(found.conversation) == false
        else { return nil }
        return (active.entry, found.conversation.projectID)
    }

    private var canSend: Bool {
        workspace.canSend(generator: generator, library: library, engine: engine)
    }

    private var sendTitle: String {
        switch workspace.workflow {
        case .create: workspace.imageCount == 1 ? String(localized: "Generate") : String(localized: "Generate \(workspace.imageCount) Images")
        case .depth: String(localized: "Estimate Depth")
        case .upscale: String(localized: "Restore and Upscale")
        }
    }

    private var sendHelp: String {
        if engine.state != .ready, !engine.stoppedToSaveMemory { return String(localized: "The engine is not ready") }
        if workspace.workflow == .create, engine.health?.supports(workspace.settings.model) != true {
            return String(localized: "Update the engine in Settings to use Turbo.")
        }
        if !workspace.canSubmit {
            switch workspace.workflow {
            case .create: return String(localized: "Describe an image first")
            case .upscale where workspace.attachment != nil: return String(localized: "This image cannot be upscaled")
            default: return String(localized: "Add an image first")
            }
        }
        return workspace.workflow == .create ? String(localized: "\(sendTitle) (↩ or ⌘↩)") : String(localized: "\(sendTitle) (⌘↩)")
    }

    private func submit() {
        workspace.send(generator: generator, library: library, engine: engine)
    }

    private func chooseImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        if panel.runModal() == .OK, let url = panel.url {
            workspace.attach(url)
        }
    }
}

/// The 32 pt round send button. While work runs it shows stop inside a ring that fills with
/// the engine's progress (spinning when the engine has not reported steps yet).
private struct SendButton: View {
    let isBusy: Bool
    let fraction: Double?
    let enabled: Bool
    let title: String
    let action: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .fill(isBusy ? AnyShapeStyle(Color.primary.opacity(0.08)) : enabled ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(Color.primary.opacity(0.12)))
                Image(systemName: isBusy ? "stop.fill" : "arrow.up")
                    .font(.system(size: isBusy ? 11 : 14, weight: .bold))
                    .foregroundStyle(isBusy ? AnyShapeStyle(.primary) : enabled ? AnyShapeStyle(.white) : AnyShapeStyle(.tertiary))
                    .contentTransition(.symbolEffect(.replace))
                if isBusy {
                    ProgressRing(fraction: fraction)
                        .transition(.scale(scale: 0.6).combined(with: .opacity))
                }
            }
            .frame(width: 32, height: 32)
            .contentShape(Circle())
        }
        .buttonStyle(PressScaleStyle())
        .disabled(!isBusy && !enabled)
        .animation(Theme.motion(Theme.arrive, reduce: reduceMotion), value: isBusy)
        .accessibilityLabel(title)
        .accessibilityValue(isBusy ? fraction.map { $0.formatted(.percent.precision(.fractionLength(0)).locale(.iris)) } ?? "" : "")
    }
}

/// A thin ring around the stop button: determinate once steps are known.
private struct ProgressRing: View {
    let fraction: Double?
    @State private var spin = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            Circle().stroke(Color.primary.opacity(0.1), lineWidth: 2.5)
            Circle()
                .trim(from: 0, to: fraction ?? 0.25)
                .stroke(Color.accentColor, style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                .rotationEffect(.degrees(-90 + (fraction == nil && spin ? 360 : 0)))
                .animation(fraction == nil && !reduceMotion ? .linear(duration: 1).repeatForever(autoreverses: false) : .easeOut(duration: 0.25), value: spin)
                .animation(.easeOut(duration: 0.25), value: fraction)
        }
        .padding(1.25)
        .onAppear { spin = true }
        .accessibilityHidden(true)
    }
}

/// Green when the selected model is on disk, a download arrow when it is not, nothing when
/// the engine cannot say. Without color, a model still to download shows a dashed circle so it
/// differs from one downloading.
struct ReadinessDot: View {
    let ready: Bool?
    var downloading = false
    @Environment(\.accessibilityDifferentiateWithoutColor) private var differentiateWithoutColor

    var body: some View {
        if downloading {
            Image(systemName: "arrow.down.circle").foregroundStyle(.tint).accessibilityHidden(true)
        } else if let ready {
            if ready {
                Circle().fill(.green).frame(width: 6, height: 6).accessibilityHidden(true)
            } else {
                Image(systemName: differentiateWithoutColor ? "circle.dashed" : "arrow.down.circle")
                    .foregroundStyle(.orange).accessibilityHidden(true)
            }
        }
    }
}

/// The shape and resolution of the next image; opens the canvas studio, and scrubs through
/// common ratios when dragged sideways.
private struct AspectChip: View {
    @Environment(Workspace.self) private var workspace
    @Binding var showsStudio: Bool

    var body: some View {
        let size = workspace.settings.size
        Button { showsStudio.toggle() } label: {
            Label(size.ratioLabel, systemImage: size.aspectRatio > 1.05 ? "rectangle" : size.aspectRatio < 0.95 ? "rectangle.portrait" : "square")
                .monospacedDigit()
        }
        .buttonStyle(ChipStyle(active: showsStudio))
        .scrubbing { step($0) }
        .sensoryFeedback(.alignment, trigger: size)
        .fixedSize()
        .help(String(localized: "Shape: \(size.label) pixels. Drag sideways to change the ratio."))
        .accessibilityLabel(String(localized: "Shape, \(size.ratioLabel), \(size.label)"))
        .accessibilityAdjustableAction { step($0 == .increment ? 1 : -1) }
        .popover(isPresented: $showsStudio, arrowEdge: .top) { CanvasStudio() }
    }

    /// The next common ratio wider (positive) or taller (negative), at the same resolution.
    private func step(_ delta: Int) {
        let size = workspace.settings.size
        let detents = CanvasStudio.detents.map(\.ratio)
        let current = size.aspectRatio
        let next = delta > 0 ? detents.first { $0 > current * 1.01 } : detents.last { $0 < current / 1.01 }
        guard let next else { return }
        workspace.settings.size = .fitting(ratio: next, megapixels: size.megapixels)
    }
}

/// How many images the next prompt makes, one after another. A click counts up (wrapping),
/// a sideways drag scrubs, and the context menu picks directly.
private struct CountChip: View {
    @Environment(Workspace.self) private var workspace

    var body: some View {
        Button {
            workspace.imageCount = workspace.imageCount >= Workspace.imageCountRange.upperBound ? Workspace.imageCountRange.lowerBound : workspace.imageCount + 1
        } label: {
            Label(String(localized: "\(workspace.imageCount) images"), systemImage: "square.stack")
                .monospacedDigit()
        }
        .buttonStyle(ChipStyle(active: workspace.imageCount > 1))
        .scrubbing { change($0) }
        .sensoryFeedback(.alignment, trigger: workspace.imageCount)
        .fixedSize()
        .contextMenu {
            ForEach(Array(Workspace.imageCountRange), id: \.self) { count in
                Button(String(localized: "\(count) images")) { workspace.imageCount = count }
            }
        }
        .help(String(localized: "How many images to make from the prompt, one after another, each with its own seed. Click or drag sideways to change."))
        .accessibilityLabel(String(localized: "Number of images, \(workspace.imageCount)"))
        .accessibilityAdjustableAction { change($0 == .increment ? 1 : -1) }
    }

    private func change(_ delta: Int) {
        workspace.imageCount = (workspace.imageCount + delta).clamped(to: Workspace.imageCountRange)
    }
}

/// Offered when the selected model's weights are not on disk yet: download in the app, open
/// the model's page, or hand the setup to an AI agent. Shows progress while downloading.
private struct ModelToast: View {
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var models
    let model: GenerationModel

    var body: some View {
        if let download = models.download {
            DownloadProgress(download: download)
                .toast()
                .transition(.move(edge: .bottom).combined(with: .opacity))
        } else if models.isReady(model) == false, engine.health?.supports(model) == true {
            ModelDownloadOffer(model: model)
                .toast()
                .transition(.move(edge: .bottom).combined(with: .opacity))
        } else if let problem = models.problem {
            HStack(spacing: 8) {
                Label(problem, systemImage: "exclamationmark.triangle").lineLimit(2)
                Spacer(minLength: 0)
                Button(String(localized: "Dismiss")) { models.problem = nil }.buttonStyle(.link)
            }
            .toast()
            .transition(.move(edge: .bottom).combined(with: .opacity))
        }
    }
}

/// "Turbo is not downloaded yet (6.0 GB)" with the three ways to get it.
struct ModelDownloadOffer: View {
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var models
    @Environment(\.openURL) private var openURL
    let model: GenerationModel

    var body: some View {
        let size = (models.catalog?.bytesToDownload(for: model.catalogID) ?? 0).formatted(.byteCount(style: .file))
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) { message(size); Spacer(minLength: 4); actions }
            VStack(alignment: .leading, spacing: 8) { message(size); HStack(spacing: 10) { actions } }
        }
    }

    private func message(_ size: String) -> some View {
        Label(String(localized: "\(model.fullTitle) is not downloaded yet (\(size)). It also downloads on first use."), systemImage: "arrow.down.circle")
            .fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder private var actions: some View {
        Button(String(localized: "Download in App")) {
            models.startDownload([model.catalogID], client: engine.client)
        }
        .buttonStyle(.borderedProminent)
        .controlSize(.small)
        if let url = models.info(model)?.url {
            Button(String(localized: "Hugging Face ↗")) { openURL(url) }
                .buttonStyle(.link)
                .help(url.absoluteString)
        }
        CopyAgentPromptButton(compact: true)
    }
}

/// Bytes downloaded of the running model download, with Cancel.
struct DownloadProgress: View {
    @Environment(EngineController.self) private var engine
    @Environment(ModelManager.self) private var models
    let download: ModelManager.Download

    var body: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 4) {
                Text(String(localized: "Downloading \(title)"))
                ProgressView(value: download.fraction)
                    .progressViewStyle(.linear)
                    .accessibilityValue(detail)
                Text(detail).font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
            Button(String(localized: "Cancel")) { models.cancelDownload(client: engine.client) }
                .controlSize(.small)
        }
    }

    private var title: String {
        let id = download.modelID ?? download.models.first ?? ""
        return models.catalog?.model(id)?.displayTitle ?? id
    }

    private var detail: String {
        guard download.bytesTotal > 0 else { return String(localized: "Preparing…") }
        return String(localized: "\(download.bytesDone.formatted(.byteCount(style: .file))) of \(download.bytesTotal.formatted(.byteCount(style: .file)))")
    }
}

/// The attached image and the choice of what to do with it.
private struct AttachmentRow: View {
    @Environment(Workspace.self) private var workspace
    let attachment: Workspace.Attachment

    var body: some View {
        @Bindable var workspace = workspace
        HStack(alignment: .center, spacing: 12) {
            StoredImage(url: attachment.url, maxPixels: 200, placeholder: "photo", version: attachment.id.uuidString)
                .frame(width: 52, height: 52)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(.separator))
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text(attachment.name)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Button {
                        workspace.attachment = nil
                    } label: {
                        Image(systemName: "xmark.circle.fill").foregroundStyle(.tertiary)
                    }
                    .buttonStyle(.borderless)
                    .help(String(localized: "Remove Image"))
                    .accessibilityLabel(String(localized: "Remove Image"))
                }
                HStack(spacing: 6) {
                    Picker(String(localized: "Action"), selection: $workspace.imageWorkflow) {
                        ForEach(Workflow.imageWorkflows) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .fixedSize()
                    ProcessingOptionsChip()
                }
            }
            Spacer(minLength: 8)
            Text(explanation)
                .font(.caption)
                .foregroundStyle(.secondary)
                .accessibilityLabel(explanation.spokenSizes)
                .multilineTextAlignment(.trailing)
                .frame(maxWidth: 230, alignment: .trailing)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// What the chosen action will make of this image, with the sizes when known.
    private var explanation: String {
        if workspace.imageWorkflow == .depth { return String(localized: "Relative depth: near is bright, not in meters.") }
        guard let size = attachment.pixelSize else { return String(localized: "Repairs blur, noise and compression while enlarging.") }
        let budget = workspace.processing.upscaleBudget
        if let refusal = Upscaling.refusal(for: size, budget: budget) { return refusal }
        return String(localized: "Repairs blur, noise and compression while enlarging: \(size.pixelLabel) → \(Upscaling.output(for: size, budget: budget).pixelLabel).")
    }
}

/// The attached image's options at hand: depth resolution, or the restorer's color correction and
/// size budget. The full explanations live in Settings › Image Processing.
private struct ProcessingOptionsChip: View {
    @Environment(Workspace.self) private var workspace

    var body: some View {
        @Bindable var workspace = workspace
        Menu {
            if workspace.imageWorkflow == .depth {
                Picker(String(localized: "Depth resolution"), selection: $workspace.processing.depthMaxSide) {
                    ForEach(ProcessingOptions.depthSides, id: \.self) { Text(String(localized: "\(String($0)) px")).tag($0) }
                }
                .pickerStyle(.inline)
            } else {
                Toggle(String(localized: "Wavelet color correction"), isOn: $workspace.processing.colorFix)
                Toggle(String(localized: "Automatic size budget"), isOn: $workspace.processing.upscaleBudget)
            }
            Divider()
            Button(String(localized: "Image Processing Settings…")) { workspace.openControls(.processing) }
        } label: {
            Label(title, systemImage: "slider.horizontal.3").chip()
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help(String(localized: "Options for this action"))
        .accessibilityLabel(String(localized: "Options, \(title)"))
    }

    private var title: String {
        if workspace.imageWorkflow == .depth { return String(localized: "\(String(workspace.processing.depthMaxSide)) px") }
        let options = workspace.processing
        switch (options.upscaleBudget, options.colorFix) {
        case (true, true): return String(localized: "Default")
        case (false, true): return String(localized: "No budget")
        case (true, false): return String(localized: "No color fix")
        case (false, false): return String(localized: "No budget, no color fix")
        }
    }
}

/// Reveal running work outside this gallery scope.
private struct BusyElsewhere: View {
    @Environment(Library.self) private var library
    @Environment(Workspace.self) private var workspace
    let entry: UUID
    let project: Project?

    var body: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.mini)
            Text(project.map { String(localized: "Generating in “\($0.name)”") } ?? String(localized: "Generating outside this project"))
                .lineLimit(1)
            Button(String(localized: "Show")) { workspace.reveal(entry, library: library) }
                .buttonStyle(.link)
        }
        .foregroundStyle(.secondary)
        .toast()
    }
}

struct Notice: View {
    let text: String
    let systemImage: String

    init(_ text: String, systemImage: String) {
        self.text = text
        self.systemImage = systemImage
    }

    var body: some View {
        Label(text, systemImage: systemImage)
            .foregroundStyle(.secondary)
            .toast()
    }
}

extension View {
    /// A notice floating above the composer.
    func toast() -> some View {
        font(.callout)
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .frame(maxWidth: .infinity, alignment: .leading)
            .floatingSurface(radius: 14)
    }

    /// Attach dropped images for processing.
    func acceptsImageDrops() -> some View { modifier(ImageDrop()) }
}

private struct ImageDrop: ViewModifier {
    @Environment(Library.self) private var library
    @Environment(Workspace.self) private var workspace
    @State private var targeted = false

    func body(content: Content) -> some View {
        content
            .dropDestination(for: URL.self) { urls, _ in
                // Gallery drags move entries instead of attaching.
                guard let url = urls.first, library.entryID(forImage: url) == nil,
                      (try? url.resourceValues(forKeys: [.contentTypeKey]))?.contentType?.conforms(to: .image) == true
                else { return false }
                workspace.attach(url)
                return true
            } isTargeted: { targeted = $0 }
            .overlay {
                if targeted {
                    RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                        .strokeBorder(Color.accentColor, lineWidth: 2)
                        .overlay {
                            Text(String(localized: "Drop to restore and upscale, or to estimate depth"))
                                .font(.headline)
                                .padding(.horizontal, 14)
                                .padding(.vertical, 8)
                                .background(.fieldBackground, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(.separator))
                        }
                        .padding(8)
                        .allowsHitTesting(false)
                }
            }
    }
}
