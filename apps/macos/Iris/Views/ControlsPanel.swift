import SwiftUI

/// Settings and fine controls in one panel inside the window: generation, image processing, the
/// engine and its memory, models and the library, and general preferences. It grows out of the
/// bottom-left Settings button and closes with Esc, a click outside, or its close button.
struct ControlsOverlay: View {
    @Environment(Workspace.self) private var workspace
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack(alignment: .bottomLeading) {
            if workspace.showsControls {
                // a light scrim: the panel is in charge, and a click outside closes it
                Color.black.opacity(0.12)
                    .ignoresSafeArea()  // no seam under the toolbar
                    .contentShape(Rectangle())
                    .onTapGesture { workspace.showsControls = false }
                    .accessibilityHidden(true)
                    .transition(.opacity)
                ControlsPanel()
                    .padding(12)
                    .transition(reduceMotion ? .opacity : .scale(scale: 0.94, anchor: .bottomLeading).combined(with: .opacity))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
        .animation(Theme.motion(Theme.spring, reduce: reduceMotion) ?? .easeOut(duration: 0.15), value: workspace.showsControls)
        .onChange(of: workspace.showsControls) { _, shows in
            // back to the prompt once the window behind is enabled again
            if !shows { Task { workspace.focusPrompt() } }
        }
    }
}

private struct ControlsPanel: View {
    @Environment(Workspace.self) private var workspace
    @FocusState private var sectionsFocused: Bool

    var body: some View {
        @Bindable var workspace = workspace
        HStack(spacing: 0) {
            List(ControlsSection.allCases, selection: Binding(
                get: { workspace.controlsSection },
                set: { if let section = $0 { workspace.controlsSection = section } }
            )) { section in
                Label(section.title, systemImage: section.symbol).tag(section)
            }
            .listStyle(.sidebar)
            .scrollContentBackground(.hidden)
            .frame(width: 196)
            .focused($sectionsFocused)
            .accessibilityLabel(String(localized: "Settings sections"))
            Divider()
            VStack(spacing: 0) {
                HStack {
                    Text(workspace.controlsSection.title)
                        .font(.title3.weight(.semibold))
                        .accessibilityAddTraits(.isHeader)
                    Spacer()
                    Button {
                        workspace.showsControls = false
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 11, weight: .semibold))
                            .frame(width: 22, height: 22)
                            .background(Circle().fill(Color.primary.opacity(0.08)))
                            .contentShape(Circle())
                    }
                    .buttonStyle(PressScaleStyle())
                    .keyboardShortcut(.cancelAction)
                    .help(String(localized: "Close Settings (Esc)"))
                    .accessibilityLabel(String(localized: "Close Settings"))
                }
                .padding(.horizontal, 20)
                .padding(.top, 14)
                .padding(.bottom, 2)
                page
                    .scrollContentBackground(.hidden)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(maxWidth: 720, maxHeight: 640)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .floatingSurface(radius: 14)
        .accessibilityElement(children: .contain)
        .accessibilityAddTraits(.isModal)
        .accessibilityLabel(String(localized: "Settings"))
        // keys go to the panel, not to the prompt or gallery behind it
        .onAppear { sectionsFocused = true }
    }

    @ViewBuilder private var page: some View {
        switch workspace.controlsSection {
        case .generation: GenerationPage()
        case .processing: ProcessingPage()
        case .engine: EnginePage()
        case .models: ModelsPage()
        case .general: GeneralPage()
        }
    }
}

/// The bottom-left Settings button. In the sidebar it is a row with the engine's state beside it;
/// with the sidebar collapsed it floats in the window's corner and carries a badge when the engine
/// needs attention.
struct ControlsButton: View {
    enum Placement { case sidebar, floating }

    @Environment(Workspace.self) private var workspace
    @Environment(EngineController.self) private var engine
    let placement: Placement
    @State private var hovering = false

    var body: some View {
        switch placement {
        case .sidebar:
            Button { workspace.openControls() } label: {
                HStack(spacing: 8) {
                    Image(systemName: "gearshape").frame(width: 18)
                    Text(String(localized: "Settings"))
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)
            .foregroundStyle(.secondary)
            .help(String(localized: "Settings (⌘,)"))
        case .floating:
            Button { workspace.openControls() } label: {
                Image(systemName: "gearshape")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, height: 34)
                    .background(Circle().fill(Color.primary.opacity(hovering ? 0.05 : 0)))
                    .contentShape(Circle())
            }
            .buttonStyle(PressScaleStyle())
            .floatingSurface(radius: 17)
            .onHover { hovering = $0 }
            .animation(.easeOut(duration: 0.12), value: hovering)
            .overlay(alignment: .topTrailing) {
                if needsAttention { StatusDot(ok: false).offset(x: 1, y: -1) }
            }
            .help(String(localized: "Settings (⌘,)"))
            .accessibilityLabel(String(localized: "Settings"))
            .accessibilityValue(needsAttention ? String(localized: "Engine offline") : "")
        }
    }

    private var needsAttention: Bool {
        switch engine.state {
        case .failed: true
        case .stopped: !engine.stoppedToSaveMemory
        case .ready, .starting: false
        }
    }
}
