import AppKit
import SwiftUI

/// Quality and prompt adherence as named presets on native tick-mark sliders, the exact
/// numbers one `>` away, then the seed and negative prompt.
struct GenerationControls: View {
    @Environment(Workspace.self) private var workspace
    @Environment(\.dismiss) private var dismiss
    /// Inside the Settings panel rather than the composer's popover.
    var embedded = false
    @State private var showsExactSteps = false
    @State private var showsExactGuidance = false
    @State private var copiedSeed = false

    var body: some View {
        @Bindable var workspace = workspace
        VStack(alignment: .leading, spacing: 16) {
            if workspace.settings.model == .original {
                PresetRow(
                    title: String(localized: "Quality"),
                    note: String(localized: "More steps refine detail and take longer. Iris-3B was evaluated at \(GenerationSettings.evaluatedSteps)."),
                    valueTitle: workspace.settings.qualityTitle,
                    presets: QualityPreset.allCases.map(\.title),
                    index: QualityPreset.allCases.firstIndex(of: QualityPreset.nearest(to: workspace.settings.steps)) ?? 2,
                    select: { workspace.settings.steps = QualityPreset.allCases[$0].steps },
                    expanded: $showsExactSteps
                ) {
                    ExactNumber(title: String(localized: "Steps"), value: $workspace.settings.steps, range: GenerationSettings.stepRange)
                    Text(String(localized: "Fewer steps are faster but soften fine detail such as hands. Use \(GenerationSettings.evaluatedSteps) for final images."))
                }
                Divider()
                PresetRow(
                    title: String(localized: "Prompt Adherence"),
                    note: String(localized: "How literally the image follows the prompt (guidance). Very high values can look harsh."),
                    valueTitle: workspace.settings.adherenceTitle,
                    presets: AdherencePreset.allCases.map(\.title),
                    index: AdherencePreset.nearest(to: workspace.settings.cfgScale).rawValue,
                    select: { workspace.settings.cfgScale = AdherencePreset.allCases[$0].cfgScale },
                    expanded: $showsExactGuidance
                ) {
                    ExactGuidance(value: $workspace.settings.cfgScale)
                    Text(String(localized: "\(AdherencePreset.balanced.cfgScale.formatted()) is the checkpoint's default."))
                }
                Divider()
            } else if !embedded {  // the panel explains Turbo under its model picker
                VStack(alignment: .leading, spacing: 6) {
                    Text(String(localized: "Turbo")).fontWeight(.semibold)
                    Text(String(localized: "The distilled Iris-3B checkpoint: four fixed steps with guidance built in, so quality, prompt adherence and the negative prompt are not adjustable. Each model downloads when first used, and switching models takes a moment."))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            VStack(alignment: .leading, spacing: 8) {
                Toggle(String(localized: "New seed for every image"), isOn: $workspace.settings.randomizeSeed)
                seedRow
                if workspace.settings.model == .original {
                    TextField(String(localized: "Avoid"), text: $workspace.settings.negativePrompt, prompt: Text(String(localized: "Things to avoid (negative prompt)")), axis: .vertical)
                        .lineLimit(1...3)
                        .textFieldStyle(.roundedBorder)
                }
            }
            HStack {
                if !embedded {
                    Button(String(localized: "All Settings…")) {
                        dismiss()  // the popover, so it does not linger above the panel
                        workspace.openControls(.generation)
                    }
                        .help(String(localized: "Model, canvas, sampling and image processing in one place (⌘,)"))
                }
                Spacer()
                Button(String(localized: "Restore Defaults")) { workspace.settings.restoreDefaults() }
                    .disabled(workspace.settings.hasDefaultTuning)
            }
        }
        .padding(embedded ? 0 : 16)
        .frame(width: embedded ? nil : 320)
    }

    /// The pinned seed to edit, or the last drawn one, each with a copy button. Hidden while a
    /// random seed has not been drawn yet.
    @ViewBuilder private var seedRow: some View {
        @Bindable var workspace = workspace
        if !workspace.settings.randomizeSeed || workspace.settings.seed != 0 {
            LabeledContent(workspace.settings.randomizeSeed ? String(localized: "Last seed") : String(localized: "Seed")) {
                HStack(spacing: 4) {
                    if workspace.settings.randomizeSeed {
                        Text(verbatim: String(workspace.settings.seed))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    } else {
                        TextField(String(localized: "Seed"), value: $workspace.settings.seed, format: .number.grouping(.never))
                            .labelsHidden()
                            .multilineTextAlignment(.trailing)
                            .frame(width: 110)
                    }
                    Button(action: copySeed) {
                        Image(systemName: copiedSeed ? "checkmark" : "doc.on.doc")
                            .contentTransition(.symbolEffect(.replace))
                    }
                    .buttonStyle(.borderless)
                    .help(String(localized: "Copy Seed"))
                    .accessibilityLabel(copiedSeed ? String(localized: "Copied") : String(localized: "Copy Seed"))
                }
            }
            .task(id: copiedSeed) {
                guard copiedSeed else { return }
                try? await Task.sleep(for: .seconds(1.5))
                copiedSeed = false
            }
        }
    }

    private func copySeed() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(String(workspace.settings.seed), forType: .string)
        copiedSeed = true
    }
}

/// A named preset slider; `>` reveals the exact control.
private struct PresetRow<Exact: View>: View {
    let title: String
    let note: String
    let valueTitle: String
    let presets: [String]
    let index: Int
    let select: (Int) -> Void
    @Binding var expanded: Bool
    @ViewBuilder var exact: Exact

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 4) {
                Text(title).fontWeight(.semibold)
                Spacer()
                Button {
                    expanded.toggle()
                } label: {
                    HStack(spacing: 3) {
                        Text(valueTitle)
                        Image(systemName: "chevron.right")
                            .font(.caption2.weight(.semibold))
                            .rotationEffect(.degrees(expanded ? 90 : 0))
                    }
                    .foregroundStyle(.secondary)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.borderless)
                .help(expanded ? String(localized: "Hide the exact value") : String(localized: "Show the exact value"))
                .accessibilityLabel(String(localized: "\(valueTitle), exact value"))
            }
            TickSlider(count: presets.count, index: index, valueTitles: presets, select: select)
                .accessibilityLabel(Text(title))
            HStack {
                Text(presets.first ?? "")
                Spacer()
                Text(presets.last ?? "")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .accessibilityHidden(true)
            Text(note)
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if expanded {
                VStack(alignment: .leading, spacing: 6) { exact }
                    .font(.callout)
                    .foregroundStyle(.secondary)  // the explanation; the fields stay primary
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 4)
            }
        }
    }
}

/// A native slider that rests only on its tick marks. Every user change selects a preset,
/// including the nearest one when a custom number is set.
struct TickSlider: NSViewRepresentable {
    let count: Int
    let index: Int
    let valueTitles: [String]
    let select: (Int) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSSlider {
        let slider = NSSlider(
            value: Double(index), minValue: 0, maxValue: Double(max(count - 1, 1)),
            target: context.coordinator, action: #selector(Coordinator.changed(_:))
        )
        slider.numberOfTickMarks = count
        slider.allowsTickMarkValuesOnly = true
        slider.isContinuous = true
        return slider
    }

    func updateNSView(_ slider: NSSlider, context: Context) {
        context.coordinator.select = select
        if slider.integerValue != index { slider.integerValue = index }
        slider.setAccessibilityValueDescription(valueTitles.indices.contains(index) ? valueTitles[index] : nil)
    }

    @MainActor
    final class Coordinator: NSObject {
        var select: (Int) -> Void = { _ in }

        @objc func changed(_ slider: NSSlider) {
            select(slider.integerValue)
        }
    }
}

private struct ExactNumber: View {
    let title: String
    @Binding var value: Int
    let range: ClosedRange<Int>

    var body: some View {
        HStack {
            Text(title)
            Spacer()
            HStack(spacing: 4) {
                TextField(title, value: $value, format: .number.grouping(.never))
                    .labelsHidden()
                    .multilineTextAlignment(.trailing)
                    .frame(width: 56)
                Stepper(title, value: $value, in: range)
                    .labelsHidden()
            }
        }
        .foregroundStyle(.primary)
        .onChange(of: value) { _, new in
            if !range.contains(new) { value = new.clamped(to: range) }
        }
    }
}

private struct ExactGuidance: View {
    @Binding var value: Double

    var body: some View {
        HStack {
            Text(String(localized: "Guidance scale"))
            Spacer()
            HStack(spacing: 4) {
                TextField(String(localized: "Guidance scale"), value: $value, format: .number.precision(.fractionLength(1...2)))
                    .labelsHidden()
                    .multilineTextAlignment(.trailing)
                    .frame(width: 56)
                Stepper(String(localized: "Guidance scale"), value: $value, in: GenerationSettings.guidanceRange, step: 0.25)
                    .labelsHidden()
            }
        }
        .foregroundStyle(.primary)
        .onChange(of: value) { _, new in
            if !GenerationSettings.guidanceRange.contains(new) { value = new.clamped(to: GenerationSettings.guidanceRange) }
        }
    }
}
