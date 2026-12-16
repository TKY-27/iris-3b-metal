import SwiftUI

/// Free aspect ratio and resolution for the next image: a canvas to drag, a log-scale ratio
/// scrubber with magnetic common ratios, a megapixel control and exact pixel fields. Every size
/// it sets is one the engine accepts (`ImageSize.fitting`).
struct CanvasStudio: View {
    @Environment(Workspace.self) private var workspace
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The resolution asked for; sizes snapped to 16 pixels would otherwise drift it.
    @State private var targetMegapixels: Double?

    struct Detent: Identifiable {
        let w: Int
        let h: Int
        var ratio: Double { Double(w) / Double(h) }
        var label: String { "\(w):\(h)" }
        var id: String { label }
    }

    /// Common ratios the scrubber and canvas snap to, tallest first.
    static let detents: [Detent] = [(9, 16), (2, 3), (3, 4), (4, 5), (1, 1), (5, 4), (4, 3), (3, 2), (16, 9), (21, 9)]
        .map { Detent(w: $0.0, h: $0.1) }

    /// 1 MP is the training resolution; its button carries a star, read aloud as "recommended".
    /// Keys of their own: sizes read differently from the quality presets in Japanese.
    static let megapixelPresets: [(value: Double, title: String)] = [
        (0.5, String(localized: "resolution.fast", defaultValue: "Fast")),
        (1.0, String(localized: "resolution.native", defaultValue: "Native")),
        (1.5, String(localized: "resolution.high", defaultValue: "High")),
        (2.0, String(localized: "resolution.ultra", defaultValue: "Ultra")),
    ]
    static let recommendedMegapixels = 1.0
    /// Iris-3B's sweet spot around its 1 MP training resolution.
    static let sweetSpot = 0.75...1.4

    private var size: ImageSize { workspace.settings.size }
    private var megapixels: Double { targetMegapixels ?? size.megapixels }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text(String(localized: "Canvas")).font(.headline)
                Spacer()
                Button(action: swap) {
                    Label(String(localized: "Swap Orientation"), systemImage: "arrow.left.arrow.right")
                }
                .buttonStyle(ChipStyle())
                .help(String(localized: "Swap width and height (⇧⌘R)"))
            }
            CanvasPad(size: size, setRatio: { setRatio($0, magnetic: true) })
                .frame(maxWidth: .infinity)
            ratioScrubber
            ratioChips
            Divider()
            resolution
            Divider()
            exactSize
        }
        .padding(16)
        .frame(width: 344)
        .animation(Theme.motion(Theme.arrive, reduce: reduceMotion), value: size)
    }

    // MARK: - Ratio

    private var ratioScrubber: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(String(localized: "Aspect ratio")).fontWeight(.semibold)
                Spacer()
                Text(size.ratioLabel).monospacedDigit().foregroundStyle(.secondary)
            }
            Slider(
                value: Binding(
                    get: { log(size.aspectRatio) / log(4) },
                    set: { setRatio(pow(4, $0), magnetic: true) }
                ),
                in: -1...1
            )
            .accessibilityLabel(String(localized: "Aspect ratio"))
            .accessibilityValue(size.ratioLabel)
            .sensoryFeedback(.alignment, trigger: currentDetent?.id)
            HStack {
                Text(String(localized: "Tall"))
                Spacer()
                Text(verbatim: "1:1")
                Spacer()
                Text(String(localized: "Wide"))
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .accessibilityHidden(true)
        }
    }

    /// Square and portrait ratios on the first row, landscape on the second.
    private var ratioChips: some View {
        VStack(spacing: 6) {
            Grid(horizontalSpacing: 6, verticalSpacing: 6) {
                GridRow { ForEach(Self.detents.filter { $0.w <= $0.h }.reversed()) { ratioChip($0) } }
                GridRow { ForEach(Self.detents.filter { $0.w > $0.h }) { ratioChip($0) } }
            }
            Button(action: matchImage) {
                Label(String(localized: "Match Image…"), systemImage: "photo").frame(maxWidth: .infinity)
            }
            .buttonStyle(ChipStyle())
            .help(String(localized: "Use the aspect ratio of an image file"))
        }
    }

    private func ratioChip(_ detent: Detent) -> some View {
        Button { setRatio(detent.ratio, magnetic: false) } label: {
            Text(verbatim: detent.label).monospacedDigit().frame(maxWidth: .infinity)
        }
        .buttonStyle(ChipStyle(active: currentDetent?.id == detent.id))
    }

    private var currentDetent: Detent? {
        Self.detents.first { abs(log($0.ratio / size.aspectRatio)) < 0.02 }
    }

    // MARK: - Resolution

    private var resolution: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(String(localized: "Resolution")).fontWeight(.semibold)
                Spacer()
                Text(String(localized: "\(megapixels.formatted(.number.precision(.fractionLength(1...2)))) MP")).monospacedDigit().foregroundStyle(.secondary)
            }
            HStack(spacing: 6) {
                ForEach(Self.megapixelPresets, id: \.value) { preset in
                    Button {
                        setMegapixels(preset.value)
                    } label: {
                        VStack(spacing: 0) {
                            Text(String(localized: "\(preset.value.formatted(.number.precision(.fractionLength(1)))) MP")).monospacedDigit()
                            HStack(spacing: 2) {
                                Text(preset.title)
                                if preset.value == Self.recommendedMegapixels {
                                    Image(systemName: "star.fill").imageScale(.small)
                                }
                            }
                            .font(.caption2)
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(MegapixelStyle(active: abs(megapixels - preset.value) < 0.05))
                    .accessibilityLabel(preset.value == Self.recommendedMegapixels
                        ? String(localized: "\(preset.value.formatted(.number.precision(.fractionLength(1)))) MP, \(preset.title), recommended")
                        : String(localized: "\(preset.value.formatted(.number.precision(.fractionLength(1)))) MP, \(preset.title)"))
                }
            }
            Slider(
                value: Binding(get: { megapixels }, set: { setMegapixels(($0 * 20).rounded() / 20) }),
                in: ImageSize.megapixelRange
            )
            .accessibilityLabel(String(localized: "Resolution"))
            .accessibilityValue(String(localized: "\(megapixels.formatted(.number.precision(.fractionLength(1...2)))) MP"))
            if !Self.sweetSpot.contains(size.megapixels) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                    Text(String(localized: "Iris-3B was trained at about 1 MP. Far from it, images can lose detail or repeat parts, and large sizes take much longer."))
                        .font(.caption)
                        .fixedSize(horizontal: false, vertical: true)
                    Button(String(localized: "Snap to 1 MP")) { setMegapixels(1) }
                        .controlSize(.small)
                }
                .padding(8)
                .background(Color.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
        }
    }

    // MARK: - Exact size

    private var exactSize: some View {
        HStack(spacing: 6) {
            Text(String(localized: "Size")).fontWeight(.semibold)
            Spacer()
            dimension(String(localized: "Width"), value: size.width) { ImageSize.snapped(width: $0, height: size.height) }
            Text(verbatim: "×").foregroundStyle(.secondary)
            dimension(String(localized: "Height"), value: size.height) { ImageSize.snapped(width: size.width, height: $0) }
        }
    }

    private func dimension(_ title: String, value: Int, make: @escaping (Int) -> ImageSize) -> some View {
        let binding = Binding(get: { value }, set: { set(make($0)) })
        return HStack(spacing: 2) {
            TextField(title, value: binding, format: .number.grouping(.never))
                .labelsHidden()
                .multilineTextAlignment(.trailing)
                .monospacedDigit()
                .frame(width: 52)
            Stepper(title, value: binding, step: ImageSize.sizeMultiple)
                .labelsHidden()
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(title)
    }

    // MARK: - Changes

    private func setRatio(_ ratio: Double, magnetic: Bool) {
        var ratio = ratio
        // within 2.5 % of the scale's span, rest on the common ratio
        if magnetic, let detent = Self.detents.first(where: { abs(log($0.ratio / ratio)) / log(16) < 0.025 }) {
            ratio = detent.ratio
        }
        set(.fitting(ratio: ratio, megapixels: megapixels))
    }

    private func setMegapixels(_ value: Double) {
        targetMegapixels = value.clamped(to: ImageSize.megapixelRange)
        set(.fitting(ratio: size.aspectRatio, megapixels: megapixels))
    }

    private func set(_ new: ImageSize) {
        if new != workspace.settings.size { workspace.settings.size = new }
    }

    private func swap() {
        withAnimation(Theme.motion(Theme.press, reduce: reduceMotion)) { workspace.settings.size = size.swapped }
    }

    private func matchImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        guard panel.runModal() == .OK, let url = panel.url, let pixels = ImageFiles.pixelSize(of: url),
              pixels.width > 0, pixels.height > 0 else { return }
        setRatio(pixels.width / pixels.height, magnetic: false)
    }
}

/// The canvas: the frame of the next image drawn to scale over a faint grid. Drag anywhere to
/// pull its corner; the ratio follows the pointer.
private struct CanvasPad: View {
    let size: ImageSize
    let setRatio: (Double) -> Void
    @State private var dragging = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private static let side: CGFloat = 176
    private static let inset: CGFloat = 16

    var body: some View {
        let box = Self.side - 2 * Self.inset
        let ratio = size.aspectRatio
        let frame = ratio >= 1 ? CGSize(width: box, height: box / ratio) : CGSize(width: box * ratio, height: box)
        ZStack {
            RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Color.primary.opacity(0.04))
            Canvas { context, area in
                var lines = Path()
                for offset in stride(from: CGFloat(22), to: area.width, by: 22) {
                    lines.move(to: CGPoint(x: offset, y: 0))
                    lines.addLine(to: CGPoint(x: offset, y: area.height))
                    lines.move(to: CGPoint(x: 0, y: offset))
                    lines.addLine(to: CGPoint(x: area.width, y: offset))
                }
                context.stroke(lines, with: .color(.primary.opacity(0.06)), lineWidth: 0.5)
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(Color.accentColor.opacity(0.14))
                .strokeBorder(Color.accentColor, lineWidth: 1.5)
                .frame(width: frame.width, height: frame.height)
            VStack(spacing: 1) {
                Text(size.label).font(.callout.weight(.medium))
                Text(String(localized: "\(size.megapixels.formatted(.number.precision(.fractionLength(1...2)))) MP")).font(.caption2).foregroundStyle(.secondary)
            }
            .monospacedDigit()
            Circle()
                .fill(.white)
                .overlay(Circle().strokeBorder(Color.accentColor, lineWidth: 2))
                .shadow(color: .black.opacity(0.2), radius: 2, y: 1)
                .frame(width: dragging ? 16 : 13, height: dragging ? 16 : 13)
                .position(x: (Self.side + frame.width) / 2, y: (Self.side + frame.height) / 2)
        }
        .frame(width: Self.side, height: Self.side)
        .contentShape(Rectangle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { drag in
                    dragging = true
                    let dx = max(4, abs(drag.location.x - Self.side / 2))
                    let dy = max(4, abs(drag.location.y - Self.side / 2))
                    setRatio(dx / dy)
                }
                .onEnded { _ in dragging = false }
        )
        .animation(reduceMotion ? nil : dragging ? .interactiveSpring(response: 0.22, dampingFraction: 0.82) : Theme.arrive, value: size)
        .animation(Theme.motion(Theme.press, reduce: reduceMotion), value: dragging)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(String(localized: "Canvas"))
        .accessibilityValue(String(localized: "Shape, \(size.ratioLabel), \(size.label)"))
    }
}

/// A two-line megapixel preset in the chip look.
private struct MegapixelStyle: ButtonStyle {
    let active: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.caption)
            .foregroundStyle(active ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
            .padding(.vertical, 5)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(active ? Color.accentColor.opacity(0.14) : Color.primary.opacity(0.05)))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(active ? Color.accentColor.opacity(0.5) : Color.primary.opacity(0.07), lineWidth: 0.5))
            .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.96 : 1)
            .animation(Theme.motion(Theme.press, reduce: reduceMotion), value: configuration.isPressed)
    }
}
