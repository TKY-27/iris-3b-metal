import SwiftUI

/// The few measures the app's own surfaces share. Color comes from the system (accent, labels,
/// separators): no brand gradients or glows. Floating surfaces (the composer, notices, hovered
/// cards) take a soft shadow so they read as above the gallery they float over.
enum Theme {
    /// The floating prompt pill.
    static let pillRadius: CGFloat = 20
    static let pillMaxWidth: CGFloat = 760
    static let cardRadius: CGFloat = 10
    /// Images in the gallery and the inspector.
    static let tileRadius: CGFloat = 8

    /// Critically damped, as UI that nobody flicked should be.
    static let spring = Animation.spring(response: 0.3, dampingFraction: 1)
    /// A pressed control: quick, with a little give.
    static let press = Animation.spring(response: 0.24, dampingFraction: 0.72)
    /// Something arriving: a finished image, a notice, the stop button.
    static let arrive = Animation.spring(response: 0.42, dampingFraction: 0.78)

    /// `animation`, or none when Reduce Motion is on.
    static func motion(_ animation: Animation, reduce: Bool) -> Animation? { reduce ? nil : animation }
}

extension ShapeStyle where Self == Color {
    /// The text field background: white in light appearance, raised grey in dark.
    static var fieldBackground: Color { Color(nsColor: .textBackgroundColor) }
}

extension View {
    /// A translucent floating surface: material, hairline edge and a soft shadow. With Reduce
    /// Transparency the surface is opaque and its edge firmer.
    func floatingSurface(radius: CGFloat) -> some View { modifier(FloatingSurface(radius: radius)) }

    /// The capsule look of a composer chip, for menus whose label is drawn by SwiftUI.
    func chip(active: Bool = false) -> some View { modifier(ChipLook(active: active, pressed: false)) }
}

private struct FloatingSurface: ViewModifier {
    let radius: CGFloat
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        content
            .background {
                if reduceTransparency {
                    shape.fill(Color(nsColor: .windowBackgroundColor))
                } else {
                    shape.fill(.regularMaterial)
                }
            }
            .overlay(shape.strokeBorder(Color.primary.opacity(reduceTransparency ? 0.25 : 0.1), lineWidth: 0.5))
            .shadow(color: .black.opacity(0.12), radius: 14, y: 6)
            .shadow(color: .black.opacity(0.06), radius: 2, y: 1)
    }
}

/// A capsule chip button: a hover fill and a springy press.
struct ChipStyle: ButtonStyle {
    var active = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label.modifier(ChipLook(active: active, pressed: configuration.isPressed))
    }
}

private struct ChipLook: ViewModifier {
    let active: Bool
    let pressed: Bool
    @State private var hovering = false
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        content
            .font(.callout)
            .lineLimit(1)
            .foregroundStyle(active ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
            .padding(.horizontal, 10)
            .frame(height: 28)
            .background(Capsule().fill(Color.primary.opacity(hovering && isEnabled ? 0.1 : 0.05)))
            .overlay(Capsule().strokeBorder(Color.primary.opacity(0.07), lineWidth: 0.5))
            .contentShape(Capsule())
            .scaleEffect(pressed && !reduceMotion ? 0.96 : 1)
            .opacity(isEnabled ? 1 : 0.5)
            .animation(Theme.motion(Theme.press, reduce: reduceMotion), value: pressed)
            .animation(.easeOut(duration: 0.12), value: hovering)
            .onHover { hovering = $0 }
    }
}

/// A button that springs down a little under the pointer, for icon buttons drawn by hand.
struct PressScaleStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.92 : 1)
            .animation(Theme.motion(Theme.press, reduce: reduceMotion), value: configuration.isPressed)
    }
}

/// Horizontal drag-scrubbing on a chip: each `notch` points moves the value one step.
struct Scrubbing: ViewModifier {
    var notch: CGFloat = 22
    let step: (Int) -> Void
    @State private var applied = 0

    func body(content: Content) -> some View {
        content.simultaneousGesture(
            DragGesture(minimumDistance: 6)
                .onChanged { drag in
                    let notches = Int((drag.translation.width / notch).rounded(.towardZero))
                    if notches != applied {
                        step(notches - applied)
                        applied = notches
                    }
                }
                .onEnded { _ in applied = 0 }
        )
    }
}

extension View {
    func scrubbing(notch: CGFloat = 22, step: @escaping (Int) -> Void) -> some View {
        modifier(Scrubbing(notch: notch, step: step))
    }
}
