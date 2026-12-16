import CoreGraphics
import Foundation

/// What a conversation entry asks the engine to do.
enum Workflow: String, Codable, CaseIterable, Identifiable, Sendable {
    case create, depth, upscale

    var id: Self { self }

    var title: String {
        switch self {
        case .create: String(localized: "Create Image")
        case .depth: String(localized: "Estimate Depth")
        case .upscale: String(localized: "Restore and Upscale")
        }
    }

    var symbol: String {
        switch self {
        case .create: "photo"
        case .depth: "square.3.layers.3d.down.right"
        case .upscale: "wand.and.rays"
        }
    }

    /// Depth and upscaling take an image instead of a prompt.
    var needsImage: Bool { self != .create }

    /// What the composer offers for an attached image. Restoration comes only with upscaling:
    /// the model was trained on 4× enlargements, and at the same size it redraws fine structure.
    static let imageWorkflows: [Workflow] = [.upscale, .depth]
}

/// How depth and upscaling run, as the query of `POST /v1/depth` and `/v1/upscale`; kept
/// between launches.
struct ProcessingOptions: Codable, Equatable, Sendable {
    /// The long side the depth model works at (`max_side`); the map comes back at the input's size.
    var depthMaxSide = 1024
    /// Reduce a large input to the restorer's size budget first (`budget`).
    var upscaleBudget = true
    /// Wavelet color correction against the input (`color_fix`).
    var colorFix = true

    static let depthSides = [512, 1024, 1536, 2048]
    static let depthSideRange = 16...2048  // `MAX_DEPTH_SIDE` in `iris_metal.server`

    func queryItems(for workflow: Workflow) -> [URLQueryItem] {
        switch workflow {
        case .create: []
        case .depth: [URLQueryItem(name: "max_side", value: String(depthMaxSide.clamped(to: Self.depthSideRange)))]
        case .upscale: [
            URLQueryItem(name: "budget", value: upscaleBudget ? "1" : "0"),
            URLQueryItem(name: "color_fix", value: colorFix ? "1" : "0"),
        ]
        }
    }

    private static let defaultsKey = "processingOptions.v1"

    static func load(from defaults: UserDefaults) -> ProcessingOptions {
        defaults.data(forKey: defaultsKey).flatMap { try? JSONDecoder().decode(Self.self, from: $0) } ?? ProcessingOptions()
    }

    func save(to defaults: UserDefaults) {
        defaults.set(try? JSONEncoder().encode(self), forKey: Self.defaultsKey)
    }
}

/// The size the engine's restorer makes of an image. Like `iris-metal serve` by default, it
/// first reduces an input larger than 512 pixels on the short side or 1024 on the long side
/// (upstream `fit_budget`), then enlarges it four times. Without the budget it enlarges the
/// input as it is, which the engine allows only up to `maxUnbudgetedPixels`.
enum Upscaling {
    static let factor = 4
    /// The widest input the engine accepts (`check_upscale_input`).
    static let maxAspect = 4
    /// `MAX_UNBUDGETED_UPSCALE_PIXELS` in `iris_metal.server`: 512 × 1024.
    static let maxUnbudgetedPixels = 512 * 1024

    /// The copy the restorer works on: the input, or a reduced copy of a large one.
    static func workingSize(for input: CGSize, budget: Bool = true) -> CGSize {
        guard budget else { return input }
        let (width, height) = (input.width, input.height)
        let scale = min(1, 512 / min(width, height), 1024 / max(width, height))
        guard scale < 1 else { return input }
        // Python's round(), as fit_budget uses
        func side(_ length: CGFloat) -> CGFloat { max(1, (length * scale).rounded(.toNearestOrEven)) }
        return CGSize(width: side(width), height: side(height))
    }

    static func output(for input: CGSize, budget: Bool = true) -> CGSize {
        let working = workingSize(for: input, budget: budget)
        return CGSize(width: working.width * CGFloat(factor), height: working.height * CGFloat(factor))
    }

    static func accepts(_ input: CGSize) -> Bool {
        min(input.width, input.height) > 0 && max(input.width, input.height) <= CGFloat(maxAspect) * min(input.width, input.height)
    }

    /// Why an image is not upscaled, or nil when it can be: the engine refuses a long, thin one
    /// and, without the budget, a large one; with the budget, one larger than the result would
    /// only come out smaller.
    static func refusal(for input: CGSize, budget: Bool = true) -> String? {
        guard accepts(input) else {
            return String(localized: "Too long and thin to upscale: the long side may be at most \(maxAspect) times the short side (this is \(input.pixelLabel)).")
        }
        if !budget {
            guard Int(input.width) * Int(input.height) <= maxUnbudgetedPixels else {
                return String(localized: "Too large to upscale without the size budget: at most \(maxUnbudgetedPixels.formatted()) pixels, such as 512 × 1024 (this is \(input.pixelLabel)). Turn on the automatic size budget.")
            }
            return nil
        }
        guard output(for: input).width > input.width else {
            return String(localized: "Already larger than an upscale (\(output(for: input).pixelLabel)): the restorer works on a copy reduced to \(workingSize(for: input).pixelLabel).")
        }
        return nil
    }
}

extension CGSize {
    /// "2048 × 1536"
    var pixelLabel: String { "\(Int(width)) × \(Int(height))" }
}

extension String {
    /// The caption as VoiceOver should say it: "896 by 1152 to 2048 by 2632, 43 sec".
    var spokenSizes: String {
        replacingOccurrences(of: " × ", with: String(localized: " by "))
            .replacingOccurrences(of: " → ", with: String(localized: " to "))
            .replacingOccurrences(of: " · ", with: ", ")
    }
}

struct ImageSize: Hashable, Identifiable, Codable, Sendable {
    let width: Int
    let height: Int

    var id: String { "\(width)x\(height)" }
    var label: String { "\(width) × \(height)" }
    var aspectRatio: Double { Double(width) / Double(height) }

    static let square = ImageSize(width: 1024, height: 1024)
    static let landscape16x9 = ImageSize(width: 1280, height: 720)
    static let portrait9x16 = ImageSize(width: 720, height: 1280)
    static let landscape: [ImageSize] = [
        (1088, 960), (1152, 896), (1280, 832), (1344, 768), (1472, 704),
        (1600, 640), (1664, 640), (1792, 576), (1856, 576), (2048, 512),
    ].map { ImageSize(width: $0.0, height: $0.1) }
    static let portrait = landscape.map { ImageSize(width: $0.height, height: $0.width) }

    /// A short ratio such as "3:2"; "≈" marks a common ratio within 5 %, and anything else
    /// is written as a decimal ("3.47:1") so a custom shape is never misnamed.
    var ratioLabel: String {
        let divisor = Self.gcd(width, height)
        let (w, h) = (width / divisor, height / divisor)
        if max(w, h) <= 16 { return "\(w):\(h)" }
        let wide = max(aspectRatio, 1 / aspectRatio)
        let nearest = Self.commonRatios.min { abs($0.value - wide) < abs($1.value - wide) }!
        if abs(nearest.value - wide) / wide <= 0.05 {
            return width >= height ? "≈\(nearest.w):\(nearest.h)" : "≈\(nearest.h):\(nearest.w)"
        }
        let decimal = wide.formatted(.number.precision(.fractionLength(0...2)).locale(Locale(identifier: "en_US_POSIX")))
        return width >= height ? "\(decimal):1" : "1:\(decimal)"
    }

    /// Megapixels as the engine counts them: 1 MP is 1024 × 1024, the shape Iris-3B was trained at.
    static let pixelsPerMegapixel = 1_048_576
    static let sizeMultiple = 16
    static let minSide = 256
    static let maxPixels = 2048 * 2048  // `MAX_PIXELS` in `iris_metal.server`
    static let ratioRange = 0.25...4.0
    static let megapixelRange = 0.25...4.0

    var megapixels: Double { Double(width * height) / Double(Self.pixelsPerMegapixel) }

    /// The same area turned a quarter: portrait becomes landscape.
    var swapped: ImageSize { ImageSize(width: height, height: width) }

    /// The size closest to `ratio` (width / height) and `megapixels` that the engine accepts:
    /// both sides multiples of 16 and at least 256, at most 2048 × 2048 pixels in all.
    static func fitting(ratio: Double, megapixels: Double) -> ImageSize {
        let ratio = ratio.isFinite ? ratio.clamped(to: ratioRange) : 1
        let pixels = (megapixels.isFinite ? megapixels.clamped(to: megapixelRange) : 1) * Double(pixelsPerMegapixel)
        var width = (pixels * ratio).squareRoot()
        var height = (pixels / ratio).squareRoot()
        // grow a sliver that is too thin, keeping the ratio
        let grow = max(1, Double(minSide) / min(width, height))
        width *= grow
        height *= grow
        func snap(_ side: Double) -> Int {
            max(minSide, Int((side / Double(sizeMultiple)).rounded()) * sizeMultiple)
        }
        var (w, h) = (snap(width), snap(height))
        while w * h > maxPixels {
            if w >= h { w -= sizeMultiple } else { h -= sizeMultiple }
        }
        return ImageSize(width: w, height: h)
    }

    /// `width` × `height` typed by hand, snapped to what the engine accepts.
    static func snapped(width: Int, height: Int) -> ImageSize {
        func snap(_ side: Int) -> Int {
            max(minSide, Int((Double(side) / Double(sizeMultiple)).rounded()) * sizeMultiple)
        }
        var (w, h) = (snap(width), snap(height))
        while w * h > maxPixels {
            if w >= h { w -= sizeMultiple } else { h -= sizeMultiple }
        }
        return ImageSize(width: w, height: h)
    }

    private static let commonRatios: [(w: Int, h: Int, value: Double)] = [
        (1, 1), (9, 8), (5, 4), (4, 3), (3, 2), (16, 10), (16, 9), (2, 1), (21, 9), (5, 2), (3, 1), (4, 1),
    ].map { ($0.0, $0.1, Double($0.0) / Double($0.1)) }

    private static func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }
}

/// Five step counts named by what they trade; the number stays one click away.
/// Draft (4 steps) shows only the composition; Standard is the app's default.
enum QualityPreset: Int, CaseIterable, Identifiable, Sendable {
    case draft = 4, fast = 10, standard = 20, high = 30, maximum = 50

    var id: Int { rawValue }
    var steps: Int { rawValue }

    var title: String {
        switch self {
        case .draft: String(localized: "Draft")
        case .fast: String(localized: "Fast")
        case .standard: String(localized: "Standard")
        case .high: String(localized: "High")
        case .maximum: String(localized: "Maximum")
        }
    }

    /// The preset for `steps`, or nil for a number typed in by hand.
    init?(steps: Int) { self.init(rawValue: steps) }

    /// The nearest preset, for placing the slider when a custom number is set.
    static func nearest(to steps: Int) -> QualityPreset {
        allCases.min { abs($0.steps - steps) < abs($1.steps - steps) }!
    }
}

/// How closely an image follows its prompt (classifier-free guidance), in words.
enum AdherencePreset: Int, CaseIterable, Identifiable, Sendable {
    case creative, loose, balanced, close, literal

    var id: Int { rawValue }

    var cfgScale: Double {
        switch self {
        case .creative: 1.5
        case .loose: 2
        case .balanced: 3  // the checkpoint's default
        case .close: 4
        case .literal: 5
        }
    }

    var title: String {
        switch self {
        case .creative: String(localized: "Creative")
        case .loose: String(localized: "Loose")
        case .balanced: String(localized: "Balanced")
        case .close: String(localized: "framing.close", defaultValue: "Close")
        case .literal: String(localized: "Literal")
        }
    }

    init?(cfgScale: Double) {
        guard let match = Self.allCases.first(where: { $0.cfgScale == cfgScale }) else { return nil }
        self = match
    }

    static func nearest(to cfgScale: Double) -> AdherencePreset {
        allCases.min { abs($0.cfgScale - cfgScale) < abs($1.cfgScale - cfgScale) }!
    }
}

/// Text-to-image settings for the next prompt; kept between launches.
struct GenerationSettings: Codable, Equatable, Sendable {
    static let stepRange = 1...500  // the API's limit
    static let guidanceRange = 1.0...10.0
    static let seedRange = 0...Int(Int32.max)
    /// What Iris-3B was evaluated at; the app starts faster and says so.
    static let evaluatedSteps = 100

    var size = ImageSize.square
    var steps = QualityPreset.standard.steps
    var cfgScale = AdherencePreset.balanced.cfgScale
    var seed = 0
    var randomizeSeed = true
    var negativePrompt = ""
    var model: GenerationModel = .original

    var quality: QualityPreset? { QualityPreset(steps: steps) }
    var adherence: AdherencePreset? { AdherencePreset(cfgScale: cfgScale) }

    /// "Standard", or "48 steps" for a number typed in by hand.
    var qualityTitle: String { quality?.title ?? String(localized: "\(steps) steps") }
    var adherenceTitle: String { adherence?.title ?? String(localized: "Guidance \(cfgScale.formatted(.number.precision(.fractionLength(0...2))))") }

    /// `count` requests for `prompt`: each with a new seed when randomizing, otherwise the
    /// seed and the ones after it, so a batch can be made again exactly.
    mutating func requests(for prompt: String, count: Int) -> [GenerationRequest] {
        let first = request(for: prompt)
        return (0..<max(count, 1)).map { offset in
            var request = first
            if offset > 0 {
                request.seed = randomizeSeed ? Int.random(in: Self.seedRange) : (first.seed + offset) % (Self.seedRange.upperBound + 1)
            }
            return request
        }
    }

    /// The request for `prompt`; draws a new seed first when asked to.
    mutating func request(for prompt: String) -> GenerationRequest {
        if randomizeSeed { seed = Int.random(in: Self.seedRange) }
        return GenerationRequest(
            prompt: prompt, width: size.width, height: size.height,
            steps: model == .turbo ? 4 : steps.clamped(to: Self.stepRange),
            cfgScale: model == .turbo ? 1 : cfgScale.clamped(to: Self.guidanceRange),
            seed: seed.clamped(to: Self.seedRange),
            negativePrompt: model == .turbo ? "" : negativePrompt,
            model: model
        )
    }

    /// Quality, adherence, seed and negative prompt back to their defaults; the size stays.
    mutating func restoreDefaults() {
        if model == .turbo {
            seed = 0
            randomizeSeed = true
        } else {
            self = GenerationSettings(size: size, model: model)
        }
    }

    /// Whether `restoreDefaults()` would change anything (a drawn seed does not count).
    var hasDefaultTuning: Bool {
        if model == .turbo { return randomizeSeed }
        var defaults = GenerationSettings(size: size, model: model)
        if randomizeSeed { defaults.seed = seed }
        return self == defaults
    }

    mutating func reuse(_ request: GenerationRequest) {
        size = ImageSize(width: request.width, height: request.height)
        model = request.model
        if model == .original {
            steps = request.steps
            cfgScale = request.cfgScale
            negativePrompt = request.negativePrompt
        }
        seed = request.seed
        randomizeSeed = false
    }

    // MARK: - Persistence

    private static let defaultsKey = "generationSettings.v2"
    /// Iris 0.2 saved its settings, including its 100-step default, here.
    private static let legacyKey = "generationSettings"

    private enum CodingKeys: String, CodingKey {
        case size, steps, cfgScale, seed, randomizeSeed, negativePrompt, model
    }

    init(size: ImageSize = .square, model: GenerationModel = .original) {
        self.size = size
        self.model = model
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        size = try values.decode(ImageSize.self, forKey: .size)
        steps = try values.decode(Int.self, forKey: .steps)
        cfgScale = try values.decode(Double.self, forKey: .cfgScale)
        seed = try values.decode(Int.self, forKey: .seed)
        randomizeSeed = try values.decode(Bool.self, forKey: .randomizeSeed)
        negativePrompt = try values.decode(String.self, forKey: .negativePrompt)
        model = try values.decodeIfPresent(GenerationModel.self, forKey: .model) ?? .original
    }

    static func load(from defaults: UserDefaults = .standard) -> GenerationSettings {
        if let data = defaults.data(forKey: defaultsKey) {
            return (try? JSONDecoder().decode(GenerationSettings.self, from: data)) ?? GenerationSettings()
        }
        // a brand-new install starts on Turbo: four steps, the quickest first image
        guard let data = defaults.data(forKey: legacyKey) else { return GenerationSettings(model: .turbo) }
        guard var legacy = try? JSONDecoder().decode(GenerationSettings.self, from: data) else { return GenerationSettings() }
        // the old default was always saved; only a deliberate choice of steps survives
        if legacy.steps == evaluatedSteps { legacy.steps = GenerationSettings().steps }
        return legacy
    }

    func save(to defaults: UserDefaults = .standard) {
        defaults.set(try? JSONEncoder().encode(self), forKey: Self.defaultsKey)
    }
}

extension Comparable {
    func clamped(to range: ClosedRange<Self>) -> Self {
        min(max(self, range.lowerBound), range.upperBound)
    }
}
