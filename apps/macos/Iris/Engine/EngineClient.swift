import Foundation

enum GenerationModel: String, Codable, CaseIterable, Identifiable, Sendable {
    case original, turbo

    var id: Self { self }
    var title: String { self == .turbo ? String(localized: "Turbo") : String(localized: "Original") }
    var fullTitle: String { self == .turbo ? "Iris-3B Turbo" : "Iris-3B Original" }
}

/// Parameters of one text-to-image request, as `iris-metal serve` accepts them.
struct GenerationRequest: Codable, Hashable, Sendable {
    var prompt: String
    var width: Int
    var height: Int
    var steps: Int
    var cfgScale: Double
    var seed: Int
    var negativePrompt: String
    var model: GenerationModel = .original

    enum CodingKeys: String, CodingKey {
        case prompt, width, height, steps, seed, model
        case cfgScale = "cfg_scale"
        case negativePrompt = "negative_prompt"
    }

    init(prompt: String, width: Int, height: Int, steps: Int, cfgScale: Double, seed: Int,
         negativePrompt: String, model: GenerationModel = .original) {
        self.prompt = prompt
        self.width = width
        self.height = height
        self.steps = steps
        self.cfgScale = cfgScale
        self.seed = seed
        self.negativePrompt = negativePrompt
        self.model = model
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        prompt = try values.decode(String.self, forKey: .prompt)
        width = try values.decode(Int.self, forKey: .width)
        height = try values.decode(Int.self, forKey: .height)
        steps = try values.decode(Int.self, forKey: .steps)
        cfgScale = try values.decode(Double.self, forKey: .cfgScale)
        seed = try values.decode(Int.self, forKey: .seed)
        negativePrompt = try values.decode(String.self, forKey: .negativePrompt)
        model = try values.decodeIfPresent(GenerationModel.self, forKey: .model) ?? .original
    }

    /// Saved history keeps canonical values; Turbo's API does not accept adjustable tuning.
    func submissionData() throws -> Data {
        let encoded = try JSONEncoder().encode(self)
        guard model == .turbo else { return encoded }
        var fields = try JSONSerialization.jsonObject(with: encoded) as! [String: Any]
        for key in ["steps", "cfg_scale", "negative_prompt"] { fields.removeValue(forKey: key) }
        return try JSONSerialization.data(withJSONObject: fields)
    }
}

struct JobStatus: Decodable, Sendable {
    enum State: String, Decodable, Sendable {
        case queued, running, done, failed, cancelled
    }

    let id: String
    let status: State
    let step: Int
    let steps: Int
    let seconds: Double?
    let error: String?
    var metadata: GenerationMetadata? = nil
    /// Older engines omit this change counter.
    var revision: Int? = nil
    /// Model downloads only: "downloading", the model being fetched and its bytes so far.
    var phase: String? = nil
    var modelID: String? = nil
    var bytesDone: Int64? = nil
    var bytesTotal: Int64? = nil

    enum CodingKeys: String, CodingKey {
        case id, status, step, steps, seconds, error, metadata, revision, phase
        case modelID = "model_id"
        case bytesDone = "bytes_done"
        case bytesTotal = "bytes_total"
    }
}

/// Checkpoint provenance accompanying saved generation settings.
struct GenerationMetadata: Codable, Hashable, Sendable {
    let sampler: String?
    let precision: String?
    let noise: String?
    let hfRevision: String?
    let upstreamRevision: String?
    let configSHA256: String?
    let distillSHA256: String?
    let checkpointSHA256: String?
    let attentionDtype: String?
    let sigmas: [Double]?

    enum CodingKeys: String, CodingKey {
        case sampler, precision, noise, sigmas
        case hfRevision = "hf_revision"
        case upstreamRevision = "upstream_revision"
        case configSHA256 = "config_sha256"
        case distillSHA256 = "distill_sha256"
        case checkpointSHA256 = "checkpoint_sha256"
        case attentionDtype = "attention_dtype"
    }

    var precisionLabel: String? {
        switch precision {
        case "bf16-linear-fp32-parameter-bf16-autocast": "BF16 / FP32"
        case "mixed-fp16-bf16-fp32": "FP16 / BF16 / FP32"
        default: precision
        }
    }
}

struct EngineHealth: Decodable, Sendable {
    /// "text-to-image", "depth", "restoration" or nil
    let resident: String?
    let queued: Int
    let engineVersion: String?
    let apiVersion: Int?
    var supportedModels: [String]? = nil
    var loadedModel: String? = nil
    /// Longest status wait; nil on older engines.
    var maxJobWaitSeconds: Double? = nil
    /// `POST /v1/unload` releases the resident model; nil on engines before it.
    var supportsUnload: Bool? = nil

    static let instructionsURL = URL(string: "https://github.com/TKY-27/iris-3b-metal#get-started")!

    enum CodingKeys: String, CodingKey {
        case resident, queued
        case engineVersion = "engine_version"
        case apiVersion = "api_version"
        case supportedModels = "supported_models"
        case loadedModel = "loaded_model"
        case maxJobWaitSeconds = "max_job_wait_seconds"
        case supportsUnload = "supports_unload"
    }

    func supports(_ model: GenerationModel) -> Bool {
        model == .original || supportedModels?.contains(model.rawValue) == true
    }

    var compatibilityIssue: String? {
        if let apiVersion, apiVersion != 1 {
            return String(localized: "This engine uses API \(apiVersion); Iris requires API 1. See Engine update instructions in Settings.")
        }
        if let engineVersion {
            let version = EngineVersion(engineVersion)
            // a source install ("0+unknown") is accepted only when it speaks API 1
            guard version?.isSupported == true || (version?.isDevelopmentBuild == true && apiVersion == 1) else {
                return String(localized: "Engine \(engineVersion) is not supported by this app. Use iris-metal 0.3.x, 0.5.x, 0.6.x, 0.7.x or 1.x; see Settings.")
            }
        }
        return nil
    }

    var compatibilityNotice: String? {
        compatibilityIssue ?? ((engineVersion == nil || apiVersion == nil)
            ? String(localized: "This legacy engine does not report its version. Compatibility cannot be fully verified.") : nil)
    }
}

/// An engine version as Python packaging writes it: "0.7.0", "1.0.0rc1", "1.1.dev3+g12ab", or
/// "0+unknown" from a checkout without tags. Lenient on purpose; app updates compare strict
/// `ReleaseVersion`s instead.
struct EngineVersion: Equatable, Sendable {
    let major: Int
    /// Nil for a bare major such as "0+unknown".
    let minor: Int?

    init?(_ text: String) {
        guard let match = text.wholeMatch(of: /v?(\d+)(?:\.(\d+))?(?:\.\d+)*(?:[-_.+!]?[0-9A-Za-z][0-9A-Za-z.+_-]*)?/),
              let major = Int(match.output.1) else { return nil }
        self.major = major
        minor = match.output.2.flatMap { Int($0) }
    }

    /// The API 1 releases this app was tested with.
    var isSupported: Bool {
        major == 1 || (major == 0 && [3, 5, 6, 7].contains(minor))
    }

    /// A source install without a release number.
    var isDevelopmentBuild: Bool { major == 0 && minor == nil }
}

enum EngineError: LocalizedError {
    case unreachable
    case rejected(status: Int, message: String)

    var diagnosticDescription: String {
        switch self {
        case .unreachable: "The engine is not running."
        case let .rejected(status, message):
            status == 429 ? "The engine is busy; try again when the current image finishes." : message
        }
    }

    var errorDescription: String? {
        switch self {
        case .unreachable:
            String(localized: "The engine is not running.")
        case let .rejected(status, message):
            status == 429 ? String(localized: "The engine is busy; try again when the current image finishes.") : message
        }
    }
}

/// Thin async client for the local HTTP API in `src/iris_metal/server.py`.
struct EngineClient: Sendable {
    let baseURL: URL

    init(port: Int) {
        baseURL = URL(string: "http://127.0.0.1:\(port)/v1/")!
    }

    func health() async throws -> EngineHealth {
        try await decode(get("health"))
    }

    func submit(_ request: GenerationRequest) async throws -> String {
        try await post("images", body: request.submissionData(), type: "application/json")
    }

    /// Depth or upscaling of an image, sent as PNG.
    func submit(_ workflow: Workflow, png: Data, options: ProcessingOptions = ProcessingOptions()) async throws -> String {
        try await post(workflow == .depth ? "depth" : "upscale", query: options.queryItems(for: workflow), body: png)
    }

    /// Releases the resident model's memory; only when health reports `supports_unload`.
    func unload() async throws {
        var request = URLRequest(url: baseURL.appending(path: "unload"))
        request.httpMethod = "POST"
        _ = try await send(request)
    }

    /// Waits `wait` seconds for a newer revision.
    func status(of job: String, after revision: Int? = nil, wait: Double? = nil) async throws -> JobStatus {
        var url = baseURL.appending(path: "jobs/\(job)")
        if let revision, let wait {
            url.append(queryItems: [URLQueryItem(name: "after", value: String(revision)), URLQueryItem(name: "wait", value: String(wait))])
        }
        return try await decode(send(URLRequest(url: url)))
    }

    /// What the engine has downloaded and could download; 404 on engines before the model hub.
    func models() async throws -> ModelCatalog {
        try await decode(get("models"))
    }

    /// Starts downloading `models` (with what they need) and returns the job id.
    func download(_ models: [String]) async throws -> String {
        struct Body: Encodable {
            let models: [String]
            let include_dependencies = true
        }
        return try await post("models/download", body: JSONEncoder().encode(Body(models: models)), type: "application/json")
    }

    func image(of job: String) async throws -> Data {
        try await get("jobs/\(job)/image")
    }

    func cancel(_ job: String) async throws {
        var request = URLRequest(url: baseURL.appending(path: "jobs/\(job)"))
        request.httpMethod = "DELETE"
        _ = try await send(request)
    }

    /// Submits a job and returns its id.
    private func post(_ path: String, query: [URLQueryItem] = [], body: Data, type: String? = nil) async throws -> String {
        var url = baseURL.appending(path: path)
        if !query.isEmpty { url.append(queryItems: query) }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue(type, forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        struct Submitted: Decodable { let id: String }
        let submitted: Submitted = try await decode(send(request))
        return submitted.id
    }

    private func get(_ path: String) async throws -> Data {
        try await send(URLRequest(url: baseURL.appending(path: path)))
    }

    private func send(_ request: URLRequest) async throws -> Data {
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await URLSession.shared.data(for: request)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch {
            throw EngineError.unreachable
        }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            struct Failure: Decodable { let error: String }
            let message = (try? JSONDecoder().decode(Failure.self, from: data))?.error ?? "HTTP \(status)"
            throw EngineError.rejected(status: status, message: message)
        }
        return data
    }

    private func decode<T: Decodable>(_ data: Data) throws -> T {
        try JSONDecoder().decode(T.self, from: data)
    }
}
