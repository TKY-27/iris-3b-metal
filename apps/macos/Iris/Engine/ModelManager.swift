import Foundation
import Observation

/// One downloadable set of weights, as `GET /v1/models` reports it. Every field but the id is
/// optional so newer or older engines decode.
struct ModelInfo: Decodable, Identifiable, Equatable, Sendable {
    let id: String
    var title: String?
    /// "installed", "partial", "missing" or "downloading"
    var state: String?
    /// Installed with everything it requires.
    var ready: Bool?
    var installedBytes: Int64?
    var expectedBytes: Int64?
    var requires: [String]?
    var repo: String?
    var revision: String?
    var url: URL?

    enum CodingKeys: String, CodingKey {
        case id, title, state, ready, requires, repo, revision, url
        case installedBytes = "installed_bytes"
        case expectedBytes = "expected_bytes"
    }

    var isInstalled: Bool { ready ?? (state == "installed") }

    /// Bytes still to download for this model alone.
    var missingBytes: Int64 {
        guard !isInstalled, let expectedBytes else { return 0 }
        return max(0, expectedBytes - (installedBytes ?? 0))
    }

    var displayTitle: String { title ?? id }
}

struct ModelCatalog: Decodable, Equatable, Sendable {
    var freeBytes: Int64?
    var cacheDir: String?
    var models: [ModelInfo]

    enum CodingKeys: String, CodingKey {
        case models
        case freeBytes = "free_bytes"
        case cacheDir = "cache_dir"
    }

    func model(_ id: String) -> ModelInfo? { models.first { $0.id == id } }

    /// The model and what it requires that is not yet installed.
    func missing(for id: String) -> [ModelInfo] {
        guard let model = model(id) else { return [] }
        let needed = [model] + (model.requires ?? []).compactMap(self.model)
        return needed.filter { !$0.isInstalled }
    }

    /// Bytes to download before `id` runs without waiting.
    func bytesToDownload(for id: String) -> Int64 {
        missing(for: id).reduce(0) { $0 + $1.missingBytes }
    }
}

extension GenerationModel {
    /// The id `GET /v1/models` uses for this checkpoint.
    var catalogID: String { rawValue }
}

/// Model readiness and in-app downloads through the engine. Engines before the model hub
/// answer 404; then the Hugging Face cache on disk is shown instead.
@MainActor
@Observable
final class ModelManager {
    struct Download: Equatable {
        let job: String
        let models: [String]
        var modelID: String?
        var bytesDone: Int64 = 0
        var bytesTotal: Int64 = 0

        var fraction: Double? { bytesTotal > 0 ? min(1, Double(bytesDone) / Double(bytesTotal)) : nil }
    }

    private(set) var catalog: ModelCatalog?
    /// The engine has no `/v1/models`; Settings lists the Hugging Face cache on disk instead.
    private(set) var isLegacy = false
    private(set) var download: Download?
    /// Why the last download did not finish; nil after success or a new start.
    var problem: String?

    @ObservationIgnored private var downloadTask: Task<Void, Never>?
    /// The download request is on its way and `download` is not set yet; a second click must not start another.
    @ObservationIgnored private var isStartingDownload = false

    func info(_ model: GenerationModel) -> ModelInfo? { catalog?.model(model.catalogID) }

    /// Nil when readiness is unknown (older engine, or not yet asked).
    func isReady(_ model: GenerationModel) -> Bool? {
        guard let catalog, catalog.model(model.catalogID) != nil else { return nil }
        return catalog.missing(for: model.catalogID).isEmpty
    }

    func isDownloading(_ model: GenerationModel) -> Bool {
        download.map { $0.models.contains(model.catalogID) } ?? false
    }

    /// The model's files in the Hugging Face cache: its pinned snapshot when present, otherwise
    /// the repository folder; nil when neither is on disk.
    nonisolated static func folder(
        for model: ModelInfo, cacheDir: String?, home: String = NSHomeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment, fileManager: FileManager = .default
    ) -> URL? {
        guard let repo = model.repo else { return nil }
        let hub = cacheDir.map { URL(fileURLWithPath: NSString(string: $0).expandingTildeInPath, isDirectory: true) }
            ?? ModelCache.hubCache(environment: environment.merging(["HOME": home]) { old, _ in old })
        let repository = hub.appending(path: "models--" + repo.replacingOccurrences(of: "/", with: "--"), directoryHint: .isDirectory)
        let snapshot = model.revision.map { repository.appending(path: "snapshots/\($0)", directoryHint: .isDirectory) }
        return [snapshot, repository].compactMap { $0 }.first { fileManager.fileExists(atPath: $0.path) }
    }

    func refresh(client: EngineClient) async {
        do {
            catalog = try await client.models()
            isLegacy = false
        } catch let EngineError.rejected(status, _) where status == 404 {
            catalog = nil
            isLegacy = true
        } catch {
            // the engine is gone or busy; keep what was known
        }
    }

    /// Downloads `models` and what they need, then refreshes readiness.
    func startDownload(_ models: [String], client: EngineClient) {
        guard download == nil, !isStartingDownload else { return }
        isStartingDownload = true
        problem = nil
        downloadTask = Task { await run(models, client: client) }
    }

    func cancelDownload(client: EngineClient) {
        guard let job = download?.job else { return }
        downloadTask?.cancel()
        download = nil
        Task { try? await client.cancel(job) }
    }

    private func run(_ models: [String], client: EngineClient) async {
        let job: String
        do {
            defer { isStartingDownload = false }
            job = try await client.download(models)
        } catch {
            problem = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            return
        }
        guard !Task.isCancelled else { return }
        download = Download(job: job, models: models)
        var revision: Int?
        while !Task.isCancelled {
            let status: JobStatus
            do {
                status = try await client.status(of: job, after: revision, wait: revision == nil ? nil : 2)
            } catch is CancellationError {
                return
            } catch {
                problem = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                break
            }
            guard !Task.isCancelled, var progress = download, progress.job == job else { return }
            revision = status.revision
            progress.modelID = status.modelID ?? progress.modelID
            progress.bytesDone = status.bytesDone ?? progress.bytesDone
            progress.bytesTotal = status.bytesTotal ?? progress.bytesTotal
            download = progress
            if status.status == .queued || status.status == .running {
                // engines without revisions answer at once; pace them
                if status.revision == nil { try? await Task.sleep(for: .milliseconds(500)) }
                continue
            }
            if status.status == .failed { problem = status.error ?? String(localized: "The download did not finish.") }
            break
        }
        guard !Task.isCancelled, download?.job == job else { return }
        download = nil
        await refresh(client: client)
    }
}
