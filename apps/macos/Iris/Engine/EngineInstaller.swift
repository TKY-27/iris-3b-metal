import CryptoKit
import Foundation
import Observation

/// Installs the Python engine into an environment the app owns
/// (`~/Library/Application Support/Iris/Engine`), then connects to it. Uses `uv` when present,
/// otherwise Python 3.11 or later; installs the release wheel matching this app, checked against
/// the release's SHA256SUMS, or a development checkout the app was built from.
@MainActor
@Observable
final class EngineInstaller {
    enum Step: Int, CaseIterable, Identifiable {
        case findPython, fetch, createEnvironment, install, verify, connect

        var id: Int { rawValue }

        var title: String {
            switch self {
            case .findPython: String(localized: "Find Python")
            case .fetch: String(localized: "Download the engine")
            case .createEnvironment: String(localized: "Create a private environment")
            case .install: String(localized: "Install packages")
            case .verify: String(localized: "Check the installation")
            case .connect: String(localized: "Start the engine")
            }
        }
    }

    enum Phase: Equatable {
        case idle, running, finished
        case failed(String)
    }

    enum Toolchain: Equatable {
        case uv(URL)
        case python(URL)
    }

    private(set) var phase = Phase.idle
    private(set) var step: Step?
    private(set) var log: [String] = []
    /// Neither `uv` nor Python 3.11+ was found; the user has to install Python first.
    private(set) var needsPython = false

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var process: Process?

    var isRunning: Bool { phase == .running }

    static let pythonDownloadURL = URL(string: "https://www.python.org/downloads/macos/")!
    static let releasesURL = URL(string: "https://github.com/TKY-27/iris-3b-metal/releases")!

    func install(engine: EngineController, version: String = UpdateChecker.installedVersion) {
        guard !isRunning else { return }
        phase = .running
        needsPython = false
        log = []
        task = Task {
            do {
                try await run(engine: engine, version: version)
                phase = .finished
            } catch is CancellationError {
                phase = .idle
            } catch {
                phase = .failed((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)
            }
            step = nil
            process = nil
        }
    }

    func cancel() {
        task?.cancel()
        process?.terminate()
    }

    private func run(engine: EngineController, version: String) async throws {
        let home = NSHomeDirectory()
        step = .findPython
        guard let toolchain = await Self.findToolchain(home: home) else {
            needsPython = true
            throw InstallError.noPython
        }
        switch toolchain {
        case let .uv(url): append(String(localized: "Using uv at \(Self.tilde(url.path, home: home))"))
        case let .python(url): append(String(localized: "Using Python at \(Self.tilde(url.path, home: home))"))
        }

        step = .fetch
        let packages: [String]
        if let checkout = Self.localCheckout(of: Bundle.main.bundleURL) {
            append(String(localized: "Installing from the checkout at \(Self.tilde(checkout.path, home: home))"))
            packages = ["-e", checkout.path]
        } else {
            let files = try await fetchRelease(version: version)
            packages = ["-c", files.constraints.path, files.wheel.path]
        }
        try Task.checkCancellation()

        step = .createEnvironment
        let target = EngineController.managedEngine(home: home)
        if FileManager.default.fileExists(atPath: target.path) {
            // a venv cannot move, so a broken one is replaced; the Trash keeps it
            try FileManager.default.trashItem(at: target, resultingItemURL: nil)
            append(String(localized: "Moved the previous environment to the Trash."))
        }
        try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        let python = target.appending(path: "bin/python")
        switch toolchain {
        case let .uv(uv):
            try await execute(uv, ["venv", "--python", ">=3.11", target.path])
        case let .python(interpreter):
            try await execute(interpreter, ["-m", "venv", target.path])
        }

        step = .install
        switch toolchain {
        case let .uv(uv):
            try await execute(uv, ["pip", "install", "--python", python.path] + packages)
        case .python:
            try await execute(python, ["-m", "pip", "install", "--disable-pip-version-check"] + packages)
        }

        step = .verify
        let executable = target.appending(path: "bin/iris-metal")
        try await execute(executable, ["--help"], quiet: true)

        step = .connect
        await engine.use(executable)
    }

    // MARK: - Release files

    /// Downloads this version's wheel and constraints and checks both against SHA256SUMS.
    private func fetchRelease(version: String) async throws -> (wheel: URL, constraints: URL) {
        guard ReleaseVersion(version) != nil else { throw InstallError.noRelease(version) }
        let base = URL(string: "https://github.com/TKY-27/iris-3b-metal/releases/download/v\(version)/")!
        let names = Self.releaseFiles(version: version)
        let folder = FileManager.default.temporaryDirectory.appending(path: "IrisEngineInstall-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        append(String(localized: "Downloading Iris engine \(version) from GitHub Releases"))
        let sums = try await download(base.appending(path: "SHA256SUMS"), to: folder)
        let expected = Self.checksums(String(decoding: try Data(contentsOf: sums), as: UTF8.self))
        var urls: [URL] = []
        for name in [names.wheel, names.constraints] {
            let file = try await download(base.appending(path: name), to: folder)
            let digest = SHA256.hash(data: try Data(contentsOf: file)).map { String(format: "%02x", $0) }.joined()
            guard expected[name] == digest else { throw InstallError.checksum(name) }
            append(String(localized: "\(name): checksum OK"))
            urls.append(file)
        }
        return (urls[0], urls[1])
    }

    private func download(_ url: URL, to folder: URL) async throws -> URL {
        let (temporary, response) = try await URLSession.shared.download(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw InstallError.noRelease(url.lastPathComponent)
        }
        let destination = folder.appending(path: url.lastPathComponent)
        try FileManager.default.moveItem(at: temporary, to: destination)
        return destination
    }

    nonisolated static func releaseFiles(version: String) -> (wheel: String, constraints: String) {
        ("iris_3b_metal-\(version)-py3-none-any.whl", "iris-engine-\(version)-constraints.txt")
    }

    /// `shasum -a 256` output: "<hex>  <name>" per line.
    nonisolated static func checksums(_ text: String) -> [String: String] {
        var sums: [String: String] = [:]
        for line in text.split(whereSeparator: \.isNewline) {
            let parts = line.split(maxSplits: 1, whereSeparator: \.isWhitespace)
            guard parts.count == 2, parts[0].count == 64 else { continue }
            let name = parts[1].trimmingCharacters(in: .whitespaces).trimmingPrefix("*")
            sums[String(name)] = parts[0].lowercased()
        }
        return sums
    }

    // MARK: - Toolchain

    nonisolated static func uvCandidates(home: String) -> [String] {
        ["/opt/homebrew/bin/uv", "\(home)/.local/bin/uv", "\(home)/.cargo/bin/uv", "/usr/local/bin/uv"]
    }

    /// Python interpreters worth asking for their version, newest names first.
    nonisolated static func pythonCandidates(fileManager: FileManager = .default) -> [String] {
        let minors = (11...20).reversed().map { "python3.\($0)" }
        let frameworks = "/Library/Frameworks/Python.framework/Versions"
        let installed = ((try? fileManager.contentsOfDirectory(atPath: frameworks)) ?? [])
            .filter { $0.hasPrefix("3.") }
            .sorted { $0.compare($1, options: .numeric) == .orderedDescending }
            .map { "\(frameworks)/\($0)/bin/python3" }
        var candidates = minors.map { "/opt/homebrew/bin/\($0)" } + ["/opt/homebrew/bin/python3"] + installed
            + minors.map { "/usr/local/bin/\($0)" } + ["/usr/local/bin/python3"]
        // /usr/bin/python3 asks to install the developer tools when they are missing
        if fileManager.fileExists(atPath: "/Library/Developer/CommandLineTools/usr/bin/python3") {
            candidates.append("/usr/bin/python3")
        }
        return candidates
    }

    /// "3.12" → (3, 12)
    nonisolated static func pythonVersion(_ text: String) -> (major: Int, minor: Int)? {
        let parts = text.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: ".")
        guard parts.count >= 2, let major = Int(parts[0]), let minor = Int(parts[1]) else { return nil }
        return (major, minor)
    }

    static func findToolchain(home: String) async -> Toolchain? {
        let fileManager = FileManager.default
        if let uv = uvCandidates(home: home).first(where: fileManager.isExecutableFile) {
            return .uv(URL(fileURLWithPath: uv))
        }
        for path in pythonCandidates() where fileManager.isExecutableFile(atPath: path) {
            let output = try? await Self.output(of: URL(fileURLWithPath: path), ["-c", "import sys; print('%d.%d' % sys.version_info[:2])"])
            if let version = output.flatMap(pythonVersion), version.major == 3, version.minor >= 11 {
                return .python(URL(fileURLWithPath: path))
            }
        }
        return nil
    }

    /// The source checkout this app was built in, if any: a folder above the app with the
    /// engine's `pyproject.toml`.
    nonisolated static func localCheckout(of bundle: URL) -> URL? {
        var folder = bundle.deletingLastPathComponent()
        while folder.pathComponents.count > 1 {
            let project = folder.appending(path: "pyproject.toml")
            if let text = try? String(contentsOf: project, encoding: .utf8), text.contains(#"name = "iris-3b-metal""#) {
                return folder
            }
            folder = folder.deletingLastPathComponent()
        }
        return nil
    }

    // MARK: - Processes

    private static func output(of executable: URL, _ arguments: [String]) async throws -> String {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        let status: Int32 = try await withCheckedThrowingContinuation { continuation in
            process.terminationHandler = { continuation.resume(returning: $0.terminationStatus) }
            do { try process.run() } catch { continuation.resume(throwing: error) }
        }
        guard status == 0 else { throw InstallError.command(executable.lastPathComponent, status) }
        return String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    }

    /// Runs a step, streaming its output into the log.
    private func execute(_ executable: URL, _ arguments: [String], quiet: Bool = false) async throws {
        try Task.checkCancellation()
        let home = NSHomeDirectory()
        append("$ " + ([executable.path] + arguments).map { Self.tilde($0, home: home) }.joined(separator: " "))
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = [executable.deletingLastPathComponent().path, "/usr/bin", "/bin", "/usr/sbin", "/sbin"].joined(separator: ":")
        environment["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        process.environment = environment
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        if quiet {
            process.standardOutput = FileHandle.nullDevice
        } else {
            pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let data = handle.availableData
                guard !data.isEmpty else {
                    handle.readabilityHandler = nil
                    return
                }
                let text = String(decoding: data, as: UTF8.self)
                Task { @MainActor in self?.append(text) }
            }
        }
        self.process = process
        let status: Int32 = try await withCheckedThrowingContinuation { continuation in
            process.terminationHandler = { continuation.resume(returning: $0.terminationStatus) }
            do { try process.run() } catch { continuation.resume(throwing: error) }
        }
        self.process = nil
        try Task.checkCancellation()
        guard status == 0 else { throw InstallError.command(executable.lastPathComponent, status) }
    }

    private func append(_ text: String) {
        let home = NSHomeDirectory()
        let lines = text.components(separatedBy: "\n").compactMap {
            $0.components(separatedBy: "\r").last { !$0.isEmpty }.map { Self.tilde($0, home: home) }
        }
        log = Array((log + lines).suffix(200))
    }

    /// Paths with the home folder written as `~`, so logs and prompts do not carry the user name.
    nonisolated static func tilde(_ text: String, home: String) -> String {
        home.count > 1 ? text.replacingOccurrences(of: home, with: "~") : text
    }

    enum InstallError: LocalizedError {
        case noPython
        case noRelease(String)
        case checksum(String)
        case command(String, Int32)

        var errorDescription: String? {
            switch self {
            case .noPython:
                String(localized: "Python 3.11 or later is needed. Install Python from python.org, then try again.")
            case let .noRelease(name):
                String(localized: "Could not download \(name) from GitHub Releases.")
            case let .checksum(name):
                String(localized: "\(name) does not match the release checksum; nothing was installed.")
            case let .command(name, status):
                String(localized: "\(name) stopped with exit code \(Int(status)). See the log for details.")
            }
        }
    }
}
