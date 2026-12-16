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
            } catch let error as URLError where error.code == .cancelled {
                phase = .idle  // URLSession reports a cancelled download this way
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
        let downloads = FileManager.default.temporaryDirectory.appending(path: "IrisEngineInstall-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: downloads) }
        let packages: [String]
        if let checkout = Self.localCheckout(of: Bundle.main.bundleURL) {
            append(String(localized: "Installing from the checkout at \(Self.tilde(checkout.path, home: home))"))
            packages = ["-e", checkout.path]
        } else {
            let files = try await fetchRelease(version: version, into: downloads)
            packages = ["-c", files.constraints.path, files.wheel.path]
        }
        try Task.checkCancellation()

        // Build beside the working environment and swap only after the new one passes its check,
        // so a failed or cancelled install never costs a working engine.
        step = .createEnvironment
        let target = EngineController.managedEngine(home: home)
        let staging = Self.stagingFolder(for: target)
        try? FileManager.default.removeItem(at: staging)  // left by an interrupted install
        try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        var swapped = false
        defer { if !swapped { try? FileManager.default.removeItem(at: staging) } }
        let python = staging.appending(path: "bin/python")
        switch toolchain {
        case let .uv(uv):
            // 3.15 and later often lack PyTorch wheels; stay on the tested minors
            try await execute(uv, ["venv", "--python", ">=3.12,<3.15", staging.path])
        case let .python(interpreter):
            try await execute(interpreter, ["-m", "venv", staging.path])
        }

        step = .install
        switch toolchain {
        case let .uv(uv):
            try await execute(uv, ["pip", "install", "--python", python.path] + packages)
        case .python:
            try await execute(python, ["-m", "pip", "install", "--disable-pip-version-check"] + packages)
        }

        step = .verify
        try await execute(staging.appending(path: "bin/iris-metal"), ["--help"], quiet: true)
        try Task.checkCancellation()
        let replacing = FileManager.default.fileExists(atPath: target.path)
        let trashed = try Self.swap(staging, into: target)
        swapped = true
        let executable = target.appending(path: "bin/iris-metal")
        do {
            try await execute(executable, ["--help"], quiet: true)
        } catch {
            // the relocated environment does not run (or the user cancelled): bring the old one back
            Self.restore(trashed, into: target)
            throw error
        }
        if replacing {
            append(String(localized: "Moved the previous environment to the Trash."))
        }

        step = .connect
        await engine.use(executable)
    }

    /// Where a new environment is built before it replaces `target`.
    nonisolated static func stagingFolder(for target: URL) -> URL {
        target.deletingLastPathComponent().appending(path: target.lastPathComponent + ".installing", directoryHint: .isDirectory)
    }

    /// Moves a verified environment from `staging` to `target`, sending the old one to the Trash,
    /// and points its scripts at the new place. Returns where the old environment went, so a caller
    /// whose later check fails can `restore` it.
    @discardableResult
    nonisolated static func swap(_ staging: URL, into target: URL, fileManager: FileManager = .default) throws -> URL? {
        var trashed: NSURL?
        if fileManager.fileExists(atPath: target.path) {
            try fileManager.trashItem(at: target, resultingItemURL: &trashed)
        }
        do {
            try fileManager.moveItem(at: staging, to: target)
            try relocate(target, from: staging, fileManager: fileManager)
        } catch {
            restore(trashed as URL?, into: target, fileManager: fileManager)
            throw error
        }
        return trashed as URL?
    }

    /// Removes a broken `target` and puts the environment `swap` trashed back in its place.
    nonisolated static func restore(_ trashed: URL?, into target: URL, fileManager: FileManager = .default) {
        guard let trashed else {
            try? fileManager.removeItem(at: target)
            return
        }
        guard fileManager.fileExists(atPath: trashed.path) else { return }  // emptied Trash: keep what is there
        try? fileManager.removeItem(at: target)
        try? fileManager.moveItem(at: trashed, to: target)
    }

    /// Rewrites the paths a venv records for itself after it moved from `old` to `new`: the
    /// interpreter line of each console script (`#!...` or, when the path has a space, pip's and
    /// uv's `/bin/sh` wrapper `'''exec' "..."`), the activate scripts and `pyvenv.cfg`. Tools may
    /// record either the path as given or its real path (`/var` is `/private/var`); both are fixed.
    nonisolated static func relocate(_ new: URL, from old: URL, fileManager: FileManager = .default) throws {
        let parent = realPath(new.deletingLastPathComponent())
        let replacements = [
            (parent + "/" + old.lastPathComponent, parent + "/" + new.lastPathComponent),
            (old.path, new.path),
        ].filter { $0.0 != $0.1 }.sorted { $0.0.count > $1.0.count }  // longest first: one may contain the other
        let bin = new.appending(path: "bin")
        let config = new.appending(path: "pyvenv.cfg")
        var files = try fileManager.contentsOfDirectory(at: bin, includingPropertiesForKeys: [.isSymbolicLinkKey, .isRegularFileKey])
        if fileManager.fileExists(atPath: config.path) { files.append(config) }
        for file in files {
            let values = try file.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey])
            guard values.isSymbolicLink != true, values.isRegularFile == true else { continue }
            guard let text = String(data: try Data(contentsOf: file), encoding: .utf8) else { continue }  // binaries
            let relocated = replacements.reduce(text) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
            guard relocated != text else { continue }
            let attributes = try fileManager.attributesOfItem(atPath: file.path)
            try Data(relocated.utf8).write(to: file, options: .atomic)
            if let permissions = attributes[.posixPermissions] {
                try fileManager.setAttributes([.posixPermissions: permissions], ofItemAtPath: file.path)
            }
        }
    }

    /// The path with every symlink resolved, as Python and uv record it. Foundation's
    /// `resolvingSymlinksInPath` strips `/private` again, so it cannot be used here.
    nonisolated static func realPath(_ url: URL) -> String {
        guard let resolved = realpath(url.path, nil) else { return url.path }
        defer { free(resolved) }
        return String(cString: resolved)
    }

    // MARK: - Release files

    /// Downloads this version's wheel and constraints and checks both against SHA256SUMS.
    private func fetchRelease(version: String, into folder: URL) async throws -> (wheel: URL, constraints: URL) {
        guard ReleaseVersion(version) != nil else { throw InstallError.noRelease(version) }
        let base = URL(string: "https://github.com/TKY-27/iris-3b-metal/releases/download/v\(version)/")!
        let names = Self.releaseFiles(version: version)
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

    /// Python interpreters worth asking for their version: the tested minors newest first, then
    /// later ones, which often lack PyTorch wheels when they are new.
    nonisolated static func pythonCandidates(fileManager: FileManager = .default) -> [String] {
        let minors = (Array(testedPythonMinors.reversed()) + (testedPythonMinors.upperBound + 1...20).reversed()).map { "python3.\($0)" }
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

    nonisolated static let testedPythonMinors = 11...14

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
        // A tested Python wins over a newer one found earlier (an unversioned `python3` may be 3.15).
        var newer: URL?
        for path in pythonCandidates() where fileManager.isExecutableFile(atPath: path) {
            let output = try? await Self.output(of: URL(fileURLWithPath: path), ["-c", "import sys; print('%d.%d' % sys.version_info[:2])"])
            guard let version = output.flatMap(pythonVersion), version.major == 3, version.minor >= testedPythonMinors.lowerBound else { continue }
            let url = URL(fileURLWithPath: path)
            if testedPythonMinors.contains(version.minor) { return .python(url) }
            if newer == nil { newer = url }
        }
        return newer.map(Toolchain.python)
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
