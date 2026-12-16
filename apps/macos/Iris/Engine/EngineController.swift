import Darwin
import Foundation
import Observation

/// Owns the connection to `iris-metal serve`: attaches to a running server or
/// launches one, and reports what it is doing in user terms.
@MainActor
@Observable
final class EngineController {
    enum State: Equatable {
        case stopped
        case starting
        case ready
        case failed(String)
    }

    private(set) var health: EngineHealth?
    private let healthCheck: (@Sendable (Int) async throws -> EngineHealth)?

    private(set) var state: State = .stopped
    /// The last lines the engine printed, for diagnosing a slow or failed start.
    private(set) var logTail: [String] = []

    var client: EngineClient { EngineClient(port: activePort ?? port) }

    nonisolated static let portRange = 1024...65535

    private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard, healthCheck: (@Sendable (Int) async throws -> EngineHealth)? = nil) {
        self.defaults = defaults
        self.healthCheck = healthCheck
    }

    var port: Int {
        get {
            let stored = defaults.object(forKey: "enginePort")
            // a `-enginePort 8790` launch argument arrives as a string
            let port = stored as? Int ?? (stored as? String).flatMap { Int($0) } ?? 8765
            return port.clamped(to: Self.portRange)
        }
        set {
            defaults.set(newValue.clamped(to: Self.portRange), forKey: "enginePort")
            activePort = nil
        }
    }

    /// An explicit path to the `iris-metal` executable; empty means search the usual places.
    var executablePath: String {
        get { defaults.string(forKey: "enginePath") ?? "" }
        set {
            defaults.set(newValue, forKey: "enginePath")
            crashedExecutablePath = nil
        }
    }

    private var process: Process?
    private(set) var activePort: Int?
    private var launchedExecutablePath: String?
    private var crashedExecutablePath: String?
    private var connectionID: UUID?
    private var stopping = false
    private(set) var isRestarting = false
    /// The engine Iris launched was stopped to free memory and starts again with the next request.
    private(set) var stoppedToSaveMemory = false

    /// The virtual environment the in-app installer creates.
    nonisolated static func managedEngine(home: String = NSHomeDirectory()) -> URL {
        URL(fileURLWithPath: home).appending(path: "Library/Application Support/Iris/Engine", directoryHint: .isDirectory)
    }

    /// Where `iris-metal` is looked for when no location is set, best first: the app's own
    /// environment, release environments newest first (`~/.local/share/iris-engine-0.6.1`),
    /// package managers, then development checkouts.
    nonisolated static func candidatePaths(home: String = NSHomeDirectory(), fileManager: FileManager = .default) -> [String] {
        func children(of directory: String) -> [String] {
            ((try? fileManager.contentsOfDirectory(atPath: directory)) ?? []).sorted()
        }
        let share = home + "/.local/share"
        let releases = children(of: share).filter { $0.hasPrefix("iris-engine") }
            .sorted { a, b in
                // newest version first; unversioned folders after every versioned one
                let prefix = "iris-engine-".count
                switch (ReleaseVersion(String(a.dropFirst(prefix))), ReleaseVersion(String(b.dropFirst(prefix)))) {
                case let (va?, vb?): return va != vb ? va > vb : a < b
                case (.some, nil): return true
                case (nil, .some): return false
                case (nil, nil): return a < b
                }
            }
            .map { "\(share)/\($0)/bin/iris-metal" }
        let pipx = children(of: home + "/.local/pipx/venvs").map { "\(home)/.local/pipx/venvs/\($0)/bin/iris-metal" }
        let checkouts = ["Projects", "Developer", "src", "code", "Documents/GitHub", ""].map {
            ($0.isEmpty ? home : "\(home)/\($0)") + "/iris-3b-metal/.venv/bin/iris-metal"
        }
        return [managedEngine(home: home).appending(path: "bin/iris-metal").path] + releases
            + ["\(share)/uv/tools/iris-3b-metal/bin/iris-metal"] + pipx
            + ["/opt/homebrew/bin/iris-metal", "/usr/local/bin/iris-metal", "\(home)/.local/bin/iris-metal"]
            + checkouts
    }

    /// Every installed `iris-metal` found in the usual places, best first.
    nonisolated static func discoveredExecutables(home: String = NSHomeDirectory(), fileManager: FileManager = .default) -> [URL] {
        var seen = Set<String>()
        return candidatePaths(home: home, fileManager: fileManager)
            .filter { fileManager.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
            .filter { seen.insert($0.resolvingSymlinksInPath().path).inserted }
    }

    /// The location set in Settings, or the best one found. A set location that stopped working
    /// is not silently replaced; Setup offers the ones found instead.
    func resolvedExecutable() -> URL? {
        Self.resolve(path: executablePath)
    }

    /// `path`, when it names an executable, or the best engine found when it is empty. Scans the disk.
    nonisolated static func resolve(path: String) -> URL? {
        guard !path.isEmpty else { return discoveredExecutables().first }
        let url = URL(fileURLWithPath: NSString(string: path).expandingTildeInPath)
        return FileManager.default.isExecutableFile(atPath: url.path) ? url : nil
    }

    /// Uses `executable` from now on and launches it, even when another engine answers on the port.
    func use(_ executable: URL) async {
        executablePath = executable.path
        await restart(launching: true)
    }

    /// Looks again for an engine set up outside the app (or by an AI agent) while Iris was in
    /// the background, without crash-looping a binary that already exited unexpectedly.
    func reprobeIfOffline() async {
        switch state {
        case .failed, .stopped:
            // an engine stopped to free memory waits for the next request
            guard !isRestarting, !stoppedToSaveMemory else { return }
            if let health = try? await probeHealth(), health.compatibilityIssue == nil {
                guard state != .ready, state != .starting, !isRestarting else { return }
                accept(health)
                return
            }
            guard state != .ready, state != .starting, !isRestarting else { return }
            guard let executable = resolvedExecutable(),
                  executable.resolvingSymlinksInPath().path != crashedExecutablePath else {
                return
            }
            await connect()
        case .starting, .ready:
            return
        }
    }

    func start() async {
        guard state != .starting, state != .ready, !isRestarting else { return }
        stoppedToSaveMemory = false
        crashedExecutablePath = nil
        await connect()
    }

    /// Attaches to a running server or launches one; `launching` skips attaching, so the chosen
    /// executable runs (on a free port when another process holds the configured one).
    /// `.starting` is set before the first await, so a second call cannot launch a second engine meanwhile.
    private func connect(launching: Bool = false) async {
        let id = UUID()
        connectionID = id
        state = .starting
        health = nil
        stoppedToSaveMemory = false
        guard !Task.isCancelled else { stop(); return }
        if !launching, let health = try? await probeHealth() {
            guard connectionID == id, state == .starting else { return }
            guard !Task.isCancelled else { stop(); return }
            accept(health)
            return
        }
        guard connectionID == id, state == .starting else { return }
        guard !Task.isCancelled else { stop(); return }
        if let process {
            guard !process.isRunning else {
                state = .failed(String(localized: "The engine is still running but did not answer. Restart it in Settings."))
                return
            }
            self.process = nil
        }
        guard let executable = resolvedExecutable() else {
            state = .failed(executablePath.isEmpty
                ? String(localized: "The Iris engine is not installed yet.")
                : String(localized: "The engine set in Settings was not found: \(executablePath)"))
            return
        }
        launch(executable, avoidingBusyPort: launching)
        guard !Task.isCancelled else { stop(); return }
        await waitUntilReady(id: id)
    }

    /// A request found the server gone while it was believed ready. A process we
    /// launched is kept, so quitting or restarting still terminates it if it hangs.
    func connectionLost() {
        guard state == .ready else { return }
        connectionID = nil
        state = .failed(String(localized: "The engine stopped responding."))
    }

    func stop() {
        connectionID = nil
        stopping = true
        if let process {
            if process.isRunning { process.terminate() }
            if !process.isRunning { self.process = nil }
        }
        state = .stopped
        activePort = nil
        health = nil
    }

    /// Stops a launched engine and waits for it to exit, so the new one can bind the port and
    /// the old one cannot answer the first health check. `launching` starts the set executable
    /// rather than attaching to whatever answers on the port.
    func restart(grace: Duration = .seconds(10), launching: Bool = false) async {
        guard !isRestarting else { return }
        isRestarting = true
        crashedExecutablePath = nil
        defer { isRestarting = false }
        let old = process
        stop()
        guard !Task.isCancelled else { return }
        let id = UUID()
        connectionID = id
        state = .starting
        if let old {
            guard await waitForExit(of: old, within: grace, id: id) else { return }
            if old.isRunning {
                kill(old.processIdentifier, SIGKILL)
                // reaped before the port is probed again
                guard await waitForExit(of: old, within: .seconds(5), id: id) else { return }
            }
        }
        guard connectionID == id, state == .starting else { return }
        await connect(launching: launching)
    }

    /// False if superseded or cancelled meanwhile.
    private func waitForExit(of old: Process, within grace: Duration, id: UUID) async -> Bool {
        let deadline = ContinuousClock.now + grace
        while old.isRunning, ContinuousClock.now < deadline {
            do {
                try await Task.sleep(for: .milliseconds(100))
            } catch {
                guard connectionID == id, state == .starting else { return false }
                connectionID = nil
                state = .stopped
                return false
            }
            guard connectionID == id, state == .starting else { return false }
        }
        guard connectionID == id, state == .starting else { return false }
        if Task.isCancelled {
            connectionID = nil
            state = .stopped
            return false
        }
        return true
    }

    private func launch(_ executable: URL, avoidingBusyPort: Bool = false) {
        state = .starting
        logTail = []
        stopping = false
        launchedExecutablePath = executable.resolvingSymlinksInPath().path
        let portIsFlexible = avoidingBusyPort || defaults.object(forKey: "enginePort") == nil
        if portIsFlexible, healthCheck == nil, !Self.canBindLoopback(port: port) {
            activePort = Self.findFreeLoopbackPort()
        } else {
            activePort = nil
        }
        let targetPort = activePort ?? port
        let invocation = Self.launchInvocation(for: executable, arguments: ["serve", "--port", String(targetPort)])
        let process = Process()
        process.executableURL = invocation.executable
        process.arguments = invocation.arguments
        process.environment = Self.launchEnvironment()
        let output = Pipe()
        process.standardOutput = output
        process.standardError = output
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {  // end of file: without this the handler keeps firing
                handle.readabilityHandler = nil
                return
            }
            let text = String(decoding: data, as: UTF8.self)
            Task { @MainActor in self?.appendLog(text) }
        }
        process.terminationHandler = { [weak self] finished in
            let code = finished.terminationStatus
            let exited = ObjectIdentifier(finished)
            Task { @MainActor in self?.processExited(exited, code: code) }
        }
        do {
            try process.run()
            self.process = process
        } catch {
            state = .failed(String(localized: "Could not start \(executable.path): \(error.localizedDescription)"))
        }
    }

    /// The app's environment plus `IRIS_PARENT_PID`: engines from 1.0 exit when Iris is gone,
    /// even after a crash or Force Quit; earlier engines ignore it.
    nonisolated static func launchEnvironment(
        base: [String: String] = ProcessInfo.processInfo.environment, pid: Int32 = getpid()
    ) -> [String: String] {
        base.merging(["IRIS_PARENT_PID": String(pid)]) { _, new in new }
    }

    // MARK: - Memory

    /// Whether `releaseMemory()` can do anything now.
    var canReleaseMemory: Bool {
        state == .ready && (health?.supportsUnload == true || process != nil)
    }

    /// Frees the unified memory the resident model holds: `POST /v1/unload` on engines that offer
    /// it; otherwise an engine Iris launched is stopped, and starts again with the next request.
    /// An engine started elsewhere without unload is left alone.
    @discardableResult
    func releaseMemory() async -> Bool {
        guard state == .ready else { return false }
        if health?.supportsUnload == true {
            do {
                try await client.unload()
            } catch {
                return false
            }
            await refreshHealth()
            return true
        }
        guard process != nil else { return false }
        stop()
        stoppedToSaveMemory = true
        return true
    }

    /// Asks a ready engine for its health again, e.g. what is resident after a request.
    func refreshHealth() async {
        guard state == .ready, let health = try? await probeHealth(), state == .ready else { return }
        accept(health)
    }

    /// After sleep the engine may have been killed or the port taken; check before the next request.
    func verifyAfterWake() async {
        guard state == .ready else {
            await reprobeIfOffline()
            return
        }
        for attempt in 0..<2 {
            if (try? await probeHealth()) != nil { return }
            if attempt == 0 { try? await Task.sleep(for: .seconds(1)) }
        }
        connectionLost()
        await reprobeIfOffline()
    }

    private func waitUntilReady(id: UUID) async {
        while connectionID == id, state == .starting {
            guard !Task.isCancelled else { stop(); return }
            if let health = try? await probeHealth() {
                guard connectionID == id, state == .starting else { return }
                guard !Task.isCancelled else { stop(); return }
                accept(health)
                return
            }
            guard connectionID == id, state == .starting else { return }
            guard !Task.isCancelled else { stop(); return }
            do {
                try await Task.sleep(for: .seconds(1))
            } catch {
                if connectionID == id, state == .starting { stop() }
                return
            }
        }
    }

    private func probeHealth() async throws -> EngineHealth {
        let targetPort = activePort ?? port
        if let healthCheck { return try await healthCheck(targetPort) }
        return try await EngineClient(port: targetPort).health()
    }

    /// Recovers moved Python virtual environments whose console script still names the old interpreter.
    nonisolated static func launchInvocation(
        for executable: URL, arguments: [String], fileManager: FileManager = .default
    ) -> (executable: URL, arguments: [String]) {
        let sibling = executable.deletingLastPathComponent().appending(path: "python")
        guard let interpreter = scriptInterpreter(of: executable), !interpreter.isEmpty, interpreter != "/usr/bin/env",
              !fileManager.isExecutableFile(atPath: interpreter), fileManager.isExecutableFile(atPath: sibling.path)
        else { return (executable, arguments) }
        // Python runs the script directly, including pip's and uv's `/bin/sh` wrapper.
        return (sibling, [executable.path] + arguments)
    }

    /// The interpreter a script names: its `#!` line or, for the `/bin/sh` wrapper pip and uv write
    /// when the venv path has a space, the path after `exec'` (pip quotes it with `"`, uv with `'`).
    nonisolated static func scriptInterpreter(of executable: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: executable), let head = try? handle.read(upToCount: 1024) else { return nil }
        let lines = String(decoding: head, as: UTF8.self).split(whereSeparator: \.isNewline)
        guard let first = lines.first, first.hasPrefix("#!") else { return nil }
        let shebang = first.dropFirst(2).trimmingCharacters(in: .whitespaces)
        if shebang == "/bin/sh", lines.count > 1, lines[1].hasPrefix("'''exec'") || lines[1].hasPrefix("'exec'"),
           let marker = lines[1].range(of: "exec'") {
            let rest = lines[1][marker.upperBound...].drop(while: \.isWhitespace)
            if let quote = rest.first, quote == "\"" || quote == "'" { return String(rest.dropFirst().prefix { $0 != quote }) }
            return String(rest.prefix { !$0.isWhitespace })
        }
        return String(shebang.split(whereSeparator: \.isWhitespace).first ?? "")
    }

    nonisolated static func canBindLoopback(port: Int) -> Bool {
        bindLoopback(port: UInt16(port.clamped(to: portRange))) != nil
    }

    nonisolated static func findFreeLoopbackPort() -> Int? {
        bindLoopback(port: 0)
    }

    private nonisolated static func bindLoopback(port: UInt16) -> Int? {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let bound = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bound == 0 else { return nil }
        var assigned = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let named = withUnsafeMutablePointer(to: &assigned) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &len)
            }
        }
        return named == 0 ? Int(UInt16(bigEndian: assigned.sin_port)) : nil
    }

    private func accept(_ health: EngineHealth) {
        self.health = health
        if let issue = health.compatibilityIssue {
            state = .failed(issue)
        } else {
            crashedExecutablePath = nil
            state = .ready
        }
    }

    private func appendLog(_ text: String) {
        // progress bars redraw with carriage returns; keep only the latest frame of each line
        let lines = text.components(separatedBy: "\n").compactMap {
            $0.components(separatedBy: "\r").last { !$0.isEmpty }
        }
        logTail = Array((logTail + lines).suffix(12))
    }

    private func processExited(_ exited: ObjectIdentifier, code: Int32) {
        // after a restart the old process may exit late; it says nothing about the new one
        guard let process, ObjectIdentifier(process) == exited else { return }
        self.process = nil
        guard !stopping else { return }
        crashedExecutablePath = launchedExecutablePath
        state = .failed(String(localized: "The engine stopped unexpectedly (exit code \(code))."))
    }
}

/// How long an idle engine keeps its model in memory before Iris releases it.
enum IdleMemoryRelease: Int, CaseIterable, Identifiable {
    case never = 0, fiveMinutes = 5, fifteenMinutes = 15, thirtyMinutes = 30

    static let key = "idleMemoryRelease"

    var id: Self { self }
    var delay: Duration? { self == .never ? nil : .seconds(rawValue * 60) }

    var title: String {
        switch self {
        case .never: String(localized: "Never")
        case .fiveMinutes, .fifteenMinutes, .thirtyMinutes:
            Duration.seconds(rawValue * 60).formatted(.units(allowed: [.minutes], width: .wide).locale(.iris))
        }
    }
}
