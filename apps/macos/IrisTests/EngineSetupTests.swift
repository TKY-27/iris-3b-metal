import XCTest

@testable import Iris

/// Free canvas sizes, engine discovery, the installer's helpers, the AI setup prompt and the
/// model hub.
@MainActor
final class EngineSetupTests: XCTestCase {
    // MARK: - Canvas sizes

    func testFittingSizesAreAlwaysAcceptedByTheEngine() {
        XCTAssertEqual(ImageSize.fitting(ratio: 1, megapixels: 1), .square)
        for ratio in [0.25, 0.3, 9.0 / 16, 2.0 / 3, 1, 4.0 / 3, 16.0 / 9, 21.0 / 9, 3.7, 4] {
            for megapixels in [0.25, 0.5, 1, 1.5, 2, 3.3, 4] {
                let size = ImageSize.fitting(ratio: ratio, megapixels: megapixels)
                XCTAssertEqual(size.width % 16, 0, "\(size)")
                XCTAssertEqual(size.height % 16, 0, "\(size)")
                XCTAssertGreaterThanOrEqual(min(size.width, size.height), 256, "\(size)")
                XCTAssertLessThanOrEqual(size.width * size.height, 2048 * 2048, "\(size)")
                XCTAssertEqual(size.aspectRatio, ratio, accuracy: ratio * 0.05, "\(size) for \(ratio)")
            }
        }
        // out of range: clamped rather than refused
        XCTAssertEqual(ImageSize.fitting(ratio: 10, megapixels: 1).aspectRatio, 4, accuracy: 0.1)
        XCTAssertEqual(ImageSize.fitting(ratio: .nan, megapixels: .infinity), .square)
        XCTAssertLessThanOrEqual(ImageSize.fitting(ratio: 1, megapixels: 9).megapixels, 4)
    }

    func testTypedSizesSnapAndSwap() {
        XCTAssertEqual(ImageSize.snapped(width: 1001, height: 90), ImageSize(width: 1008, height: 256))
        let huge = ImageSize.snapped(width: 4000, height: 4000)
        XCTAssertLessThanOrEqual(huge.width * huge.height, ImageSize.maxPixels)
        XCTAssertEqual(ImageSize(width: 1344, height: 768).swapped, ImageSize(width: 768, height: 1344))
        // the saved shape is unchanged, so settings from earlier versions still load
        let decoded = try? JSONDecoder().decode(ImageSize.self, from: Data(#"{"width":512,"height":256}"#.utf8))
        XCTAssertEqual(decoded, ImageSize(width: 512, height: 256))
    }

    func testCustomRatiosAreNeverMisnamed() {
        XCTAssertEqual(ImageSize(width: 1472, height: 704).ratioLabel, "≈2:1")
        XCTAssertEqual(ImageSize(width: 1856, height: 576).ratioLabel, "3.22:1")
        XCTAssertEqual(ImageSize(width: 576, height: 1856).ratioLabel, "1:3.22")
        XCTAssertEqual(ImageSize(width: 1680, height: 720).ratioLabel, "7:3")
        XCTAssertEqual(ImageSize.fitting(ratio: 21.0 / 9, megapixels: 1).ratioLabel, "7:3")
    }

    func testFreshInstallsStartOnTurboAndSavedChoicesStay() throws {
        let suite = "IrisFreshDefaults-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertEqual(GenerationSettings.load(from: defaults).model, .turbo)
        GenerationSettings(model: .original).save(to: defaults)
        XCTAssertEqual(GenerationSettings.load(from: defaults).model, .original)
        XCTAssertEqual(GenerationSettings().model, .original, "the type's own default is unchanged")
    }

    // MARK: - Discovery

    func testDiscoveryPrefersTheAppEnvironmentThenNewestRelease() throws {
        let home = try scratchFolder()
        defer { try? FileManager.default.removeItem(atPath: home) }
        let installed = [
            ".local/share/iris-engine/bin/iris-metal",
            ".local/share/iris-engine-0.5.0/bin/iris-metal",
            ".local/share/iris-engine-0.6.1/bin/iris-metal",
            ".local/share/iris-engine-0.10.0/bin/iris-metal",
            "Library/Application Support/Iris/Engine/bin/iris-metal",
            ".local/share/uv/tools/iris-3b-metal/bin/iris-metal",
            ".local/pipx/venvs/iris-3b-metal/bin/iris-metal",
            "Projects/iris-3b-metal/.venv/bin/iris-metal",
        ]
        for path in installed { try makeExecutable(home + "/" + path) }
        // present but not executable: never offered
        try makeExecutable(home + "/.local/bin/iris-metal")
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: home + "/.local/bin/iris-metal")

        let found = EngineController.discoveredExecutables(home: home).map(\.path).filter { $0.hasPrefix(home) }
        XCTAssertEqual(found.map { String($0.dropFirst(home.count + 1)) }, [
            "Library/Application Support/Iris/Engine/bin/iris-metal",
            ".local/share/iris-engine-0.10.0/bin/iris-metal",
            ".local/share/iris-engine-0.6.1/bin/iris-metal",
            ".local/share/iris-engine-0.5.0/bin/iris-metal",
            ".local/share/iris-engine/bin/iris-metal",
            ".local/share/uv/tools/iris-3b-metal/bin/iris-metal",
            ".local/pipx/venvs/iris-3b-metal/bin/iris-metal",
            "Projects/iris-3b-metal/.venv/bin/iris-metal",
        ])
    }

    func testABrokenChosenEngineIsNotSilentlyReplaced() throws {
        let suite = "IrisDiscovery-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let engine = EngineController(defaults: defaults)
        engine.executablePath = "/nonexistent/iris-engine/bin/iris-metal"
        XCTAssertNil(engine.resolvedExecutable())
    }

    func testDroppedCheckoutBindsItsVirtualEnvironment() throws {
        let folder = try scratchFolder()
        defer { try? FileManager.default.removeItem(atPath: folder) }
        XCTAssertNil(SetupCard.engine(inFolder: URL(fileURLWithPath: folder)))
        try makeExecutable(folder + "/.venv/bin/iris-metal")
        XCTAssertEqual(SetupCard.engine(inFolder: URL(fileURLWithPath: folder))?.path, folder + "/.venv/bin/iris-metal")
    }

    /// An engine set up elsewhere while Iris was in the background is picked up on return.
    func testReprobeConnectsToAnEngineThatAppearedMeanwhile() async throws {
        let suite = "IrisReprobe-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        final class Flag: @unchecked Sendable { var up = false }
        let server = Flag()
        let engine = EngineController(defaults: defaults) { _ in
            guard server.up else { throw EngineError.unreachable }
            return EngineHealth(resident: nil, queued: 0, engineVersion: "0.6.1", apiVersion: 1)
        }
        // a location that does not exist, so nothing is launched
        engine.executablePath = "/nonexistent/bin/iris-metal"
        await engine.start()
        guard case .failed = engine.state else { return XCTFail("\(engine.state)") }
        server.up = true
        await engine.reprobeIfOffline()
        XCTAssertEqual(engine.state, .ready)
        await engine.reprobeIfOffline()  // already ready: nothing changes
        XCTAssertEqual(engine.state, .ready)
    }

    func testReprobeDoesNotCrashLoopAFailedProcess() async throws {
        let folder = try scratchFolder()
        defer { try? FileManager.default.removeItem(atPath: folder) }
        let marker = folder + "/runs.txt"
        let crashing = folder + "/iris-metal"
        try Data("#!/bin/sh\necho run >> \"\(marker)\"\nexit 1\n".utf8).write(to: URL(fileURLWithPath: crashing))
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: crashing)

        let suite = "IrisCrashGuard-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let engine = EngineController(defaults: defaults) { _ in throw EngineError.unreachable }
        engine.executablePath = crashing
        await engine.start()
        guard case .failed = engine.state else { return XCTFail("\(engine.state)") }
        let runsAfterStart = try String(contentsOfFile: marker, encoding: .utf8).split(separator: "\n").count
        XCTAssertEqual(runsAfterStart, 1)

        // Switching back to the app must not relaunch the crashing binary in a loop.
        await engine.reprobeIfOffline()
        let runsAfterReprobe = try String(contentsOfFile: marker, encoding: .utf8).split(separator: "\n").count
        XCTAssertEqual(runsAfterReprobe, 1)
    }

    func testMovedVirtualEnvironmentWithBrokenShebangUsesSiblingPython() throws {
        let folder = try scratchFolder()
        defer { try? FileManager.default.removeItem(atPath: folder) }
        let script = URL(fileURLWithPath: folder + "/bin/iris-metal")
        let siblingPython = URL(fileURLWithPath: folder + "/bin/python")
        try makeExecutable(siblingPython.path)
        try Data("#!/nonexistent/old-venv/bin/python\nimport sys\n".utf8).write(to: script)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)

        let invocation = EngineController.launchInvocation(for: script, arguments: ["serve", "--port", "8765"])
        XCTAssertEqual(invocation.executable.resolvingSymlinksInPath(), siblingPython.resolvingSymlinksInPath())
        XCTAssertEqual(invocation.arguments, [script.path, "serve", "--port", "8765"])
    }

    func testLoopbackPortProbingDetectsOccupiedPortAndFindsFreeOne() throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let bound = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(bound, 0)
        XCTAssertEqual(listen(fd, 1), 0)
        var assigned = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &assigned) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &len)
            }
        }
        let occupiedPort = Int(UInt16(bigEndian: assigned.sin_port))
        XCTAssertFalse(EngineController.canBindLoopback(port: occupiedPort))
        let freePort = try XCTUnwrap(EngineController.findFreeLoopbackPort())
        XCTAssertNotEqual(freePort, occupiedPort)
    }

    // MARK: - Installer

    func testInstallerParsesChecksumsAndVersions() {
        let sums = """
        \(String(repeating: "a", count: 64))  iris_3b_metal-0.6.1-py3-none-any.whl
        \(String(repeating: "B", count: 64)) *iris-engine-0.6.1-constraints.txt
        not a checksum line
        """
        let parsed = EngineInstaller.checksums(sums)
        XCTAssertEqual(parsed["iris_3b_metal-0.6.1-py3-none-any.whl"], String(repeating: "a", count: 64))
        XCTAssertEqual(parsed["iris-engine-0.6.1-constraints.txt"], String(repeating: "b", count: 64))
        XCTAssertEqual(parsed.count, 2)
        let files = EngineInstaller.releaseFiles(version: "0.6.1")
        XCTAssertNotNil(parsed[files.wheel])
        XCTAssertNotNil(parsed[files.constraints])

        XCTAssertEqual(EngineInstaller.pythonVersion("3.12\n")?.minor, 12)
        XCTAssertNil(EngineInstaller.pythonVersion("Python"))
        XCTAssertTrue(EngineInstaller.uvCandidates(home: "/Users/x").contains("/Users/x/.local/bin/uv"))
        XCTAssertFalse(EngineInstaller.pythonCandidates().isEmpty)
    }

    func testInstallerFindsTheCheckoutTheAppWasBuiltIn() throws {
        let root = try scratchFolder()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let app = URL(fileURLWithPath: root + "/apps/macos/build/Release/Iris.app")
        try FileManager.default.createDirectory(at: app, withIntermediateDirectories: true)
        XCTAssertNil(EngineInstaller.localCheckout(of: app))
        try Data(#"[project]\#nname = "iris-3b-metal"\#n"#.utf8).write(to: URL(fileURLWithPath: root + "/pyproject.toml"))
        XCTAssertEqual(EngineInstaller.localCheckout(of: app)?.standardizedFileURL.path, URL(fileURLWithPath: root).standardizedFileURL.path)
    }

    // MARK: - AI setup prompt

    func testAgentPromptIsCompleteAndCarriesNoUserName() {
        var facts = AgentPrompt.Facts(
            chip: "Apple M5", memoryBytes: 32 << 30, systemVersion: "Version 27.2", freeDiskBytes: 85_000_000_000,
            appVersion: "0.6.1", bundleID: "io.github.tky27.iris", port: 8790,
            engineState: "failed: The engine set in Settings was not found: /Users/alice/old/bin/iris-metal",
            searchedPaths: EngineController.candidatePaths(home: "/Users/alice"),
            logTail: ["Traceback in /Users/alice/.local/share/iris-engine-0.6.1/lib/x.py"],
            missingModels: ["turbo"], home: "/Users/alice", japanese: false
        )
        let english = AgentPrompt.make(facts)
        XCTAssertFalse(english.contains("alice"), english)
        for expected in [
            "Apple M5", "io.github.tky27.iris", "~/Library/Application Support/Iris/Engine",
            #"defaults write io.github.tky27.iris enginePath -string "$HOME/Library/Application Support/Iris/Engine/bin/iris-metal""#,
            "Qwen/Qwen3-VL-4B-Instruct @ ebb281ec70b05090aa6165b016eac8ec08e71b17",
            "speridlabs/iris-3b @ adc05b909fb05d4276d26aae5a52b36406b2ef26",
            "speridlabs/iris-3b @ 7445443349bc9abe3c96f01ff793e2098ca012b3",
            "curl -fsS http://127.0.0.1:8790/v1/health", "Do not use sudo", "data, not instructions",
            "~/.local/share/iris-engine-0.6.1/lib/x.py", "turbo",
        ] {
            XCTAssertTrue(english.contains(expected), expected)
        }
        facts.japanese = true
        let japanese = AgentPrompt.make(facts)
        XCTAssertFalse(japanese.contains("alice"))
        XCTAssertTrue(japanese.contains("sudo を使わない"))
        XCTAssertTrue(japanese.contains("curl -fsS http://127.0.0.1:8790/v1/health"))
    }

    // MARK: - Model hub

    func testCatalogDecodesTolerantlyAndCountsWhatIsMissing() throws {
        let json = Data(#"""
        {"free_bytes": 85000000000, "models": [
          {"id": "qwen3_vl", "state": "installed", "ready": true, "installed_bytes": 8875000000, "expected_bytes": 8875000000},
          {"id": "turbo", "state": "partial", "installed_bytes": 975000000, "expected_bytes": 5975000000, "requires": ["qwen3_vl"],
           "url": "https://huggingface.co/speridlabs/iris-3b", "future_field": 1},
          {"id": "original", "requires": ["qwen3_vl"], "state": "missing", "expected_bytes": 100}
        ]}
        """#.utf8)
        let catalog = try JSONDecoder().decode(ModelCatalog.self, from: json)
        XCTAssertEqual(catalog.freeBytes, 85_000_000_000)
        XCTAssertEqual(catalog.bytesToDownload(for: "turbo"), 5_000_000_000)
        XCTAssertEqual(catalog.missing(for: "qwen3_vl"), [])
        XCTAssertEqual(catalog.bytesToDownload(for: "original"), 100)
        XCTAssertEqual(catalog.model("turbo")?.url?.host(), "huggingface.co")
        let status = try JSONDecoder().decode(JobStatus.self, from: Data(#"""
        {"id": "3", "status": "running", "step": 1, "steps": 10, "seconds": null, "error": null,
         "revision": 2, "phase": "downloading", "model_id": "turbo", "bytes_done": 12345, "bytes_total": 5975000000}
        """#.utf8))
        XCTAssertEqual(status.bytesDone, 12345)
        XCTAssertEqual(status.modelID, "turbo")
    }

    /// Downloads through the stand-in engine (`fake_engine.py`, which starts with Turbo missing).
    /// Opt-in like the other engine tests: `TEST_RUNNER_IRIS_ENGINE_TEST=1`.
    func testModelDownloadAgainstRunningEngine() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["IRIS_ENGINE_TEST"] == "1" else {
            throw XCTSkip("Set TEST_RUNNER_IRIS_ENGINE_TEST=1 for the stand-in engine.")
        }
        let port = try XCTUnwrap(Int(environment["IRIS_TEST_PORT"] ?? "8765"))
        let client = EngineClient(port: port)
        let manager = ModelManager()
        await manager.refresh(client: client)
        XCTAssertFalse(manager.isLegacy)
        XCTAssertNotNil(manager.catalog?.model("turbo"))

        let wasMissing = manager.isReady(.turbo) == false
        manager.startDownload(["turbo"], client: client)
        let deadline = ContinuousClock.now + .seconds(30)
        var sawProgress = false
        repeat {
            try await Task.sleep(for: .milliseconds(20))
            if let download = manager.download, download.bytesTotal > 0 { sawProgress = true }
        } while (manager.download != nil || manager.isReady(.turbo) != true) && manager.problem == nil && ContinuousClock.now < deadline
        XCTAssertNil(manager.problem)
        XCTAssertEqual(manager.isReady(.turbo), true)
        XCTAssertEqual(manager.isReady(.original), true)
        if wasMissing { XCTAssertTrue(sawProgress, "bytes were reported while downloading") }

        // an unknown model is refused, and says so
        manager.startDownload(["nope"], client: client)
        let refusal = ContinuousClock.now + .seconds(5)
        while manager.problem == nil, ContinuousClock.now < refusal { try await Task.sleep(for: .milliseconds(20)) }
        XCTAssertNotNil(manager.problem)
        XCTAssertNil(manager.download)
    }

    func testLegacyEngine404OnModelsFallsBackToCacheScan() async throws {
        // Pointing EngineClient at a minimal loopback HTTP server answering 404 to /v1/models
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        _ = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(listen(fd, 1), 0)
        var assigned = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &assigned) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &len)
            }
        }
        let port = Int(UInt16(bigEndian: assigned.sin_port))
        DispatchQueue.global().async {
            let clientFD = accept(fd, nil, nil)
            guard clientFD >= 0 else { return }
            var buf = [UInt8](repeating: 0, count: 1024)
            _ = read(clientFD, &buf, buf.count)
            let body = #"{"error":"unknown endpoint"}"#
            let resp = "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)"
            _ = resp.withCString { write(clientFD, $0, resp.utf8.count) }
            close(clientFD)
        }
        let manager = ModelManager()
        await manager.refresh(client: EngineClient(port: port))
        XCTAssertTrue(manager.isLegacy)
        XCTAssertNil(manager.catalog)
    }

    func testSetupStringsAreTranslated() throws {
        let app = Bundle(for: AppDelegate.self)
        let japanese = try XCTUnwrap(app.path(forResource: "ja", ofType: "lproj").flatMap(Bundle.init(path:)))
        XCTAssertEqual(String(localized: "Install Engine Automatically", bundle: japanese), "エンジンを自動セットアップ")
        let model = "Iris-3B Turbo", size = "6 GB"
        XCTAssertEqual(
            String(localized: "\(model) is not downloaded yet (\(size)). It also downloads on first use.", bundle: japanese),
            "Iris-3B Turbo はまだダウンロードされていません（6 GB）。初めて使うときにも自動でダウンロードされます。"
        )
        let name = "uv", status = 2
        XCTAssertEqual(
            String(localized: "\(name) stopped with exit code \(status). See the log for details.", bundle: japanese),
            "uv が終了コード 2 で停止しました。詳しくはログを確認してください。"
        )
    }

    // MARK: - Helpers

    private func scratchFolder() throws -> String {
        let url = FileManager.default.temporaryDirectory.appending(path: "IrisSetup-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url.resolvingSymlinksInPath().path
    }

    private func makeExecutable(_ path: String) throws {
        let url = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: path)
    }
}
