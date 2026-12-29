import Foundation
@testable import BiCapCore

private struct TestAssertionError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { self.description = message }
}

private func check(_ condition: Bool, _ message: String = "Assertion failed") throws {
    if !condition { throw TestAssertionError(message) }
}

private func checkEqual<T: Equatable>(_ actual: T, _ expected: T, _ message: String = "") throws {
    if actual != expected {
        throw TestAssertionError(message.isEmpty ? "Expected \(expected), got \(actual)" : message)
    }
}

private func checkThrows(_ block: () throws -> Void) throws {
    var threw = false
    do {
        try block()
    } catch {
        threw = true
    }
    if !threw {
        throw TestAssertionError("Expected error to be thrown")
    }
}

enum BiCapTestSuite {
    static func endpointValidation() throws {
        try check(RemoteCaptionService.validatedEndpoint("https://example.com/caption") != nil)
        try check(RemoteCaptionService.validatedEndpoint("https://example.com/bicap/caption") != nil)
        try check(RemoteCaptionService.validatedEndpoint("http://example.com/caption", allowLocalHTTP: true) == nil)
        try check(RemoteCaptionService.validatedEndpoint("http://192.168.1.2:8000/caption", allowLocalHTTP: true) != nil)
        try check(RemoteCaptionService.validatedEndpoint("http://192.168.1.2:8000/bicap/caption", allowLocalHTTP: true) != nil)
        try check(RemoteCaptionService.validatedEndpoint("http://192.168.1.2:8000/caption") == nil)
        for url in [
            "https://a.com/no",
            "https://a.com//caption",
            "https://a.com/../caption",
            "https://u:p@a.com/caption",
            "https://a.com/caption?q=1",
            "https://a.com/caption#foo",
        ] {
            try check(RemoteCaptionService.validatedEndpoint(url) == nil, "Expected nil for \(url)")
        }
    }

    static func apiContract() throws {
        let json = Data(#"{"api_version":"1","captions":{"vi":"một người"},"seconds":0.5}"#.utf8)
        try checkEqual(try RemoteCaptionService.parse(json, language: .vi).text, "một người")
        try checkThrows { _ = try RemoteCaptionService.parse(json, language: .en) }
        let v2 = Data(#"{"api_version":"2","captions":{"en":"a"},"seconds":0}"#.utf8)
        try checkThrows { _ = try RemoteCaptionService.parse(v2, language: .en) }
    }

    static func offlineNeverUploads() async throws {
        struct Stub: CaptionService {
            let mode: CaptionMode
            func caption(_ image: Data, language: CaptionLanguage) async throws -> CaptionResult {
                if mode == .offline { throw CaptionFailure.unavailable }
                throw TestAssertionError("Offline request must not reach the network service")
            }
        }
        let repo = CaptionRepository(online: Stub(mode: .online), offline: Stub(mode: .offline))
        do {
            _ = try await repo.caption(Data([1]), language: .en, mode: .offline)
            throw TestAssertionError("Expected unavailable")
        } catch let error as CaptionFailure {
            try checkEqual(error, .unavailable)
        }
    }

    static func byteFallback() throws {
        try checkEqual(SentencePiece.decodeBytes([0xe1, 0xba, 0xbf]), "ế")
        try checkEqual(SentencePiece.decodeBytes([0xe2, 0x82]), "\u{FFFD}\u{FFFD}")
        try checkEqual(SentencePiece.decodeBytes([0xed, 0xa0, 0x80]), "\u{FFFD}\u{FFFD}\u{FFFD}")
        try checkEqual(SentencePiece.decodeBytes([0]), "\u{0}")
    }

    static func beamAndCacheOrder() throws {
        let stride = Profile.heads * Profile.length * Profile.headDim
        let original = (0..<Profile.selfSize).map { Float($0 / stride) }
        let parents = [2, 0, 2]
        let gathered = try BeamSearch.reorder(original, parents: parents)
        for l in 0..<Profile.layers {
            for p in 0..<Profile.beam {
                try checkEqual(gathered[(l * Profile.beam + p) * stride], Float(l * Profile.beam + parents[p]))
            }
        }
        let allowed = (0..<Profile.vocab).map { [3, 7, 8, 9].contains($0) }
        let tokens = try BeamSearch.decode(language: .vi, allowed: allowed) { token, pos, key, value in
            if pos == 0 { try checkEqual(token, [2, 2, 2]) }
            if pos == 1 { try checkEqual(token, [5, 5, 5]) }
            var logits = [Float](repeating: -20, count: Profile.beam * Profile.vocab)
            for beam in 0..<Profile.beam {
                let base = beam * Profile.vocab
                logits[base + (pos <= 1 ? 7 : 3)] = 12
                logits[base + 8] = 1
                logits[base + 9] = 0
                logits[base + 4] = 90
            }
            return DecoderStep(logits: logits, key: key, value: value)
        }
        try checkEqual(tokens, [2, 5, 7, 3, 3])
    }

    static func pathTraversalFails() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
        try checkThrows { _ = try ModelBundle.safeFile(root, "../etc/passwd") }
        try checkThrows { _ = try ModelBundle.safeFile(root, "/etc/passwd") }
    }

    static func graphManifestPaths() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString).resolvingSymlinksInPath()
        let folder = root.appendingPathComponent("vision.mlpackage/Data")
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let entry = "vision.mlpackage/Data/weights.bin"
        let file = root.appendingPathComponent(entry)
        try Data([1]).write(to: file)
        let hashes = [entry: try ModelBundle.digest(file)]
        try ModelBundle.validateGraphFiles(root, graph: "vision", hashes: hashes)
        try checkThrows { try ModelBundle.validateGraphFiles(root, graph: "vision", hashes: [:]) }
        let link = folder.appendingPathComponent("alias.bin")
        try fm.createSymbolicLink(at: link, withDestinationURL: file)
        try checkThrows { try ModelBundle.validateGraphFiles(root, graph: "vision", hashes: hashes) }
    }

    static func supersededBundleCleanup() throws {
        let parent = FileManager.default.temporaryDirectory.appendingPathComponent("bicap-purge-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }

        let oldUUID = parent.appendingPathComponent(UUID().uuidString)
        let activeUUID = parent.appendingPathComponent(UUID().uuidString)
        let nonUUIDNote = parent.appendingPathComponent("keep-metadata")
        for dir in [oldUUID, activeUUID, nonUUIDNote] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        OfflineCaptionService.purgeSupersededImports(in: parent, keeping: activeUUID)
        try check(!FileManager.default.fileExists(atPath: oldUUID.path), "Old UUID bundle should be purged")
        try check(FileManager.default.fileExists(atPath: activeUUID.path), "Active UUID bundle must remain")
        try check(FileManager.default.fileExists(atPath: nonUUIDNote.path), "Non-UUID directory must remain untouched")
    }

    static func realTokenizerAndRaster() throws -> Bool {
        guard let path = ProcessInfo.processInfo.environment["BICAP_ANDROID_FIXTURE"] else {
            return false
        }
        let root = URL(fileURLWithPath: path)
        let tokenizer = try JSONDecoder().decode(
            SentencePiece.self,
            from: Data(contentsOf: root.appendingPathComponent("tokenizer_contract.json"))
        )
        try tokenizer.validate()
        let input = try Raster.input(Data(contentsOf: root.appendingPathComponent("fixtures/fixture-00.png")))
        let expectedData = try Data(contentsOf: root.appendingPathComponent("fixtures/fixture-00-input.f32"))
        try checkEqual(expectedData.count, input.count * 4)
        let expected = expectedData.withUnsafeBytes { p in
            (0..<input.count).map {
                Float(bitPattern: UInt32(littleEndian: p.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
            }
        }
        var failures = 0
        for (a, b) in zip(input, expected) where abs(a - b) > 1e-6 + 1e-6 * abs(b) {
            failures += 1
        }
        try checkEqual(failures, 0)
        return true
    }

    static func realCoreMLBundle() async throws -> Bool {
        guard let path = ProcessInfo.processInfo.environment["BICAP_IOS_BUNDLE"] else {
            return false
        }
        let service = OfflineCaptionService()
        let result = try await service.verify(directory: URL(fileURLWithPath: path), cpuOnly: true)
        try check(result.images >= 1)
        let available = await service.available
        try check(available)
        return true
    }

    static func liveFastAPI() async throws -> Bool {
        let environment = ProcessInfo.processInfo.environment
        guard let endpoint = environment["BICAP_LIVE_ENDPOINT"],
              let image = environment["BICAP_LIVE_IMAGE"] else {
            return false
        }
        let allowLoopbackOrLAN = true
        let service = RemoteCaptionService(endpoint: endpoint, allowLocalHTTP: allowLoopbackOrLAN)
        let data = try Data(contentsOf: URL(fileURLWithPath: image))
        for language in CaptionLanguage.allCases {
            let result = try await service.caption(data, language: language)
            try check(!result.text.isEmpty)
            try checkEqual(result.mode, .online)
            if let root = environment["BICAP_ANDROID_FIXTURE"] {
                struct Contract: Decodable {
                    struct Fixture: Decodable { let captions: [String: String] }
                    let fixtures: [Fixture]
                }
                let contract = try JSONDecoder().decode(
                    Contract.self,
                    from: Data(contentsOf: URL(fileURLWithPath: root).appendingPathComponent("android_contract.json"))
                )
                try checkEqual(result.text, contract.fixtures[0].captions[language.rawValue] ?? "")
            }
        }
        return true
    }
}

#if canImport(XCTest)
import XCTest

final class CoreTests: XCTestCase {
    func testEndpointValidation() throws { try BiCapTestSuite.endpointValidation() }
    func testAPIContract() throws { try BiCapTestSuite.apiContract() }
    func testOfflineNeverUploads() async throws { try await BiCapTestSuite.offlineNeverUploads() }
    func testByteFallback() throws { try BiCapTestSuite.byteFallback() }
    func testBeamAndCacheOrder() throws { try BiCapTestSuite.beamAndCacheOrder() }
    func testPathTraversalFails() throws { try BiCapTestSuite.pathTraversalFails() }
    func testGraphManifestPaths() throws { try BiCapTestSuite.graphManifestPaths() }
    func testSupersededBundleCleanup() throws { try BiCapTestSuite.supersededBundleCleanup() }
    func testRealTokenizerAndRaster() throws {
        if !(try BiCapTestSuite.realTokenizerAndRaster()) {
            throw XCTSkip("Set BICAP_ANDROID_FIXTURE to the real verified artifact")
        }
    }
    func testRealCoreMLBundle() async throws {
        if !(try await BiCapTestSuite.realCoreMLBundle()) {
            throw XCTSkip("Set BICAP_IOS_BUNDLE to a real Core ML candidate")
        }
    }
    func testLiveFastAPI() async throws {
        if !(try await BiCapTestSuite.liveFastAPI()) {
            throw XCTSkip("Set BICAP_LIVE_ENDPOINT and BICAP_LIVE_IMAGE for real API integration")
        }
    }
}
#elseif canImport(Testing)
import Testing

struct CoreTests {
    @Test func testEndpointValidation() throws { try BiCapTestSuite.endpointValidation() }
    @Test func testAPIContract() throws { try BiCapTestSuite.apiContract() }
    @Test func testOfflineNeverUploads() async throws { try await BiCapTestSuite.offlineNeverUploads() }
    @Test func testByteFallback() throws { try BiCapTestSuite.byteFallback() }
    @Test func testBeamAndCacheOrder() throws { try BiCapTestSuite.beamAndCacheOrder() }
    @Test func testPathTraversalFails() throws { try BiCapTestSuite.pathTraversalFails() }
    @Test func testGraphManifestPaths() throws { try BiCapTestSuite.graphManifestPaths() }
    @Test func testSupersededBundleCleanup() throws { try BiCapTestSuite.supersededBundleCleanup() }
    @Test(.enabled(if: ProcessInfo.processInfo.environment["BICAP_ANDROID_FIXTURE"] != nil))
    func testRealTokenizerAndRaster() throws {
        let ran = try BiCapTestSuite.realTokenizerAndRaster()
        #expect(ran)
    }
    @Test(.enabled(if: ProcessInfo.processInfo.environment["BICAP_IOS_BUNDLE"] != nil))
    func testRealCoreMLBundle() async throws {
        let ran = try await BiCapTestSuite.realCoreMLBundle()
        #expect(ran)
    }
    @Test(.enabled(if: ProcessInfo.processInfo.environment["BICAP_LIVE_ENDPOINT"] != nil && ProcessInfo.processInfo.environment["BICAP_LIVE_IMAGE"] != nil))
    func testLiveFastAPI() async throws {
        let ran = try await BiCapTestSuite.liveFastAPI()
        #expect(ran)
    }
}
#endif
