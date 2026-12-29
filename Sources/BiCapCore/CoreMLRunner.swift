import Foundation
import CoreML
#if os(iOS)
import os
#endif

/// Only one compiled graph is loaded at a time; the decoder step stays loaded for the beam loop.
final class CoreMLRunner {
    private let bundle: ModelBundle
    private let compute: MLComputeUnits
    private let directory: URL
    private let ownsTemporaryDirectory: Bool
    private var compiled: [String: URL] = [:]

    init(bundle: ModelBundle, compute: MLComputeUnits) throws {
        self.bundle = bundle
        self.compute = compute
        let cacheBase = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
            .appendingPathComponent("BiCapCompiled", isDirectory: true)
            .appendingPathComponent(String(bundle.fingerprint.prefix(24)), isDirectory: true)
        if let cacheBase, (try? FileManager.default.createDirectory(at: cacheBase, withIntermediateDirectories: true)) != nil {
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var mutableCache = cacheBase
            try? mutableCache.setResourceValues(values)
            directory = cacheBase
            ownsTemporaryDirectory = false
        } else {
            directory = FileManager.default.temporaryDirectory.appendingPathComponent("bicap-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            ownsTemporaryDirectory = true
        }
    }

    deinit {
        if ownsTemporaryDirectory {
            try? FileManager.default.removeItem(at: directory)
        }
    }

    private func compiledModel(_ graph: String) throws -> URL {
        if let existing = compiled[graph], FileManager.default.fileExists(atPath: existing.path) {
            return existing
        }
        let destination = directory.appendingPathComponent(graph+".mlmodelc")
        if FileManager.default.fileExists(atPath: destination.path) {
            compiled[graph] = destination
            return destination
        }
        try Task.checkCancellation()
        let original = bundle.root.appendingPathComponent(graph+".mlpackage")
        let temporary = try MLModel.compileModel(at: original)
        if FileManager.default.fileExists(atPath: destination.path) {
            try? FileManager.default.removeItem(at: destination)
        }
        try FileManager.default.moveItem(at: temporary, to: destination)
        compiled[graph] = destination
        return destination
    }

    private func withModel<T>(_ graph: String, _ action: (MLModel) throws -> T) throws -> T {
        try Task.checkCancellation()
        let url = try compiledModel(graph)
        return try autoreleasepool {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = compute
            let model = try MLModel(contentsOf: url, configuration: configuration)
            return try action(model)
        }
    }

    private func tensor(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        guard values.count == shape.reduce(1, *) else { throw CaptionFailure.incompatible("float input shape") }
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        values.withUnsafeBufferPointer {
            if let base = $0.baseAddress {
                array.dataPointer.assumingMemoryBound(to: Float.self).update(from: base, count: values.count)
            }
        }
        return array
    }

    private func tensor(_ values: [Int32], shape: [Int]) throws -> MLMultiArray {
        guard values.count == shape.reduce(1, *) else { throw CaptionFailure.incompatible("integer input shape") }
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .int32)
        values.withUnsafeBufferPointer {
            if let base = $0.baseAddress {
                array.dataPointer.assumingMemoryBound(to: Int32.self).update(from: base, count: values.count)
            }
        }
        return array
    }

    private func prediction(_ model: MLModel, _ inputs: [String: MLMultiArray]) throws -> any MLFeatureProvider {
        let features = try MLDictionaryFeatureProvider(dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) })
        return try model.prediction(from: features)
    }

    private func output(_ result: any MLFeatureProvider, _ name: String, shape: [Int]) throws -> [Float] {
        guard let array = result.featureValue(for: name)?.multiArrayValue,
              array.shape.map(\.intValue) == shape, array.dataType == .float32 else {
            throw CaptionFailure.incompatible("output \(name) shape or dtype")
        }
        let strides = array.strides.map(\.intValue)
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        var expected = 1, contiguous = true
        for dimension in shape.indices.reversed() {
            if strides[dimension] != expected { contiguous = false }
            expected *= shape[dimension]
        }
        if contiguous { return Array(UnsafeBufferPointer(start: pointer, count: expected)) }
        return (0..<expected).map { index in
            var remaining = index, offset = 0
            for d in shape.indices.reversed() {
                offset += (remaining % shape[d]) * strides[d]
                remaining /= shape[d]
            }
            return pointer[offset]
        }
    }

    func vision(_ image: [Float]) throws -> [Float] {
        try withModel("vision") { model in
            let result = try prediction(model, ["images": tensor(image, shape: Profile.imageShape)])
            return try output(result, "memory", shape: Profile.memoryShape)
        }
    }

    func caption(_ memory: [Float], language: CaptionLanguage) throws -> String {
        let name = language.rawValue
        let (crossKey, crossValue) = try withModel(name+"_prefill") { model in
            let result = try prediction(model, ["memory": tensor(memory, shape: Profile.memoryShape)])
            return try (output(result, "cross_k", shape: Profile.crossShape),
                        output(result, "cross_v", shape: Profile.crossShape))
        }
        guard let allowed = bundle.spec.allowed[name] else {
            throw CaptionFailure.incompatible("language mask")
        }
        let tokens = try withModel(name + "_step") { model in
            let ck = try tensor(crossKey, shape: Profile.crossShape)
            let cv = try tensor(crossValue, shape: Profile.crossShape)
            return try BeamSearch.decode(language: language, allowed: allowed) { token, pos, key, value in
                try Task.checkCancellation()
                return try autoreleasepool {
                    let result = try prediction(model, [
                        "token": tensor(token, shape: [Profile.beam]), "position": tensor([pos], shape: [1]),
                        "self_k": tensor(key, shape: Profile.selfShape), "self_v": tensor(value, shape: Profile.selfShape),
                        "cross_k": ck, "cross_v": cv
                    ])
                    return try DecoderStep(logits: output(result, "logits", shape: Profile.logitsShape),
                        key: output(result, "next_k", shape: Profile.selfShape),
                        value: output(result, "next_v", shape: Profile.selfShape))
                }
            }
        }
        return try bundle.tokenizer.caption(tokens)
    }
}

public struct VerificationReport: Sendable {
    public let images: Int
    public let precision: String
    public let rasterMaxError: Float
    public let visionMaxError: Float
    public let seconds: Double
    public let captions: [[String: String]]
}

public actor OfflineCaptionService: CaptionService {
    private var verified: (ModelBundle, CoreMLRunner)?
    public init() {}

    public var available: Bool { verified != nil }

    /// iOS jetsam is based on process memory, not the phone's total physical RAM.
    private func memoryGuard(_ bundle: ModelBundle) throws {
        #if os(iOS)
        let required = max(Int64(1_073_741_824), bundle.visionBytes*2 + 268_435_456)
        if Int64(os_proc_available_memory()) < required { throw CaptionFailure.resourceLimit }
        #endif
    }

    public func verify(directory: URL, cpuOnly: Bool = false) throws -> VerificationReport {
        verified = nil
        let bundle = try ModelBundle.load(directory)
        try memoryGuard(bundle)
        let runner = try CoreMLRunner(bundle: bundle, compute: cpuOnly ? .cpuOnly : .all)
        let start = ProcessInfo.processInfo.systemUptime
        var rasterError: Float = 0, visionError: Float = 0
        var captions: [[String: String]] = []
        // Stored precision is not a proof of numerical equivalence. Equal final text is mandatory.
        let absTol: Float = bundle.spec.precision == "fp32" ? 0.002 : 0.02
        let relTol: Float = bundle.spec.precision == "fp32" ? 0.002 : 0.02
        for fixture in bundle.contract.fixtures {
            try Task.checkCancellation()
            try memoryGuard(bundle)
            let expectedInput = try bundle.floats(fixture.input, count: Profile.imageShape.reduce(1, *))
            let input = try Raster.input(Data(contentsOf: ModelBundle.safeFile(bundle.root, fixture.image)))
            rasterError = max(rasterError, try bundle.check(input, expectedInput, absTol: 1e-6, relTol: 1e-6, what: "raster"))
            let memory = try runner.vision(input)
            visionError = max(visionError, try bundle.check(memory,
                bundle.floats(fixture.memory, count: Profile.memoryShape.reduce(1, *)),
                absTol: absTol, relTol: relTol, what: "vision"))
            var actual: [String: String] = [:]
            for language in CaptionLanguage.allCases {
                try Task.checkCancellation()
                let caption = try runner.caption(memory, language: language)
                guard caption == fixture.captions[language.rawValue] else {
                    throw CaptionFailure.parity("\(language.rawValue): \(caption)")
                }
                actual[language.rawValue] = caption
            }
            captions.append(actual)
        }
        try Task.checkCancellation()
        verified = (bundle, runner)
        return VerificationReport(images: captions.count, precision: bundle.spec.precision,
            rasterMaxError: rasterError, visionMaxError: visionError,
            seconds: ProcessInfo.processInfo.systemUptime-start, captions: captions)
    }

    /// Copies from a user-selected trusted directory into private app storage. No overwrite.
    public func importAndVerify(source: URL, parent: URL, cpuOnly: Bool = false) throws -> (URL, VerificationReport) {
        let incoming = try ModelBundle.load(source)
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        var destination = parent.appendingPathComponent(UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: false)
            // Copy only authenticated paths; never copy unrelated files from the chosen folder.
            for name in incoming.listedFiles + ["sha256.json"] {
                try Task.checkCancellation()
                let from = try ModelBundle.safeFile(incoming.root, name)
                let to = destination.appendingPathComponent(name)
                try FileManager.default.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
                try FileManager.default.copyItem(at: from, to: to)
            }
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try destination.setResourceValues(values)
            let report = try verify(directory: destination, cpuOnly: cpuOnly)
            Self.purgeSupersededImports(in: parent, keeping: destination)
            return (destination, report)
        } catch {
            try? FileManager.default.removeItem(at: destination)
            throw error
        }
    }

    static func purgeSupersededImports(in parent: URL, keeping destination: URL) {
        guard let siblings = try? FileManager.default.contentsOfDirectory(at: parent, includingPropertiesForKeys: nil) else {
            return
        }
        let keptPath = destination.resolvingSymlinksInPath().path
        for sibling in siblings where sibling.resolvingSymlinksInPath().path != keptPath
            && UUID(uuidString: sibling.lastPathComponent) != nil {
            try? FileManager.default.removeItem(at: sibling)
        }
    }

    public func caption(_ image: Data, language: CaptionLanguage) async throws -> CaptionResult {
        guard let (bundle, runner) = verified else { throw CaptionFailure.unavailable }
        try Task.checkCancellation()
        try memoryGuard(bundle)
        let start = ProcessInfo.processInfo.systemUptime
        let tensor = try Raster.input(image)
        let memory = try runner.vision(tensor)
        let text = try runner.caption(memory, language: language)
        try Task.checkCancellation()
        return CaptionResult(text: text, seconds: ProcessInfo.processInfo.systemUptime-start, mode: .offline)
    }
}
