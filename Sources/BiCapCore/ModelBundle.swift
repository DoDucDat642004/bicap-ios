import Foundation
import CryptoKit

struct GraphSpec: Decodable {
    struct Config: Decodable {
        let image_size: Int, d_model: Int, layers: Int, heads: Int, beam: Int, max_len: Int, vocab_size: Int
        let length_penalty: Double
    }
    struct Tensor: Decodable, Equatable {
        let shape: [Int]
        let dtype: String
    }
    struct Graph: Decodable {
        let inputs: [String: Tensor]
        let outputs: [String]
        let output_shapes: [String: [Int]]
    }
    let backend: String, precision: String, source_sha256: String, tokenizer_hash: String
    let cache_layout: String, cross_cache_batch: Int
    let config: Config
    let graphs: [String: Graph]
    let allowed: [String: [Bool]]

    func validate() throws {
        let c = config
        guard backend == "coreml", ["fp32", "fp16", "int8"].contains(precision),
              c.image_size == Profile.imageSize, c.d_model == Profile.width,
              c.layers == Profile.layers, c.heads == Profile.heads, c.beam == Profile.beam,
              c.max_len == Profile.length, c.vocab_size == Profile.vocab, c.length_penalty == 0.7,
              cache_layout == "layers,beam,heads,time,head_dim", cross_cache_batch == 1,
              Set(graphs.keys) == Set(["vision", "en_prefill", "en_step", "vi_prefill", "vi_step"]) else {
            throw CaptionFailure.incompatible("graph profile")
        }
        func float(_ shape: [Int]) -> Tensor { Tensor(shape: shape, dtype: "float32") }
        func int(_ shape: [Int]) -> Tensor { Tensor(shape: shape, dtype: "int32") }
        func graph(_ name: String, inputs: [String: Tensor], outputs: [String: [Int]]) throws {
            guard let g = graphs[name], g.inputs == inputs, Set(g.outputs) == Set(outputs.keys),
                  g.output_shapes == outputs else { throw CaptionFailure.incompatible(name + " tensor contract") }
        }
        try graph("vision", inputs: ["images": float(Profile.imageShape)], outputs: ["memory": Profile.memoryShape])
        for lang in ["en", "vi"] {
            guard let mask = allowed[lang], mask.count == Profile.vocab, mask[3],
                  mask.filter({$0}).count > 6 else { throw CaptionFailure.incompatible("language mask") }
            try graph(lang+"_prefill", inputs: ["memory": float(Profile.memoryShape)],
                      outputs: ["cross_k": Profile.crossShape, "cross_v": Profile.crossShape])
            try graph(lang+"_step", inputs: ["token": int([Profile.beam]), "position": int([1]),
                      "self_k": float(Profile.selfShape), "self_v": float(Profile.selfShape),
                      "cross_k": float(Profile.crossShape), "cross_v": float(Profile.crossShape)],
                      outputs: ["logits": Profile.logitsShape, "next_k": Profile.selfShape, "next_v": Profile.selfShape])
        }
    }
}

struct IOSContract: Decodable {
    struct Fixture: Decodable {
        let image: String, input: String, memory: String
        let captions: [String: String]
    }
    let version: Int, source_sha256: String, precision: String
    let raster_profile: String
    let fixtures: [Fixture]
}

struct ModelBundle {
    let root: URL
    let fingerprint: String
    let spec: GraphSpec
    let tokenizer: SentencePiece
    let contract: IOSContract
    let visionBytes: Int64
    let listedFiles: [String]

    static func load(_ directory: URL) throws -> ModelBundle {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let manifest = try safeFile(root, "sha256.json")
        let size = try manifest.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        guard size < 1_048_576 else { throw CaptionFailure.incompatible("manifest size") }
        let data = try Data(contentsOf: manifest)
        guard data.count < 1_048_576 else { throw CaptionFailure.incompatible("manifest size") }
        let hashes = try JSONDecoder().decode([String: String].self, from: data)
        let required = Set(["graph_config.json", "tokenizer.model", "tokenizer.vocab", "tokenizer_contract.json", "ios_contract.json"])
        guard required.isSubset(of: hashes.keys), hashes.count < 500 else {
            throw CaptionFailure.incompatible("manifest files")
        }
        var total: Int64 = 0, vision: Int64 = 0
        for (path, expected) in hashes {
            try Task.checkCancellation()
            let file = try safeFile(root, path)
            let size = Int64((try file.resourceValues(forKeys: [.fileSizeKey])).fileSize ?? 0)
            total += size
            guard total <= 3 * 1024 * 1024 * 1024, expected.count == 64,
                  try digest(file) == expected else { throw CaptionFailure.incompatible("hash: " + path) }
            if path.hasPrefix("vision.mlpackage/") { vision += size }
        }
        let spec = try JSONDecoder().decode(GraphSpec.self, from: Data(contentsOf: safeFile(root, "graph_config.json")))
        try spec.validate()
        for graph in spec.graphs.keys {
            let name = graph + ".mlpackage/Manifest.json"
            guard hashes[name] != nil else { throw CaptionFailure.incompatible("missing " + graph) }
            try validateGraphFiles(root, graph: graph, hashes: hashes)
        }
        let tokenizer = try JSONDecoder().decode(SentencePiece.self, from: Data(contentsOf: safeFile(root, "tokenizer_contract.json")))
        guard tokenizer.tokenizer_sha256 == hashes["tokenizer.model"],
              spec.tokenizer_hash == hashes["tokenizer.model"] else { throw CaptionFailure.incompatible("tokenizer hash") }
        try tokenizer.validate()
        let contract = try JSONDecoder().decode(IOSContract.self, from: Data(contentsOf: safeFile(root, "ios_contract.json")))
        guard contract.version == 1, contract.source_sha256 == spec.source_sha256,
              contract.precision == spec.precision, contract.raster_profile == "pillow_rgb_bicubic_antialias",
              (1...8).contains(contract.fixtures.count), vision > 0 else {
            throw CaptionFailure.incompatible("verification contract")
        }
        for fixture in contract.fixtures {
            guard [fixture.image, fixture.input, fixture.memory].allSatisfy({ hashes[$0] != nil }),
                  ["en","vi"].allSatisfy({ !(fixture.captions[$0] ?? "").isEmpty }) else {
                throw CaptionFailure.incompatible("incomplete fixture")
            }
        }
        let fingerprint = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        return ModelBundle(root: root, fingerprint: fingerprint, spec: spec, tokenizer: tokenizer,
                           contract: contract, visionBytes: vision, listedFiles: hashes.keys.sorted())
    }

    static func validateGraphFiles(_ root: URL, graph: String, hashes: [String: String]) throws {
        let path = root.appendingPathComponent(graph + ".mlpackage")
        guard let iterator = FileManager.default.enumerator(at: path, includingPropertiesForKeys: [.isRegularFileKey,.isSymbolicLinkKey]) else {
            throw CaptionFailure.incompatible("model directory")
        }
        for case let file as URL in iterator {
            let values = try file.resourceValues(forKeys: [.isRegularFileKey,.isSymbolicLinkKey])
            guard values.isSymbolicLink != true else { throw CaptionFailure.incompatible("model symlink") }
            if values.isRegularFile == true {
                // Foundation can enumerate /var paths as /private/var on macOS.
                let prefix = root.path + "/"
                let canonical = file.resolvingSymlinksInPath().path
                guard canonical.hasPrefix(prefix) else { throw CaptionFailure.incompatible("file outside bundle") }
                let relative = String(canonical.dropFirst(prefix.count))
                guard hashes[relative] != nil else { throw CaptionFailure.incompatible("unlisted model file") }
            }
        }
    }

    static func safeFile(_ root: URL, _ relative: String) throws -> URL {
        let parts = relative.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty, !relative.hasPrefix("/"), !relative.contains("\\"),
              parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else {
            throw CaptionFailure.incompatible("unsafe path")
        }
        var file = root
        for part in parts {
            file.appendPathComponent(String(part))
            let values = try file.resourceValues(forKeys: [.isSymbolicLinkKey])
            guard values.isSymbolicLink != true else { throw CaptionFailure.incompatible("symlink") }
        }
        let values = try file.resourceValues(forKeys: [.isRegularFileKey])
        guard values.isRegularFile == true, file.resolvingSymlinksInPath().path.hasPrefix(root.path+"/") else {
            throw CaptionFailure.incompatible("file outside bundle")
        }
        return file
    }

    static func digest(_ file: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hash = SHA256()
        while let chunk = try handle.read(upToCount: 1_048_576), !chunk.isEmpty {
            try Task.checkCancellation()
            hash.update(data: chunk)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    func floats(_ path: String, count: Int) throws -> [Float] {
        let data = try Data(contentsOf: Self.safeFile(root, path))
        guard data.count == count*4 else { throw CaptionFailure.incompatible("fixture tensor size") }
        return data.withUnsafeBytes { buffer in
            (0..<count).map { index in
                let bits = buffer.loadUnaligned(fromByteOffset: index*4, as: UInt32.self)
                return Float(bitPattern: UInt32(littleEndian: bits))
            }
        }
    }

    func check(_ actual: [Float], _ expected: [Float], absTol: Float, relTol: Float, what: String) throws -> Float {
        guard actual.count == expected.count else { throw CaptionFailure.parity(what+" shape") }
        var maximum: Float = 0
        for index in actual.indices {
            let delta = abs(actual[index]-expected[index])
            guard delta.isFinite, delta <= absTol + relTol * abs(expected[index]) else {
                throw CaptionFailure.parity("\(what) element \(index), delta \(delta)")
            }
            maximum = max(maximum, delta)
        }
        return maximum
    }
}
