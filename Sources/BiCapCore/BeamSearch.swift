import Foundation

enum Profile {
    static let imageSize = 384, memory = 344, width = 512
    static let layers = 4, heads = 8, headDim = 64
    static let beam = 3, length = 48, vocab = 8000
    static let alpha: Float = 0.7
    static let imageShape = [1, 3, imageSize, imageSize]
    static let memoryShape = [1, memory, width]
    static let crossShape = [layers, 1, heads, memory, headDim]
    static let selfShape = [layers, beam, heads, length, headDim]
    static let logitsShape = [beam, vocab]
    static let selfSize = selfShape.reduce(1, *)
}

struct DecoderStep {
    let logits: [Float]
    let key: [Float]
    let value: [Float]
}

enum BeamSearch {
    private struct Candidate {
        let parent: Int, token: Int
        let score: Float, rank: Float
    }

    static func decode(language: CaptionLanguage, allowed: [Bool],
                       step: ([Int32], Int32, [Float], [Float]) throws -> DecoderStep) throws -> [Int] {
        let beam = Profile.beam, vocab = Profile.vocab
        guard allowed.count == vocab, allowed[3] else { throw CaptionFailure.incompatible("vocabulary mask") }
        var sequence = Array(repeating: [2, language.token], count: beam)
        var scores: [Float] = [0, -.infinity, -.infinity]
        var lengths = Array(repeating: 0, count: beam)
        var done = Array(repeating: false, count: beam)
        let zeros = Array(repeating: Float.zero, count: Profile.selfSize)
        var cache = try step(Array(repeating: 2, count: beam), 0, zeros, zeros)
        for t in 0..<(Profile.length - 2) {
            try Task.checkCancellation()
            let lastTokens = try sequence.map { tokens -> Int32 in
                guard let last = tokens.last else { throw CaptionFailure.incompatible("empty beam sequence") }
                return Int32(last)
            }
            cache = try step(lastTokens, Int32(t + 1), cache.key, cache.value)
            guard cache.logits.count == beam * vocab else { throw CaptionFailure.incompatible("logit shape") }
            let newLengths = lengths.indices.map { lengths[$0] + (done[$0] ? 0 : 1) }
            var winners: [Candidate] = []
            for parent in 0..<beam {
                guard scores[parent].isFinite else { continue }
                let probability = done[parent] ? [] : try logSoftmax(cache.logits, parent: parent, allowed: allowed)
                let penalty = lengthPenalty(newLengths[parent])
                for token in 0..<vocab {
                    let p: Float
                    if done[parent] {
                        p = token == 3 ? 0 : -.infinity
                    } else if !allowed[token] || (token < 6 && token != 3) || (t == Profile.length - 3 && token != 3) {
                        p = -.infinity
                    } else {
                        p = probability[token]
                    }
                    let score = scores[parent] + p
                    guard score.isFinite else { continue }
                    let rank = score / penalty
                    let index = winners.firstIndex {
                        rank > $0.rank || (rank == $0.rank && parent*vocab+token < $0.parent*vocab+$0.token)
                    } ?? winners.count
                    if index < beam {
                        winners.insert(Candidate(parent: parent, token: token, score: score, rank: rank), at: index)
                        if winners.count > beam { winners.removeLast() }
                    }
                }
            }
            guard winners.count == beam else { throw CaptionFailure.parity("insufficient beam candidates") }
            let parents = winners.map(\.parent)
            sequence = winners.map { sequence[$0.parent] + [$0.token] }
            scores = winners.map(\.score)
            lengths = parents.map { newLengths[$0] }
            done = winners.map { done[$0.parent] || $0.token == 3 }
            if done.allSatisfy({ $0 }) { break }
            cache = try DecoderStep(logits: [], key: reorder(cache.key, parents: parents),
                                    value: reorder(cache.value, parents: parents))
        }
        guard let best = scores.indices.max(by: {
            scores[$0] / lengthPenalty(lengths[$0]) < scores[$1] / lengthPenalty(lengths[$1])
        }) else {
            throw CaptionFailure.parity("no finished beam")
        }
        return sequence[best]
    }

    static func reorder(_ cache: [Float], parents: [Int]) throws -> [Float] {
        guard cache.count == Profile.selfSize, parents.count == Profile.beam,
              parents.allSatisfy({ (0..<Profile.beam).contains($0) }) else {
            throw CaptionFailure.incompatible("self cache")
        }
        let stride = Profile.heads*Profile.length*Profile.headDim
        var output = Array(repeating: Float.zero, count: cache.count)
        output.withUnsafeMutableBufferPointer { target in
            cache.withUnsafeBufferPointer { source in
                for layer in 0..<Profile.layers {
                    for (beam, parent) in parents.enumerated() {
                        let from = (layer*Profile.beam+parent)*stride
                        let to = (layer*Profile.beam+beam)*stride
                        target.baseAddress!.advanced(by: to).update(from: source.baseAddress!.advanced(by: from), count: stride)
                    }
                }
            }
        }
        return output
    }

    static func logSoftmax(_ logits: [Float], parent: Int, allowed: [Bool]) throws -> [Float] {
        let offset = parent * Profile.vocab
        var maximum = -Float.infinity
        for id in allowed.indices where allowed[id] {
            let value = logits[offset+id]
            guard !value.isNaN, value != .infinity else { throw CaptionFailure.parity("nonfinite logits") }
            maximum = max(maximum, value)
        }
        guard maximum.isFinite else { throw CaptionFailure.parity("empty vocabulary") }
        var sum = 0.0
        for id in allowed.indices where allowed[id] { sum += exp(Double(logits[offset+id]-maximum)) }
        let normalizer = Float(log(sum))
        return allowed.indices.map { allowed[$0] ? logits[offset+$0]-maximum-normalizer : -.infinity }
    }

    private static func lengthPenalty(_ length: Int) -> Float {
        pow((5 + Float(max(1, length))) / 6, Profile.alpha)
    }
}
