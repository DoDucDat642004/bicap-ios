import Foundation

/// Decode-only implementation for the exported V6.3 SentencePiece profile.
struct SentencePiece: Decodable, Sendable {
    struct Piece: Decodable, Sendable {
        let piece: String
        let type: Int
    }

    struct DecodeCase: Decodable, Sendable {
        let ids: [Int]
        let text: String
    }
    let version: Int
    let tokenizer_sha256: String
    let special_ids: [Int]
    let unk_surface: String
    let pieces: [Piece]
    let decode_cases: [DecodeCase]

    func validate() throws {
        guard version == 1, special_ids == Array(0...5), pieces.count == Profile.vocab,
              pieces.prefix(6).map(\.piece) == ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<vi>"],
              pieces.prefix(6).map(\.type) == [3, 2, 3, 3, 4, 4],
              pieces.allSatisfy({ [1, 2, 3, 4, 6].contains($0.type) }),
              Set(pieces.filter { $0.type == 6 }.map(\.piece)) ==
                Set((0...255).map { String(format: "<0x%02X>", $0) }),
              decode_cases.count >= 10 else {
            throw CaptionFailure.incompatible("tokenizer profile")
        }
        for (index, fixture) in decode_cases.enumerated() {
            guard try decode(fixture.ids) == fixture.text else {
                throw CaptionFailure.parity("tokenizer fixture \(index)")
            }
        }
    }

    func caption(_ tokens: [Int]) throws -> String {
        guard tokens.count >= 2, tokens[0] == 2, [4, 5].contains(tokens[1]) else {
            throw CaptionFailure.incompatible("token prefix")
        }
        let text = try decode(Array(tokens.dropFirst(2).prefix { $0 != 3 }))
        guard !text.isEmpty else { throw CaptionFailure.parity("empty caption") }
        return text
    }

    func decode(_ tokens: [Int]) throws -> String {
        var text = ""
        var bytes: [UInt8] = []
        func flush() {
            text += Self.decodeBytes(bytes)
            bytes.removeAll(keepingCapacity: true)
        }
        for token in tokens {
            guard pieces.indices.contains(token) else { throw CaptionFailure.incompatible("token ID") }
            let p = pieces[token]
            if p.type == 6 {
                guard p.piece.count == 6, let byte = UInt8(p.piece.dropFirst(3).prefix(2), radix: 16) else {
                    throw CaptionFailure.incompatible("byte piece")
                }
                bytes.append(byte)
                continue
            }
            flush()
            switch p.type {
            case 1, 4: text += p.piece.replacingOccurrences(of: "▁", with: " ")
            case 2: text += unk_surface
            case 3: break
            default: throw CaptionFailure.incompatible("piece type")
            }
        }
        flush()
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// SentencePiece replaces invalid UTF-8 fallback bytes individually.
    static func decodeBytes(_ bytes: [UInt8]) -> String {
        var text = String.UnicodeScalarView()
        var i = 0
        while i < bytes.count {
            let first = Int(bytes[i])
            let length: Int
            switch first {
            case 0...127: length = 1
            case 194...223: length = 2
            case 224...239: length = 3
            case 240...244: length = 4
            default: length = 0
            }
            guard length > 0, i + length <= bytes.count else {
                text.append("\u{FFFD}")
                i += 1
                continue
            }
            var point = length == 1 ? first : first & (0x7f >> length)
            var valid = true
            for j in 1..<length {
                let byte = Int(bytes[i + j])
                if !(128...191).contains(byte) {
                    valid = false
                    break
                }
                point = (point << 6) | (byte & 63)
            }
            let minimum = [0, 0, 128, 2048, 65536][length]
            if valid, point >= minimum, let scalar = UnicodeScalar(point) {
                text.append(scalar)
                i += length
            } else {
                text.append("\u{FFFD}")
                i += 1
            }
        }
        return String(text)
    }
}
