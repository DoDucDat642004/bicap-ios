import Foundation

public enum CaptionLanguage: String, CaseIterable, Codable, Sendable, Identifiable {
    case en, vi
    public var id: String { rawValue }
    public var label: String { self == .en ? "English" : "Tiếng Việt" }
    var token: Int { self == .en ? 4 : 5 }
}

public enum CaptionMode: String, CaseIterable, Sendable, Identifiable {
    case online, offline
    public var id: String { rawValue }
}

public enum CaptionFailure: LocalizedError, Equatable, Sendable {
    case invalidImage, invalidEndpoint, invalidResponse, network, server(Int)
    case unavailable, resourceLimit, incompatible(String), parity(String)

    public var errorDescription: String? {
        switch self {
        case .invalidImage: return "Select a valid image (up to 10 MB)."
        case .invalidEndpoint: return "Configure a valid /caption endpoint."
        case .invalidResponse: return "The server returned an incompatible response."
        case .network: return "Cannot reach the caption server."
        case .server(let code): return "Caption server returned HTTP \(code)."
        case .unavailable: return "Import and verify a compatible offline model first."
        case .resourceLimit: return "Insufficient available process memory for this model."
        case .incompatible(let detail): return "Incompatible model: \(detail)"
        case .parity(let detail): return "Model verification failed: \(detail)"
        }
    }
}

public struct CaptionResult: Equatable, Sendable {
    public let text: String
    public let seconds: Double
    public let mode: CaptionMode
    public init(text: String, seconds: Double, mode: CaptionMode) {
        self.text = text
        self.seconds = seconds
        self.mode = mode
    }
}

public protocol CaptionService: Sendable {
    func caption(_ image: Data, language: CaptionLanguage) async throws -> CaptionResult
}

/// Routing is explicit. Offline never makes a remote request, including on failure.
public struct CaptionRepository: Sendable {
    public let online: any CaptionService
    public let offline: any CaptionService

    public init(online: any CaptionService, offline: any CaptionService) {
        self.online = online
        self.offline = offline
    }

    public func caption(_ image: Data, language: CaptionLanguage, mode: CaptionMode) async throws -> CaptionResult {
        guard !image.isEmpty, image.count <= 10 * 1024 * 1024 else { throw CaptionFailure.invalidImage }
        try Task.checkCancellation()
        switch mode {
        case .online: return try await online.caption(image, language: language)
        case .offline: return try await offline.caption(image, language: language)
        }
    }
}

public struct RemoteCaptionService: CaptionService {
    let endpoint: URL?
    public init(endpoint: String, allowLocalHTTP: Bool = false) {
        self.endpoint = Self.validatedEndpoint(endpoint, allowLocalHTTP: allowLocalHTTP)
    }

    private static func isValidCaptionPath(_ path: String) -> Bool {
        guard path.hasPrefix("/"), !path.contains("//"), !path.contains("\\") else { return false }
        let segments = path.split(separator: "/", omittingEmptySubsequences: false).dropFirst()
        guard let last = segments.last, last == "caption",
              segments.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else {
            return false
        }
        return true
    }

    public static func validatedEndpoint(_ text: String, allowLocalHTTP: Bool = false) -> URL? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.contains("\\"),
              let parts = URLComponents(string: trimmed),
              let host = parts.host, !host.isEmpty,
              isValidCaptionPath(parts.path), parts.user == nil, parts.password == nil,
              parts.query == nil, parts.fragment == nil else { return nil }
        if parts.scheme == "https" { return parts.url }
        guard allowLocalHTTP, parts.scheme == "http", isPrivateHost(host) else { return nil }
        return parts.url
    }

    private static func isPrivateHost(_ host: String) -> Bool {
        if host == "localhost" || host == "127.0.0.1" || host == "::1" || host.hasSuffix(".local") { return true }
        let values = host.split(separator: ".").compactMap { UInt8($0) }
        guard values.count == 4, host.split(separator: ".").count == 4 else { return false }
        return values[0] == 10 || (values[0] == 192 && values[1] == 168) ||
            (values[0] == 172 && (16...31).contains(values[1]))
    }

    private final class NoRedirect: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        func urlSession(_ session: URLSession, task: URLSessionTask,
                        willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }

    public func caption(_ image: Data, language: CaptionLanguage) async throws -> CaptionResult {
        guard let endpoint else { throw CaptionFailure.invalidEndpoint }
        guard !image.isEmpty, image.count <= 10 * 1024 * 1024 else { throw CaptionFailure.invalidImage }
        let boundary = "BiCap-\(UUID().uuidString)"
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.timeoutInterval = 120
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        var body = Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"image\"; filename=\"photo.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".utf8)
        body.append(image)
        body.append(Data("\r\n--\(boundary)\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n\(language.rawValue)\r\n--\(boundary)--\r\n".utf8))
        request.httpBody = body
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForResource = 150
        configuration.httpCookieStorage = nil
        configuration.urlCache = nil
        let session = URLSession(configuration: configuration, delegate: NoRedirect(), delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        do {
            let (data, response) = try await session.data(for: request)
            guard let response = response as? HTTPURLResponse else { throw CaptionFailure.invalidResponse }
            if [400, 413].contains(response.statusCode) { throw CaptionFailure.invalidImage }
            guard (200..<300).contains(response.statusCode) else { throw CaptionFailure.server(response.statusCode) }
            return try Self.parse(data, language: language)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as CaptionFailure {
            throw error
        } catch {
            if Task.isCancelled { throw CancellationError() }
            throw CaptionFailure.network
        }
    }

    static func parse(_ data: Data, language: CaptionLanguage) throws -> CaptionResult {
        struct Response: Decodable {
            let api_version: String
            let captions: [String: String]
            let seconds: Double
        }
        guard data.count <= 1_048_576,
              let response = try? JSONDecoder().decode(Response.self, from: data),
              response.api_version == "1", response.seconds.isFinite, response.seconds >= 0,
              let text = response.captions[language.rawValue],
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw CaptionFailure.invalidResponse
        }
        return CaptionResult(text: text, seconds: response.seconds, mode: .online)
    }
}
