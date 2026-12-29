import SwiftUI
import UIKit
import AVFoundation
import BiCapCore

@MainActor
final class CaptionViewModel: ObservableObject {
    @Published var language: CaptionLanguage = .en
    @Published var mode: CaptionMode = .online
    @Published var endpoint: String = UserDefaults.standard.string(forKey: "captionEndpoint") ?? ""
    @Published private(set) var image: UIImage?
    @Published private(set) var result: CaptionResult?
    @Published private(set) var elapsed: Double?
    @Published private(set) var busy = false
    @Published private(set) var status = "Choose an image."
    @Published private(set) var modelStatus = "No verified offline model"
    @Published private(set) var offlineReady = false
    private let offline = OfflineCaptionService()
    private let speech = AVSpeechSynthesizer()
    private var resultLanguage: CaptionLanguage = .en
    private var jpeg: Data?
    private var job: Task<Void, Never>?

    var hasSavedModel: Bool { UserDefaults.standard.string(forKey: "biCapModelFolder") != nil }

    private var modelParent: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("BiCapModels", isDirectory: true)
    }

    func setImage(_ original: UIImage) {
        guard !busy, original.size.width > 0, original.size.height > 0 else { return }
        let ratio = min(1, 1280/max(original.size.width, original.size.height))
        let size = CGSize(width: max(1, original.size.width*ratio), height: max(1, original.size.height*ratio))
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let normalized = UIGraphicsImageRenderer(size: size, format: format).image { _ in
            original.draw(in: CGRect(origin: .zero, size: size))
        }
        guard let data = normalized.jpegData(compressionQuality: 0.9) else {
            status = "Could not encode image."
            return
        }
        image = normalized
        jpeg = data
        result = nil
        elapsed = nil
        status = "Image ready."
    }

    func setImageData(_ data: Data) {
        guard let decoded = UIImage(data: data) else {
            status = "Could not decode image."
            return
        }
        setImage(decoded)
    }

    func report(_ message: String) { status = message }

    func generate() {
        guard !busy, let jpeg else { return }
        UserDefaults.standard.set(endpoint, forKey: "captionEndpoint")
        #if DEBUG
        let allowLocalHTTP = true
        #else
        let allowLocalHTTP = false
        #endif
        let repository = CaptionRepository(online: RemoteCaptionService(endpoint: endpoint,
            allowLocalHTTP: allowLocalHTTP), offline: offline)
        let language = language, mode = mode
        result = nil
        elapsed = nil
        busy = true
        status = mode == .offline ? "Running on device…" : "Waiting for server…"
        job = Task {
            defer {
                busy = false
                job = nil
            }
            do {
                let started = ProcessInfo.processInfo.systemUptime
                let caption = try await repository.caption(jpeg, language: language, mode: mode)
                try Task.checkCancellation()
                resultLanguage = language
                result = caption
                elapsed = ProcessInfo.processInfo.systemUptime - started
                status = "Caption ready."
            } catch is CancellationError {
                status = "Cancelled."
            } catch {
                status = error.localizedDescription
            }
        }
    }

    func importModel(_ url: URL) {
        guard !busy else { return }
        busy = true
        offlineReady = false
        modelStatus = "Checking model and real-image fixtures…"
        job = Task {
            let accessed = url.startAccessingSecurityScopedResource()
            defer {
                if accessed { url.stopAccessingSecurityScopedResource() }
                busy = false
                job = nil
            }
            do {
                let (local, report) = try await offline.importAndVerify(source: url, parent: modelParent)
                UserDefaults.standard.set(local.lastPathComponent, forKey: "biCapModelFolder")
                accept(report)
            } catch is CancellationError {
                modelStatus = "Verification cancelled."
            } catch {
                modelStatus = error.localizedDescription
            }
        }
    }

    func verifySavedModel() {
        guard !busy, let folder = UserDefaults.standard.string(forKey: "biCapModelFolder"),
              UUID(uuidString: folder) != nil else { return }
        busy = true
        offlineReady = false
        modelStatus = "Verifying saved model…"
        job = Task {
            defer {
                busy = false
                job = nil
            }
            do {
                let report = try await offline.verify(directory: modelParent.appendingPathComponent(folder))
                accept(report)
            } catch is CancellationError {
                modelStatus = "Verification cancelled."
            } catch {
                modelStatus = error.localizedDescription
            }
        }
    }

    private func accept(_ report: VerificationReport) {
        offlineReady = true
        modelStatus = "\(report.precision.uppercased()) verified · \(report.images) image(s) · \(String(format: "%.1f", report.seconds)) s"
    }

    func speak() {
        guard let result else { return }
        speech.stopSpeaking(at: .immediate)
        let utterance = AVSpeechUtterance(string: result.text)
        utterance.voice = AVSpeechSynthesisVoice(language: resultLanguage == .vi ? "vi-VN" : "en-US")
        speech.speak(utterance)
    }

    func cancel() { job?.cancel() }
}
