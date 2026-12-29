import SwiftUI
import PhotosUI
import UniformTypeIdentifiers
import UIKit
import BiCapCore

struct ContentView: View {
    @StateObject private var model = CaptionViewModel()
    @State private var photo: PhotosPickerItem?
    @State private var photoLoadTask: Task<Void, Never>?
    @State private var showCamera = false
    @State private var showImporter = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    preview
                    HStack {
                        Button {
                            if UIImagePickerController.isSourceTypeAvailable(.camera) {
                                showCamera = true
                            } else {
                                model.report("Camera not available.")
                            }
                        } label: {
                            Label("Camera", systemImage: "camera")
                        }
                        .buttonStyle(.bordered)
                        PhotosPicker(selection: $photo, matching: .images) {
                            Label("Photos", systemImage: "photo.on.rectangle")
                        }
                        .buttonStyle(.bordered)
                    }
                    .disabled(model.busy)

                    Picker("Language", selection: $model.language) {
                        ForEach(CaptionLanguage.allCases) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .disabled(model.busy)
                    .accessibilityIdentifier("captionLanguage")
                    Picker("Inference", selection: $model.mode) {
                        Text("Online").tag(CaptionMode.online)
                        Text("Offline only").tag(CaptionMode.offline)
                    }
                    .pickerStyle(.segmented)
                    .disabled(model.busy)
                    .accessibilityIdentifier("captionMode")
                    if model.mode == .online {
                        TextField("https://server.example/caption", text: $model.endpoint)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled(true)
                            .keyboardType(.URL)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityLabel("Caption API endpoint")
                            .accessibilityIdentifier("captionEndpoint")
                            .disabled(model.busy)
                        #if DEBUG
                        if model.endpoint.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("http://") {
                            Text("Unencrypted HTTP: use trusted private Wi-Fi only.")
                                .font(.footnote).foregroundStyle(.orange)
                        }
                        #endif
                        Text("Photo is sent to the configured server when you tap Generate.")
                            .font(.footnote).foregroundStyle(.secondary)
                    } else {
                        Text("Photos stay on this device. Offline requires a verified model.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }

                    Button(action: model.generate) {
                        Label("Generate caption", systemImage: "text.bubble")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .accessibilityIdentifier("generateCaption")
                    .disabled(model.busy || model.image == nil || (model.mode == .offline && !model.offlineReady))

                    if let result = model.result {
                        VStack(alignment: .leading, spacing: 12) {
                            Text(result.text).font(.title3).textSelection(.enabled)
                                .accessibilityIdentifier("captionText")
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("\(result.mode == .online ? "Server inference" : "Device inference") · \(String(format: "%.2f", result.seconds)) s")
                                    if let elapsed = model.elapsed {
                                        Text("Total · \(String(format: "%.2f", elapsed)) s")
                                    }
                                }
                                .font(.footnote).foregroundStyle(.secondary)
                                Spacer()
                                Button(action: model.speak) { Label("Speak", systemImage: "speaker.wave.2") }
                                    .accessibilityIdentifier("speakCaption")
                            }
                        }
                        .padding()
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 14))
                    }
                    if model.busy {
                        HStack {
                            ProgressView()
                            Text(model.status).font(.footnote)
                            Spacer()
                            Button("Cancel", action: model.cancel)
                        }
                    } else {
                        Text(model.status).font(.footnote).foregroundStyle(.secondary)
                    }
                    Divider()
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Offline model").font(.headline)
                        Text(model.modelStatus).font(.footnote).foregroundStyle(.secondary)
                        Button("Import Core ML bundle") { showImporter = true }
                            .buttonStyle(.bordered).disabled(model.busy)
                        if model.hasSavedModel {
                            Button("Verify saved model", action: model.verifySavedModel)
                                .buttonStyle(.bordered).disabled(model.busy)
                        }
                    }
                }
                .padding(20)
            }
            .navigationTitle("BiCap")
            .sheet(isPresented: $showCamera) {
                CameraPicker { pickedImage in
                    showCamera = false
                    if let pickedImage {
                        model.setImage(pickedImage)
                    }
                }
                .ignoresSafeArea()
            }
            .fileImporter(isPresented: $showImporter, allowedContentTypes: [.folder]) { result in
                switch result {
                case .success(let url): model.importModel(url)
                case .failure(let error): model.report(error.localizedDescription)
                }
            }
            .onChange(of: photo) { item in
                photoLoadTask?.cancel()
                guard let item else { return }
                photoLoadTask = Task {
                    do {
                        let data = try await item.loadTransferable(type: Data.self)
                        guard !Task.isCancelled else { return }
                        if let data { model.setImageData(data) }
                    } catch is CancellationError {
                        return
                    } catch {
                        guard !Task.isCancelled else { return }
                        model.report(error.localizedDescription)
                    }
                }
            }
        }
    }

    private var preview: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 16).fill(Color(uiColor: .secondarySystemBackground))
            if let image = model.image {
                Image(uiImage: image).resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 16))
            } else {
                VStack(spacing: 12) {
                    Image(systemName: "photo").font(.system(size: 36, weight: .light))
                    Text("Capture or select a photo").font(.subheadline)
                }.foregroundStyle(.secondary)
            }
        }
        .frame(height: 250)
        .accessibilityLabel(model.image == nil ? "No image selected" : "Selected photo")
    }
}

private struct CameraPicker: UIViewControllerRepresentable {
    let completion: (UIImage?) -> Void
    func makeCoordinator() -> Coordinator { Coordinator(completion: completion) }
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let completion: (UIImage?) -> Void
        init(completion: @escaping (UIImage?) -> Void) { self.completion = completion }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { completion(nil) }
        func imagePickerController(_ picker: UIImagePickerController,
                                  didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            completion(info[.originalImage] as? UIImage)
        }
    }
}
