import SwiftUI
import PhotosUI
import AVFoundation

struct ContentView: View {
    @State private var trackingMode = false
    @State private var photoItem: PhotosPickerItem?
    @State private var showPhotos = false
    @State private var showCamera = false
    @State private var image: UIImage?
    @State private var imageID = UUID()
    @State private var box: CGRect?
    @State private var mask: CGImage?
    @State private var busy = false
    @State private var benchmarking = false
    @State private var benchmarkComplete = false
    @State private var benchmarkTask: Task<Void, Never>?
    @State private var errorMessage: String?
    @State private var operationID = UUID()
    @State private var service = LightHQSAMService()

    var body: some View {
        VStack(spacing: 20) {
            HStack {
                Menu {
                    Menu("Light HQ-SAM") {
                        Button("Upload photo", systemImage: "photo") { choosePhoto() }
                        Button("Take photo", systemImage: "camera") { takePhoto() }
                    }
                    Button("EfficientViT-SAM + DeAOT-T") {
                        restart()
                        trackingMode = true
                    }
                } label: {
                    Label(trackingMode ? "EfficientViT-SAM + DeAOT-T" : "Light HQ-SAM", systemImage: "chevron.down")
                        .font(.headline)
                }
                Spacer()
                Button("Restart", systemImage: "arrow.counterclockwise", action: restart)
                    .labelStyle(.iconOnly)
                    .accessibilityLabel("Restart")
            }
            .padding(.horizontal)

            if trackingMode {
                TrackingDemoView()
            } else if let image {
                PhotoCanvas(image: image, mask: mask, box: $box) { mask = nil }
                    .allowsHitTesting(!busy)
            } else {
                ContentUnavailableView("Choose a photo", systemImage: "viewfinder",
                                       description: Text("Open Light HQ-SAM at the top left, then upload or take a photo."))
                    .frame(maxHeight: .infinity)
            }

            if !trackingMode {
                InstructionBar(trackingMode: trackingMode, hasImage: image != nil,
                           hasBox: box != nil, hasMask: mask != nil, busy: busy,
                           benchmarking: benchmarking, benchmarkComplete: benchmarkComplete,
                           run: runSegmentation, benchmark: runBenchmark,
                           clear: { box = nil; mask = nil })
            }
        }
        .onDisappear { benchmarkTask?.cancel() }
        .padding(.vertical)
        .background(Color(.systemGroupedBackground))
        .photosPicker(isPresented: $showPhotos, selection: $photoItem, matching: .images)
        .task(id: photoItem) {
            guard let photoItem else { return }
            let token = UUID()
            operationID = token
            busy = true
            do {
                guard let data = try await photoItem.loadTransferable(type: Data.self),
                      let loaded = UIImage(data: data) else { throw SAMError.invalidImage }
                guard !Task.isCancelled, operationID == token else { return }
                setPhoto(loaded)
            } catch {
                guard !Task.isCancelled, operationID == token else { return }
                errorMessage = error.localizedDescription
            }
            if operationID == token { busy = false }
        }
        .fullScreenCover(isPresented: $showCamera) {
            CameraPicker { captured in
                showCamera = false
                if let captured { setPhoto(captured) }
            }
            .ignoresSafeArea()
        }
        .alert("Unable to continue", isPresented: Binding(get: { errorMessage != nil },
                                                        set: { if !$0 { errorMessage = nil } })) {
            Button("OK", role: .cancel) { errorMessage = nil }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    private func choosePhoto() {
        trackingMode = false
        showPhotos = true
    }

    private func takePhoto() {
        trackingMode = false
        guard UIImagePickerController.isSourceTypeAvailable(.camera) else {
            errorMessage = "A camera is not available on this device. Choose Upload photo instead."
            return
        }
        Task {
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            if granted { showCamera = true }
            else { errorMessage = "Allow camera access in Settings to take a photo, or choose Upload photo." }
        }
    }

    private func setPhoto(_ photo: UIImage) {
        benchmarkTask?.cancel()
        benchmarking = false
        benchmarkComplete = false
        operationID = UUID()
        image = photo
        imageID = UUID()
        box = nil
        mask = nil
        busy = false
    }

    private func restart() {
        benchmarkTask?.cancel()
        benchmarking = false
        benchmarkComplete = false
        operationID = UUID()
        image = nil
        imageID = UUID()
        box = nil
        mask = nil
        photoItem = nil
        busy = false
        errorMessage = nil
        Task { await service.clearCache() }
    }

    private func runBenchmark() {
        guard let image, let box, !busy else { return }
        let token = UUID()
        operationID = token
        busy = true
        benchmarking = true
        benchmarkComplete = false
        benchmarkTask = Task {
            do {
                try await service.benchmark(image: image, box: box)
                guard operationID == token, !Task.isCancelled else { return }
                benchmarkComplete = true
            } catch is CancellationError {
                // Restart or changing photos cancels between synchronous predictions.
            } catch {
                guard operationID == token else { return }
                errorMessage = error.localizedDescription
            }
            if operationID == token {
                busy = false
                benchmarking = false
                benchmarkTask = nil
            }
        }
    }

    private func runSegmentation() {
        guard let image, let box, !busy else { return }
        let token = UUID()
        operationID = token
        let currentImageID = imageID
        busy = true
        Task {
            do {
                let result = try await service.segment(image: image, imageID: currentImageID, box: box)
                guard operationID == token else { return }
                mask = result
            } catch {
                guard operationID == token else { return }
                errorMessage = error.localizedDescription
            }
            if operationID == token { busy = false }
        }
    }
}

struct PhotoCanvas: View {
    let image: UIImage
    let mask: CGImage?
    @Binding var box: CGRect?
    var savedBoxes: [CGRect] = []
    let selectionChanged: () -> Void

    var body: some View {
        GeometryReader { geometry in
            let scale = min(geometry.size.width / image.size.width, geometry.size.height / image.size.height)
            let size = CGSize(width: image.size.width * scale, height: image.size.height * scale)
            ZStack {
                Image(uiImage: image).resizable()
                if let mask {
                    Image(decorative: mask, scale: 1).resizable()
                }
                ForEach(savedBoxes.indices, id: \.self) { index in
                    let saved = savedBoxes[index]
                    Rectangle().stroke(.green, lineWidth: 2)
                        .frame(width: saved.width * size.width, height: saved.height * size.height)
                        .position(x: saved.midX * size.width, y: saved.midY * size.height)
                }
                if let box {
                    Rectangle()
                        .fill(.yellow.opacity(0.12))
                        .overlay(Rectangle().stroke(.yellow, lineWidth: 3))
                        .frame(width: box.width * size.width, height: box.height * size.height)
                        .position(x: box.midX * size.width, y: box.midY * size.height)
                }
            }
            .frame(width: size.width, height: size.height)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 3)
                .onChanged { value in
                    let start = normalized(value.startLocation, size: size)
                    let end = normalized(value.location, size: size)
                    box = CGRect(x: min(start.x, end.x), y: min(start.y, end.y),
                                 width: abs(end.x - start.x), height: abs(end.y - start.y))
                    selectionChanged()
                }
                .onEnded { _ in
                    if let selected = box, selected.width * size.width < 8 || selected.height * size.height < 8 {
                        box = nil
                    }
                })
            .accessibilityLabel("Photo for segmentation")
            .accessibilityHint("Drag around the object to select a bounding box.")
            .position(x: geometry.size.width / 2, y: geometry.size.height / 2)
        }
        .padding(.horizontal)
    }

    private func normalized(_ point: CGPoint, size: CGSize) -> CGPoint {
        CGPoint(x: min(1, max(0, point.x / size.width)), y: min(1, max(0, point.y / size.height)))
    }
}

private struct InstructionBar: View {
    let trackingMode: Bool
    let hasImage: Bool
    let hasBox: Bool
    let hasMask: Bool
    let busy: Bool
    let benchmarking: Bool
    let benchmarkComplete: Bool
    let run: () -> Void
    let benchmark: () -> Void
    let clear: () -> Void

    var body: some View {
        VStack(spacing: 12) {
            if benchmarking {
                ProgressView("Benchmarking CPU and GPU…")
                Text("5 warmups + 30 runs per configuration. Results print in Xcode’s console.")
            } else if busy {
                ProgressView("Processing photo…")
            } else if trackingMode {
                Text("Photo segmentation is available in Light HQ-SAM mode.")
            } else if !hasImage {
                Text("Select Light HQ-SAM → Upload photo or Take photo to begin.")
            } else if !hasBox {
                Text("Drag a box around the object you want to segment.")
            } else if hasMask {
                Text("Draw another box to segment a different object.")
            } else {
                Text("Ready to segment. Draw again to replace the box.")
            }
            if hasImage && !trackingMode {
                Button("Run Light HQ-SAM", systemImage: "sparkles", action: run)
                    .buttonStyle(.borderedProminent)
                    .disabled(!hasBox || busy)
                Button("Benchmark (30 runs)", systemImage: "stopwatch", action: benchmark)
                    .buttonStyle(.bordered)
                    .disabled(!hasBox || busy)
                if benchmarkComplete {
                    Text("Benchmark complete. See Xcode’s console for both reports.")
                        .font(.caption)
                }
                Button("Clear selection", action: clear)
                    .disabled(!hasBox || busy)
            }
        }
        .font(.subheadline)
        .multilineTextAlignment(.center)
        .frame(maxWidth: .infinity)
        .padding()
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 20))
        .padding(.horizontal)
    }
}

private struct CameraPicker: UIViewControllerRepresentable {
    let completion: (UIImage?) -> Void

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let controller = UIImagePickerController()
        controller.sourceType = .camera
        controller.delegate = context.coordinator
        return controller
    }

    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(completion: completion) }

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let completion: (UIImage?) -> Void

        init(completion: @escaping (UIImage?) -> Void) { self.completion = completion }

        func imagePickerController(_ picker: UIImagePickerController,
                                   didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            completion(info[.originalImage] as? UIImage)
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { completion(nil) }
    }
}

#Preview {
    ContentView()
}
