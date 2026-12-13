import SwiftUI
import PhotosUI
import AVFoundation

struct ContentView: View {
    private enum Workspace: Hashable { case tracking, photo }

    @State private var workspace = Workspace.tracking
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
    @State private var encoderBenchmarkProgress: EncoderBenchmarkProgress?
    @State private var encoderBenchmarkReport: EncoderBenchmarkReport?
    @State private var errorMessage: String?
    @State private var operationID = UUID()
    @State private var service = LightHQSAMService()

    var body: some View {
        TabView(selection: $workspace) {
            TrackingDemoView()
                .tabItem { Label("Tracking", systemImage: "viewfinder") }
                .tag(Workspace.tracking)

            photoWorkspace
                .tabItem { Label("Photo", systemImage: "photo") }
                .tag(Workspace.photo)
        }
        .tint(WorkspaceTheme.accent)
        .preferredColorScheme(.dark)
        .onChange(of: workspace) { _, selection in
            if selection == .tracking { restart() }
        }
        .onDisappear { benchmarkTask?.cancel() }
        .task(id: encoderBenchmarkProgress?.id) {
            guard let progress = encoderBenchmarkProgress, !progress.isStopping else { return }
            do {
                try await Task.sleep(for: .seconds(120))
            } catch {
                return
            }
            guard !Task.isCancelled, encoderBenchmarkProgress?.id == progress.id else { return }
            let stage = progress.message
            errorMessage = "No progress for 2 minutes at \(stage). Cancellation was requested. If Core ML is still waiting, stop the app in Xcode and relaunch it."
            cancelEncoderBenchmark()
        }
        .sheet(item: $encoderBenchmarkReport) { report in
            EncoderBenchmarkResultsView(report: report)
        }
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

    private var photoWorkspace: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Photo segmentation").font(.largeTitle.bold())
                    Text("Light HQ-SAM").font(.subheadline).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                if image != nil {
                    Menu {
                        Button("Upload photo", systemImage: "photo", action: choosePhoto)
                        Button("Take photo", systemImage: "camera", action: takePhoto)
                        Button("Reset photo", systemImage: "arrow.counterclockwise", action: restart)
                    } label: {
                        Image(systemName: "ellipsis")
                            .font(.title3.weight(.semibold))
                            .frame(width: 44, height: 44)
                            .background(WorkspaceTheme.surface, in: Circle())
                    }
                    .accessibilityLabel("Photo options")
                }
            }
            .padding(.horizontal, 20)

            if let image {
                PhotoCanvas(image: image, mask: mask, box: $box) { mask = nil }
                    .allowsHitTesting(!busy)
                    .background(WorkspaceTheme.surface, in: RoundedRectangle(cornerRadius: 22))
                    .padding(.horizontal, 20)

                InstructionBar(hasBox: box != nil, hasMask: mask != nil, busy: busy,
                               benchmarking: benchmarking, benchmarkComplete: benchmarkComplete,
                               encoderBenchmarkProgress: encoderBenchmarkProgress,
                               run: runSegmentation, benchmark: runBenchmark,
                               benchmarkEncoders: runEncoderBenchmark,
                               cancelEncoderBenchmark: cancelEncoderBenchmark,
                               clear: { box = nil; mask = nil })
                    .padding(.horizontal, 20)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        VStack(alignment: .leading, spacing: 12) {
                            Image(systemName: "photo.on.rectangle.angled")
                                .font(.system(size: 36, weight: .light))
                                .foregroundStyle(WorkspaceTheme.accent)
                                .accessibilityHidden(true)
                            Text("Choose a photo").font(.title2.bold())
                            Text("Draw a box around an object to generate its mask.")
                                .foregroundStyle(.secondary)
                        }
                        .workspacePanel()
                        Button(action: choosePhoto) {
                            WorkspaceAction(title: "Upload photo", detail: "Choose from your library", icon: "photo")
                        }
                        .buttonStyle(.plain)
                        Button(action: takePhoto) {
                            WorkspaceAction(title: "Take photo", detail: "Capture an image with the camera", icon: "camera")
                        }
                        .buttonStyle(.plain)
                        if busy { ProgressView("Opening photo…").padding(8) }
                    }
                    .padding(.horizontal, 20)
                    .padding(.bottom, 20)
                }
            }
        }
        .padding(.vertical, 12)
        .frame(maxWidth: 680, maxHeight: .infinity, alignment: .top)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(WorkspaceTheme.background.ignoresSafeArea())
        .toolbarBackground(WorkspaceTheme.background, for: .tabBar)
        .toolbarBackground(.visible, for: .tabBar)
    }

    private func choosePhoto() {
        showPhotos = true
    }

    private func takePhoto() {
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
        encoderBenchmarkProgress = nil
        encoderBenchmarkReport = nil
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
        encoderBenchmarkProgress = nil
        encoderBenchmarkReport = nil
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

    private func runEncoderBenchmark(_ family: EncoderBenchmarkFamily, _ compute: EncoderBenchmarkCompute, _ quick: Bool) {
        guard let image, !busy else { return }
        let token = UUID()
        operationID = token
        busy = true
        encoderBenchmarkProgress = EncoderBenchmarkProgress(message: "Preparing photo…")
        benchmarkComplete = false
        benchmarkTask = Task {
            defer {
                if operationID == token {
                    busy = false
                    encoderBenchmarkProgress = nil
                    benchmarkTask = nil
                }
            }
            do {
                let report = try await service.benchmarkEncoderVariants(image: image, family: family,
                                                                        compute: compute, quick: quick) { status in
                    guard operationID == token, !Task.isCancelled else { return }
                    encoderBenchmarkProgress = EncoderBenchmarkProgress(message: status)
                }
                guard operationID == token, !Task.isCancelled else { return }
                encoderBenchmarkReport = report
            } catch is CancellationError {
                // A canceled run does not present partial results.
            } catch {
                guard operationID == token else { return }
                let stage = encoderBenchmarkProgress?.message ?? "Encoder benchmark"
                errorMessage = "\(compute.title) · \(stage)\n\(error.localizedDescription)"
            }
        }
    }

    private func cancelEncoderBenchmark() {
        benchmarkTask?.cancel()
        encoderBenchmarkProgress = EncoderBenchmarkProgress(
            message: "Stopping after the current Core ML call…", isStopping: true
        )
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

private struct EncoderBenchmarkProgress {
    let message: String
    var isStopping = false
    let id = UUID()
    let startedAt = Date()
}

private struct InstructionBar: View {
    let hasBox: Bool
    let hasMask: Bool
    let busy: Bool
    let benchmarking: Bool
    let benchmarkComplete: Bool
    let encoderBenchmarkProgress: EncoderBenchmarkProgress?
    let run: () -> Void
    let benchmark: () -> Void
    let benchmarkEncoders: (EncoderBenchmarkFamily, EncoderBenchmarkCompute, Bool) -> Void
    let cancelEncoderBenchmark: () -> Void
    let clear: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let encoderBenchmarkProgress {
                ProgressView(encoderBenchmarkProgress.message)
                TimelineView(.periodic(from: encoderBenchmarkProgress.startedAt, by: 1)) { context in
                    let elapsed = max(0, Int(context.date.timeIntervalSince(encoderBenchmarkProgress.startedAt)))
                    Text("\(elapsed) s since last update").monospacedDigit().foregroundStyle(.secondary)
                }
                Button("Cancel benchmark", action: cancelEncoderBenchmark)
                    .disabled(encoderBenchmarkProgress.isStopping)
            } else if benchmarking {
                ProgressView("Benchmarking CPU and GPU…")
                Text("5 warmups and 30 runs per configuration. Results appear in Xcode’s console.")
                    .foregroundStyle(.secondary)
            } else if busy {
                ProgressView("Processing photo…")
            } else if !hasBox {
                Text("Drag a box around the object.")
            } else if hasMask {
                Text("Draw another box to change the selection.")
            } else {
                Text("Selection ready.")
            }
            Button("Segment object", systemImage: "sparkles", action: run)
                .buttonStyle(WorkspacePrimaryButton())
                .disabled(!hasBox || busy)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { secondaryActions }
                VStack(alignment: .leading, spacing: 6) { secondaryActions }
            }
            if benchmarkComplete {
                Text("Benchmark complete. See Xcode’s console for both reports.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .font(.subheadline)
        .workspacePanel()
    }

    @ViewBuilder private var secondaryActions: some View {
        Menu {
            ForEach(EncoderBenchmarkFamily.allCases, id: \.self) { family in
                Menu(family.title) {
                    Button("Quick encoder check (All)") { benchmarkEncoders(family, .all, true) }
                    Button("Quick encoder check (CPU + GPU)") { benchmarkEncoders(family, .cpuAndGPU, true) }
                    Button("Quick encoder check (CPU + Neural Engine)") {
                        benchmarkEncoders(family, .cpuAndNeuralEngine, true)
                    }
                    Button("Quick encoder check (CPU only)") { benchmarkEncoders(family, .cpuOnly, true) }
                    Button("Compare encoders (All)") { benchmarkEncoders(family, .all, false) }
                    Button("Compare encoders (CPU + GPU)") { benchmarkEncoders(family, .cpuAndGPU, false) }
                    Button("Compare encoders (CPU only)") { benchmarkEncoders(family, .cpuOnly, false) }
                }
            }
            Button("Benchmark photo segmentation", action: benchmark)
                .disabled(!hasBox)
        } label: {
            Label("Benchmark", systemImage: "stopwatch")
        }
        .buttonStyle(.bordered)
        .disabled(busy)
        Button("Clear selection", action: clear)
            .buttonStyle(.bordered)
            .disabled(!hasBox || busy)
    }
}

private struct EncoderBenchmarkResultsView: View {
    @Environment(\.dismiss) private var dismiss
    let report: EncoderBenchmarkReport

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(report.results) { result in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(result.name).font(.headline)
                            Text("Median \(result.medianMs.formatted(.number.precision(.fractionLength(2)))) ms · p95 \(result.p95Ms.formatted(.number.precision(.fractionLength(2)))) ms")
                                .monospacedDigit()
                            Text("Load \(result.loadMs.formatted(.number.precision(.fractionLength(2)))) ms · First prediction \(result.firstPredictionMs.formatted(.number.precision(.fractionLength(2)))) ms")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }
                        .padding(.vertical, 2)
                    }
                } header: {
                    Text("\(report.family) · \(report.compute)")
                } footer: {
                    Text("\(report.warmups) warm-ups and \(report.iterations) timed predictions per encoder using the same photo.")
                }
            }
            .navigationTitle("Encoder latency")
            .toolbar { Button("Done") { dismiss() } }
        }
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
