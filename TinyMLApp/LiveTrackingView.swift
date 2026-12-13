import AVFoundation
import CoreImage
import SwiftUI
import UIKit

private nonisolated struct TrackingCameraFrame: Sendable {
    let rgb: Data
    let content: CGRect

    func displayImage(labels: [UInt8] = []) -> CGImage? {
        TrackingDemoView.overlay(rgb: rgb, labels: labels)?.cropping(to: content)
    }

    func modelBox(_ box: CGRect) -> CGRect {
        let width = CGFloat(TrackingFixture.demo.width)
        let height = CGFloat(TrackingFixture.demo.height)
        return CGRect(x: (content.minX + box.minX * content.width) / width,
                      y: (content.minY + box.minY * content.height) / height,
                      width: box.width * content.width / width,
                      height: box.height * content.height / height)
    }
}

private nonisolated final class TrackingCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "tinyml.tracking.camera")
    private let lock = NSLock()
    private let context = CIContext()
    private var latest: TrackingCameraFrame?
    private var configured = false
    private var rotation: AVCaptureDevice.RotationCoordinator?

    func start() async throws {
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            throw TrackingReplayError.invalid("Allow camera access in Settings to track live video.")
        }
        try Task.checkCancellation()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    if !self.configured { try self.configure() }
                    if !self.session.isRunning { self.session.startRunning() }
                    continuation.resume()
                } catch { continuation.resume(throwing: error) }
            }
        }
    }

    private func configure() throws {
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw TrackingReplayError.invalid("A rear camera is required for live tracking.")
        }
        let input = try AVCaptureDeviceInput(device: camera)
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        guard session.canAddInput(input) else { throw TrackingReplayError.invalid("Camera input is unavailable.") }
        session.addInput(input)
        guard session.canAddOutput(output) else {
            session.removeInput(input)
            throw TrackingReplayError.invalid("Camera video output is unavailable.")
        }
        session.addOutput(output)
        let rotation = AVCaptureDevice.RotationCoordinator(device: camera, previewLayer: nil)
        self.rotation = rotation
        if let connection = output.connection(with: .video) {
            applyRotation(to: connection)
        }
        output.setSampleBufferDelegate(self, queue: queue)
        configured = true
    }

    func stop() {
        queue.async {
            self.session.stopRunning()
            self.lock.withLock { self.latest = nil }
        }
    }

    func previewFrame() -> TrackingCameraFrame? { lock.withLock { latest } }

    func next() async -> TrackingCameraFrame? {
        while !Task.isCancelled {
            if let frame = lock.withLock({ () -> TrackingCameraFrame? in
                defer { latest = nil }
                return latest
            }) { return frame }
            try? await Task.sleep(for: .milliseconds(16))
        }
        return nil
    }

    @discardableResult
    private func applyRotation(to connection: AVCaptureConnection) -> Bool {
        guard let rotation else { return false }
        let angle = (rotation.videoRotationAngleForHorizonLevelCapture / 90).rounded() * 90
        guard connection.videoRotationAngle != angle, connection.isVideoRotationAngleSupported(angle) else {
            return false
        }
        connection.videoRotationAngle = angle
        return true
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        // The current sample was delivered with the old orientation.
        guard !applyRotation(to: connection), let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let image = CIImage(cvPixelBuffer: buffer)
        let width = TrackingFixture.demo.width, height = TrackingFixture.demo.height
        let scale = min(CGFloat(width) / image.extent.width, CGFloat(height) / image.extent.height)
        let scaled = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let centered = scaled.transformed(by: CGAffineTransform(
            translationX: (CGFloat(width) - scaled.extent.width) / 2,
            y: (CGFloat(height) - scaled.extent.height) / 2))
        let canvas = CGRect(x: 0, y: 0, width: width, height: height)
        let fitted = centered.composited(over: CIImage(color: .black).cropped(to: canvas))
        guard let displayImage = context.createCGImage(fitted, from: canvas) else { return }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        rgba.withUnsafeMutableBytes { bytes in
            guard let target = CGContext(data: bytes.baseAddress, width: width, height: height,
                                         bitsPerComponent: 8, bytesPerRow: width * 4,
                                         space: CGColorSpaceCreateDeviceRGB(),
                                         bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
            target.draw(displayImage, in: canvas)
        }
        var rgb = Data(count: width * height * 3)
        rgb.withUnsafeMutableBytes { bytes in
            let target = bytes.bindMemory(to: UInt8.self)
            for pixel in 0..<(width * height) {
                for channel in 0..<3 { target[pixel * 3 + channel] = rgba[pixel * 4 + channel] }
            }
        }
        // CI uses a lower-left origin and the display bitmap uses a top-left origin.
        let extent = centered.extent
        let content = CGRect(x: extent.minX, y: canvas.height - extent.maxY,
                             width: extent.width, height: extent.height).integral.intersection(canvas)
        lock.withLock { latest = TrackingCameraFrame(rgb: rgb, content: content) }
    }
}

struct LiveTrackingView: View {
    let cadence: RefinementCadence
    let compute: TrackingCompute
    var prewarmPasses = 0
    var decoupledRefinement = true
    @Environment(\.scenePhase) private var scenePhase
    @State private var camera = TrackingCamera()
    @State private var task: Task<Void, Never>?
    @State private var previewTask: Task<Void, Never>?
    @State private var latest: TrackingCameraFrame?
    @State private var image: CGImage?
    @State private var frozen: TrackingCameraFrame?
    @State private var box: CGRect?
    @State private var saved: [CGRect] = []
    @State private var tracking = false
    @State private var initializing = false
    @State private var benchmarking = false
    @State private var finishRequested = false
    @State private var benchmarkFrame = 0
    @State private var report: URL?
    @State private var benchmarkMean: Double?
    private let benchmarkLimit = TrackingFixture.demo.frameCount - 1
    @State private var initializationSummary: String?
    @State private var error: String?

    var body: some View {
        VStack(spacing: 12) {
            cameraSurface
            VStack(alignment: .leading, spacing: 10) {
                cameraControls
                if let initializationSummary {
                    Text(initializationSummary)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                if let error {
                    Label(error, systemImage: "exclamationmark.circle")
                        .font(.footnote)
                        .foregroundStyle(Color(red: 1, green: 0.64, blue: 0.63))
                }
                if let report {
                    if let benchmarkMean {
                        Text(String(format: "%.0f ms mean per processed frame", benchmarkMean))
                            .font(.subheadline.monospacedDigit())
                    }
                    ShareLink(item: BenchmarkReportFile(url: report),
                              preview: SharePreview("Live benchmark", image: Image(systemName: "doc.text"))) {
                        Label("Export results JSON", systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(.bordered)
                }
            }
            .workspacePanel()
            .padding(.horizontal, 16)
        }
        .padding(.bottom, 12)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(WorkspaceTheme.background.ignoresSafeArea())
        .onAppear { if scenePhase == .active { preview() } }
        .onDisappear { stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { stop() }
            if phase == .active && task == nil && frozen == nil { preview() }
        }
    }

    @ViewBuilder private var cameraSurface: some View {
        Group {
            if let image, frozen != nil, !tracking {
                PhotoCanvas(image: UIImage(cgImage: image), mask: nil, box: $box, savedBoxes: saved, selectionChanged: {})
            } else if let image {
                Image(decorative: image, scale: 1).resizable().scaledToFit()
                    .accessibilityLabel("Live rear camera")
            } else {
                ContentUnavailableView("Live camera", systemImage: "video",
                                       description: Text("Waiting for the rear camera."))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.black)
    }

    @ViewBuilder private var cameraControls: some View {
        if initializing {
            ProgressView("Initializing tracker…")
            Button("Cancel", role: .cancel, action: preview)
                .buttonStyle(.bordered)
        } else if tracking && benchmarking {
            ProgressView(value: Double(benchmarkFrame), total: Double(benchmarkLimit)) {
                Text("Benchmarking \(benchmarkFrame) of \(benchmarkLimit) frames").monospacedDigit()
            }
            Button("Finish benchmark", systemImage: "stopwatch") { finishRequested = true }
                .buttonStyle(WorkspacePrimaryButton())
                .disabled(finishRequested || benchmarkFrame == 0)
        } else if tracking {
            Button("Select objects again", systemImage: "viewfinder", action: freeze)
                .buttonStyle(.bordered)
                .disabled(latest == nil)
        } else if frozen != nil {
            Text("Select objects").font(.headline)
            Text("Drag a box around an object. Add up to three.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
            Button("Start tracking", systemImage: "play.fill") { begin() }
                .buttonStyle(WorkspacePrimaryButton())
                .disabled(saved.isEmpty && box == nil)
            ViewThatFits(in: .horizontal) {
                HStack { selectionActions }
                VStack(alignment: .leading, spacing: 6) { selectionActions }
            }
            ViewThatFits(in: .horizontal) {
                HStack { selectionNavigation }
                VStack(alignment: .leading, spacing: 6) { selectionNavigation }
            }
            .font(.subheadline)
        } else {
            Button("Freeze & select objects", systemImage: "viewfinder", action: freeze)
                .buttonStyle(WorkspacePrimaryButton())
                .disabled(latest == nil)
        }
    }

    @ViewBuilder private var selectionActions: some View {
        Button("Add box (\(saved.count)/3)", systemImage: "plus") {
            if let box { saved.append(box); self.box = nil }
        }
        .buttonStyle(.bordered)
        .disabled(box == nil || saved.count >= 3)
        Button("Benchmark live", systemImage: "stopwatch") { begin(benchmark: true) }
            .buttonStyle(.bordered)
            .disabled(saved.isEmpty && box == nil)
    }

    @ViewBuilder private var selectionNavigation: some View {
        Button("Clear boxes") { saved = []; box = nil }
            .disabled(saved.isEmpty && box == nil)
        Button("Back to camera", action: preview)
    }

    private func stop() {
        task?.cancel()
        task = nil
        previewTask?.cancel()
        previewTask = nil
        initializing = false
        initializationSummary = nil
        frozen = nil
        camera.stop()
        latest = nil
    }

    private func preview() {
        task?.cancel()
        previewTask?.cancel()
        previewTask = nil
        initializing = false
        initializationSummary = nil
        frozen = nil
        box = nil
        saved = []
        latest = nil
        tracking = false
        error = nil
        let camera = self.camera
        task = Task {
            do {
                try await camera.start()
                while let frame = await camera.next() {
                    try Task.checkCancellation()
                    latest = frame
                    image = frame.displayImage()
                    try await Task.sleep(for: .milliseconds(80))
                }
            } catch is CancellationError {
            } catch let failure { if !Task.isCancelled { error = failure.localizedDescription } }
        }
    }

    private func freeze() {
        guard let latest else { return }
        task?.cancel()
        frozen = latest
        image = latest.displayImage()
        tracking = false
        box = nil
        saved = []
        error = nil
    }

    private func begin(benchmark: Bool = false) {
        guard let frozen, let resources = Bundle.main.resourceURL else { return }
        let boxes = saved + (saved.count < 3 ? box.map { [$0] } ?? [] : [])
        guard !boxes.isEmpty else { return }
        tracking = true
        initializing = true
        benchmarking = benchmark
        finishRequested = false
        benchmarkFrame = 0
        report = nil
        benchmarkMean = nil
        let startedAt = Date()
        let os = UIDevice.current.systemVersion
        let device = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? TrackingDemoView.hardware()
        initializationSummary = nil
        error = nil
        let camera = self.camera
        previewTask = Task {
            while !Task.isCancelled && initializing {
                if let frame = camera.previewFrame() {
                    latest = frame
                    image = frame.displayImage()
                }
                try? await Task.sleep(for: .milliseconds(80))
            }
        }
        task = Task.detached(priority: .userInitiated) {
            do {
                var trackedFrame = frozen
                var initializationProfile: TrackingInitialization?
                var frameStages: [TrackingFrameProfile] = []
                let onStageTiming: ((TrackingFrameProfile) async -> Void)? = benchmark
                    ? { frameStages.append($0) } : nil
                let (initialization, times) = try await TrackingReplay(resources: resources, compute: compute).run(
                    prewarmPasses: prewarmPasses, cadence: cadence, decoupledRefinement: decoupledRefinement,
                    firstFrame: frozen.rgb, boxes: boxes.map { frozen.modelBox($0) },
                    nextFrame: {
                        if benchmark, await MainActor.run(body: { finishRequested }) { return nil }
                        guard let frame = await camera.next() else { return nil }
                        trackedFrame = frame
                        return frame.rgb
                    },
                    liveBenchmarkLimit: benchmark ? benchmarkLimit : nil,
                    onInitialization: { profile in
                        guard !Task.isCancelled else { return }
                        initializationProfile = profile
                        let stages = profile.seedStageMs
                        let dino = (stages["dinoPrediction"] ?? 0) + (stages["dinoDescriptorPooling"] ?? 0)
                        let tracker = (stages["trackerReferencePrediction"] ?? 0)
                            + (stages["trackerMaskPreparation"] ?? 0) + (stages["trackerMemorySetup"] ?? 0)
                        let text = String(format: "Init %.0f ms · Tracker %.0f ms · DINO %.0f ms",
                                          profile.totalSeedMs, tracker, dino)
                        await MainActor.run { initializationSummary = text }
                    },
                    onStageTiming: onStageTiming
                ) { index, _, labels in
                    // Frame zero is the frozen prompt. Keep showing the live
                    // preview until an actual camera frame is tracked.
                    guard index > 0, !Task.isCancelled else { return }
                    let displayFrame = trackedFrame
                    let overlay = displayFrame.displayImage(labels: labels)
                    await MainActor.run {
                        guard !Task.isCancelled else { return }
                        initializing = false
                        previewTask?.cancel()
                        previewTask = nil
                        if benchmark { benchmarkFrame = index }
                        latest = displayFrame
                        image = overlay
                    }
                }
                if benchmark {
                    try Task.checkCancellation()
                    var values: [String: Any] = [
                        "mode": "live", "configuration": "deaott__efficientvit_sam_l0",
                        "device": device, "iOS": os, "precision": "FP32", "computeUnits": compute.rawValue,
                        "buildConfiguration": TrackingBenchmarkReport.buildConfiguration,
                        "width": TrackingFixture.demo.width, "height": TrackingFixture.demo.height,
                        "trackerWidth": TrackingFixture.demo.trackerWidth, "trackerHeight": TrackingFixture.demo.trackerHeight,
                        "benchmarkFrameLimit": benchmarkLimit,
                        "objects": boxes.count, "warmupSteps": 0, "prewarmPasses": prewarmPasses,
                        "refinementInterval": cadence.rawValue,
                        "decoupledRefinement": decoupledRefinement,
                        "skippedFramePolicy": decoupledRefinement ? "async_tracker_only" : "tracker_only",
                        "seedInitializationMs": initialization, "framePreprocessingTimed": true,
                        "cameraCaptureTimed": false, "overlayRenderingTimed": false,
                        "referenceSeedComputedOnDevice": true
                    ]
                    let timing = TrackingBenchmarkReport.timing(times)
                    values.merge(timing) { _, measured in measured }
                    if let profile = initializationProfile {
                        values["initialization"] = [
                            "modelLoadMs": profile.modelLoadMs, "seedStageMs": profile.seedStageMs,
                            "totalSeedMs": profile.totalSeedMs, "seedWasWarmedUp": false,
                            "prewarmMs": profile.prewarmMs
                        ] as [String: Any]
                    }
                    values["trackingStageTiming"] = TrackingBenchmarkReport.stageTiming(frameStages)
                    let url = try TrackingBenchmarkReport.write(values, prefix: "live", startedAt: startedAt)
                    let mean = timing["meanMs"] as? Double
                    await MainActor.run {
                        guard !Task.isCancelled else { return }
                        self.preview()
                        report = url
                        benchmarkMean = mean
                    }
                }
            } catch is CancellationError {
            } catch let failure {
                guard !Task.isCancelled else { return }
                await MainActor.run {
                    guard !Task.isCancelled else { return }
                    initializing = false
                    previewTask?.cancel()
                    previewTask = nil
                    tracking = false
                    image = frozen.displayImage()
                    error = failure.localizedDescription
                }
            }
        }
    }
}
