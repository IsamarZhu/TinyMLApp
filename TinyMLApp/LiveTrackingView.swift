import AVFoundation
import CoreImage
import SwiftUI

private nonisolated final class TrackingCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "tinyml.tracking.camera")
    private let lock = NSLock()
    private let context = CIContext()
    private var latest: Data?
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

    func previewFrame() -> Data? { lock.withLock { latest } }

    func next() async -> Data? {
        while !Task.isCancelled {
            if let frame = lock.withLock({ () -> Data? in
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
        lock.withLock { latest = rgb }
    }
}

struct LiveTrackingView: View {
    @Environment(\.scenePhase) private var scenePhase
    @State private var camera = TrackingCamera()
    @State private var task: Task<Void, Never>?
    @State private var previewTask: Task<Void, Never>?
    @State private var latest: Data?
    @State private var image: CGImage?
    @State private var frozen: Data?
    @State private var box: CGRect?
    @State private var saved: [CGRect] = []
    @State private var tracking = false
    @State private var initializing = false
    @State private var error: String?

    var body: some View {
        VStack(spacing: 12) {
            if let image, frozen != nil, !tracking {
                PhotoCanvas(image: UIImage(cgImage: image), mask: nil, box: $box, savedBoxes: saved, selectionChanged: {})
            } else if let image {
                Image(decorative: image, scale: 1).resizable().scaledToFit()
            } else {
                ContentUnavailableView("Live camera", systemImage: "video",
                                       description: Text("Waiting for the rear camera."))
            }
            if initializing {
                ProgressView("Initializing tracker…")
                Button("Cancel", action: preview)
            } else if tracking {
                Button("Select objects again") { freeze() }
                    .disabled(latest == nil)
            } else if frozen != nil {
                Text("Draw a box around each object. Add up to three.")
                HStack {
                    Button("Add box (\(saved.count)/3)") {
                        if let box { saved.append(box); self.box = nil }
                    }.disabled(box == nil || saved.count >= 3)
                    Button("Start tracking", action: begin)
                        .disabled(saved.isEmpty && box == nil)
                }
                Button("Clear boxes") { saved = []; box = nil }
                Button("Back to camera", action: preview)
            } else {
                Button("Freeze frame and draw boxes", action: freeze).disabled(latest == nil)
            }
            if let error { Text(error).foregroundStyle(.red) }
        }
        .padding(.horizontal)
        .frame(maxHeight: .infinity)
        .onAppear { if scenePhase == .active { preview() } }
        .onDisappear { stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { stop() }
            if phase == .active && task == nil && frozen == nil { preview() }
        }
    }

    private func stop() {
        task?.cancel()
        task = nil
        previewTask?.cancel()
        previewTask = nil
        initializing = false
        frozen = nil
        camera.stop()
        latest = nil
    }

    private func preview() {
        task?.cancel()
        previewTask?.cancel()
        previewTask = nil
        initializing = false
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
                while let rgb = await camera.next() {
                    try Task.checkCancellation()
                    latest = rgb
                    image = TrackingDemoView.overlay(rgb: rgb, labels: [])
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
        image = TrackingDemoView.overlay(rgb: latest, labels: [])
        tracking = false
        box = nil
        saved = []
        error = nil
    }

    private func begin() {
        guard let frozen, let resources = Bundle.main.resourceURL else { return }
        let boxes = saved + (saved.count < 3 ? box.map { [$0] } ?? [] : [])
        guard !boxes.isEmpty else { return }
        tracking = true
        initializing = true
        error = nil
        let camera = self.camera
        previewTask = Task {
            while !Task.isCancelled && initializing {
                if let rgb = camera.previewFrame() {
                    latest = rgb
                    image = TrackingDemoView.overlay(rgb: rgb, labels: [])
                }
                try? await Task.sleep(for: .milliseconds(80))
            }
        }
        task = Task.detached(priority: .userInitiated) {
            do {
                _ = try await TrackingReplay(resources: resources).run(
                    firstFrame: frozen, boxes: boxes, nextFrame: { await camera.next() }
                ) { index, rgb, labels in
                    // Frame zero is the frozen prompt. Keep showing the live
                    // preview until an actual camera frame is tracked.
                    guard index > 0, !Task.isCancelled else { return }
                    let overlay = TrackingDemoView.overlay(rgb: rgb, labels: labels)
                    await MainActor.run {
                        guard !Task.isCancelled else { return }
                        initializing = false
                        previewTask?.cancel()
                        previewTask = nil
                        latest = rgb
                        image = overlay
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
                    image = TrackingDemoView.overlay(rgb: frozen, labels: [])
                    error = failure.localizedDescription
                }
            }
        }
    }
}
