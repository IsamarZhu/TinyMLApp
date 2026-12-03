import SwiftUI
import UniformTypeIdentifiers
import UIKit

struct TrackingDemoView: View {
    @State private var task: Task<Void, Never>?
    @State private var frame: CGImage?
    @State private var frameIndex = 0
    @State private var latency: Double?
    @State private var error: String?
    @State private var importing = false
    @State private var live = false
    @State private var totalFrames = TrackingFixture.demo.frameCount
    @State private var report: URL?

    var body: some View {
        VStack(spacing: 12) {
            if let frame {
                Image(decorative: frame, scale: 1)
                    .resizable()
                    .scaledToFit()
                    .accessibilityLabel("Tracked objects on frame \(frameIndex + 1)")
            } else {
                ContentUnavailableView("Video tracking demo", systemImage: "video",
                                       description: Text("Replay a labeled clip with three tracked objects."))
            }
            if task != nil {
                ProgressView(value: Double(frameIndex + 1), total: Double(totalFrames))
                Button("Stop", role: .cancel) { task?.cancel() }
            } else {
                Button("Run demo", systemImage: "play.fill", action: { start() })
                    .buttonStyle(.borderedProminent)
                Button("Run LVOS benchmark", systemImage: "folder") { importing = true }
                Button("Live camera tracking", systemImage: "video") { live = true }
                if let report { ShareLink(item: report) }
            }
            if let latency {
                Text(String(format: "%.0f ms per frame on CPU", latency))
                    .monospacedDigit()
            }
            if let error { Text(error).foregroundStyle(.red) }
        }
        .padding(.horizontal)
        .frame(maxHeight: .infinity)
        .fullScreenCover(isPresented: $live) {
            NavigationStack {
                LiveTrackingView()
                    .navigationTitle("Live tracking")
                    .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Done") { live = false } } }
            }
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.folder]) { result in
            switch result {
            case .success(let url): start(benchmark: url)
            case .failure(let failure): error = failure.localizedDescription
            }
        }
        .onDisappear { task?.cancel() }
    }

    private func start(benchmark: URL? = nil) {
        guard let resources = benchmark ?? Bundle.main.resourceURL else { return }
        frame = nil
        frameIndex = 0
        latency = nil
        error = nil
        report = nil
        totalFrames = benchmark == nil ? TrackingFixture.demo.frameCount : 330
        let os = UIDevice.current.systemVersion
        let device = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? Self.hardware()
        task = Task.detached(priority: .userInitiated) {
            let accessed = benchmark?.startAccessingSecurityScopedResource() ?? false
            defer { if accessed { benchmark?.stopAccessingSecurityScopedResource() } }
            do {
                let fixture: TrackingFixture
                if benchmark != nil {
                    let data = try Data(contentsOf: resources.appendingPathComponent("benchmark.json"))
                    fixture = try JSONDecoder().decode(TrackingFixture.self, from: data)
                    guard fixture.clip == "KPDIQo5u", fixture.frameCount == 330,
                          [fixture.width, fixture.height, fixture.trackerWidth, fixture.trackerHeight,
                           fixture.gridHeight, fixture.gridWidth, fixture.dinoRows, fixture.dinoCols,
                           fixture.refinerWidth, fixture.refinerHeight].allSatisfy({ $0 > 0 && $0 <= 4096 })
                    else { throw TrackingReplayError.invalid("Select the prepared 330-frame KPDIQo5u folder.") }
                } else { fixture = .demo }
                let warmup = benchmark == nil ? 0 : 10
                let (initialization, timings) = try await TrackingReplay(resources: resources, fixture: fixture)
                    .run(warmup: warmup) { index, rgb, labels in
                    let image = Self.overlay(rgb: rgb, labels: labels)
                    await MainActor.run {
                        frame = image
                        frameIndex = index
                    }
                }
                let sorted = timings.sorted()
                let middle = sorted.count / 2
                let median = sorted.count.isMultiple(of: 2) ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
                let mean = timings.reduce(0, +) / Double(timings.count)
                let values: [String: Any] = [
                    "clip": fixture.clip, "configuration": "deaott__efficientvit_sam_l0",
                    "device": device, "iOS": os, "precision": "FP32", "computeUnits": "CPU only",
                    "width": fixture.width, "height": fixture.height, "objects": 3, "warmupSteps": warmup,
                    "seedInitializationMs": initialization, "timedFrames": timings.count,
                    "meanMs": mean, "medianMs": median,
                    "p90Ms": sorted[Int(ceil(Double(sorted.count) * 0.9)) - 1],
                    "perFrameMs": timings, "framePreprocessingTimed": false,
                    "referenceSeedComputedOnDevice": false
                ]
                let url = FileManager.default.temporaryDirectory
                    .appendingPathComponent("benchmark-\(fixture.clip)-\(UUID()).json")
                try JSONSerialization.data(withJSONObject: values, options: [.prettyPrinted, .sortedKeys]).write(to: url)
                await MainActor.run { latency = mean; report = url }
            } catch is CancellationError {
                // Stop preserves the last completed frame.
            } catch let failure {
                await MainActor.run { error = failure.localizedDescription }
            }
            await MainActor.run { task = nil }
        }
    }

    private nonisolated static func hardware() -> String {
        var system = utsname()
        uname(&system)
        return withUnsafeBytes(of: &system.machine) { bytes in
            String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
        }
    }

    nonisolated static func overlay(rgb: Data, labels: [UInt8]) -> CGImage? {
        let pixels = TrackingFixture.demo.width * TrackingFixture.demo.height
        guard rgb.count == pixels * 3, labels.isEmpty || labels.count == pixels else { return nil }
        let colors: [[UInt8]] = [[0, 0, 0], [0, 225, 110], [0, 170, 255], [255, 155, 0]]
        var rgba = [UInt8](repeating: 255, count: pixels * 4)
        rgb.withUnsafeBytes { bytes in
            let source = bytes.bindMemory(to: UInt8.self)
            for pixel in 0..<pixels {
                let id: UInt8 = labels.isEmpty ? 0 : labels[pixel]
                for channel in 0..<3 {
                    let original = Int(source[pixel * 3 + channel])
                    let color = Int(colors[Int(id)][channel])
                    rgba[pixel * 4 + channel] = UInt8(id == 0 ? original : (original * 2 + color) / 3)
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: TrackingFixture.demo.width, height: TrackingFixture.demo.height,
                       bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: TrackingFixture.demo.width * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false,
                       intent: .defaultIntent)
    }
}
