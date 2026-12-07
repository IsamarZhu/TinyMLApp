import SwiftUI
import UniformTypeIdentifiers
import CoreTransferable
import UIKit

struct TrackingDemoView: View {
    @State private var task: Task<Void, Never>?
    @State private var frame: CGImage?
    @State private var frameIndex = 0
    @State private var latency: Double?
    @State private var meanIoU: Double?
    @State private var isGroundTruth = false
    @State private var error: String?
    @State private var importing = false
    @State private var importMode = "lvos"
    @State private var live = false
    @State private var cadence = RefinementCadence.everyFrame
    @State private var compute = TrackingCompute.cpu
    @State private var prewarm = false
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
                LabeledContent("Compute units") {
                    Picker("Compute units", selection: $compute) {
                        ForEach(TrackingCompute.allCases, id: \.self) { option in
                            Text(option.rawValue).tag(option)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                }
                Picker("Refinement", selection: $cadence) {
                    ForEach(RefinementCadence.allCases, id: \.self) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .accessibilityLabel("Demo and live refinement cadence")
                Toggle("Pre-warm models (test)", isOn: $prewarm)
                Button("Run demo", systemImage: "play.fill", action: { start() })
                    .buttonStyle(.borderedProminent)
                Button("Import LVOS benchmark", systemImage: "folder") { importMode = "lvos"; importing = true }
                Button("Import DAVIS benchmark", systemImage: "folder") { importMode = "davis"; importing = true }
                Button("Live camera tracking", systemImage: "video") { live = true }
                if let report {
                    ShareLink(
                        item: BenchmarkReportFile(url: report),
                        preview: SharePreview(
                            "Benchmark results",
                            image: Image(systemName: "doc.text")
                        )
                    ) {
                        Label("Export results JSON", systemImage: "square.and.arrow.up")
                    }
                }
            }
            if let latency {
                Text(String(format: "%.0f ms per frame", latency))
                    .monospacedDigit()
            }
            if let meanIoU {
                Text(String(format: isGroundTruth ? "%.4f mean region IoU vs. DAVIS ground truth"
                                                       : "%.4f mean mask IoU vs. PyTorch", meanIoU))
                    .monospacedDigit()
            }
            if let error { Text(error).foregroundStyle(.red) }
        }
        .padding(.horizontal)
        .frame(maxHeight: .infinity)
        .fullScreenCover(isPresented: $live) {
            NavigationStack {
                LiveTrackingView(cadence: cadence, compute: compute, prewarmPasses: prewarm ? 2 : 0)
                    .navigationTitle("Live tracking")
                    .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Done") { live = false } } }
            }
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.folder]) { result in
            switch result {
            case .success(let url): start(benchmark: url, mode: importMode)
            case .failure(let failure): error = failure.localizedDescription
            }
        }
        .onDisappear { task?.cancel() }
    }

    private func start(benchmark: URL? = nil, mode: String = "demo") {
        guard let resources = benchmark ?? Bundle.main.resourceURL else { return }
        frame = nil
        frameIndex = 0
        latency = nil
        meanIoU = nil
        isGroundTruth = mode == "davis"
        error = nil
        report = nil
        totalFrames = mode == "lvos" ? 330 : TrackingFixture.demo.frameCount
        // Keep the official LVOS timing run on the Stage 1 schedule.
        let runCadence = mode == "lvos" ? .everyFrame : cadence
        let runCompute = compute
        let prewarmPasses = prewarm ? 2 : 0
        let startedAt = Date()
        let os = UIDevice.current.systemVersion
        let device = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? Self.hardware()
        task = Task.detached(priority: .userInitiated) {
            let accessed = benchmark?.startAccessingSecurityScopedResource() ?? false
            defer { if accessed { benchmark?.stopAccessingSecurityScopedResource() } }
            do {
                let fixture: TrackingFixture
                if benchmark != nil {
                    let manifest = resources.appendingPathComponent("benchmark.json")
                    guard FileManager.default.fileExists(atPath: manifest.path) else {
                        throw TrackingReplayError.invalid(
                            "Select the prepared \(mode.uppercased()) folder containing benchmark.json."
                        )
                    }
                    fixture = try JSONDecoder().decode(TrackingFixture.self, from: Data(contentsOf: manifest))
                    let validDataset = mode == "lvos"
                        ? fixture.clip == "KPDIQo5u" && fixture.frameCount == 330
                        : fixture.dataset == "davis" && (2...330).contains(fixture.frameCount)
                            && (1...3).contains(fixture.objectCount ?? 0)
                    guard validDataset,
                          [fixture.width, fixture.height, fixture.trackerWidth, fixture.trackerHeight,
                           fixture.gridHeight, fixture.gridWidth, fixture.dinoRows, fixture.dinoCols,
                           fixture.refinerWidth, fixture.refinerHeight].allSatisfy({ $0 > 0 && $0 <= 4096 })
                    else { throw TrackingReplayError.invalid("Select a prepared \(mode.uppercased()) benchmark folder.") }
                } else { fixture = .demo }
                let runFrameCount = fixture.frameCount
                await MainActor.run { totalFrames = runFrameCount }
                var evaluation: DemoEvaluation?
                if mode == "demo" {
                    evaluation = try DemoEvaluation(resources: resources, fixture: fixture, cadence: runCadence)
                } else if mode == "davis" {
                    evaluation = try DemoEvaluation(groundTruth: resources.appendingPathComponent("GroundTruth.bin"),
                                                    fixture: fixture)
                }
                let warmup = mode == "lvos" ? 10 : 0
                var initializationProfile: TrackingInitialization?
                var frameStages: [TrackingFrameProfile] = []
                let replay = TrackingReplay(resources: resources, fixture: fixture, compute: runCompute)
                let (initialization, timings) = try await replay.run(warmup: warmup, prewarmPasses: prewarmPasses,
                                                                     cadence: runCadence,
                         onInitialization: { initializationProfile = $0 },
                         onStageTiming: { frameStages.append($0) }) { index, rgb, labels in
                    evaluation?.record(frame: index, labels: labels)
                    let image = Self.overlay(rgb: rgb, labels: labels)
                    await MainActor.run {
                        frame = image
                        frameIndex = index
                    }
                }
                let timing = TrackingBenchmarkReport.timing(timings)
                var values: [String: Any] = [
                    "clip": fixture.clip, "configuration": "deaott__efficientvit_sam_l0",
                    "device": device, "iOS": os, "precision": "FP32", "computeUnits": runCompute.rawValue,
                    "buildConfiguration": TrackingBenchmarkReport.buildConfiguration,
                    "mode": mode, "fixtureFrameCount": fixture.frameCount,
                    "width": fixture.width, "height": fixture.height,
                    "trackerWidth": fixture.trackerWidth, "trackerHeight": fixture.trackerHeight,
                    "objects": fixture.objectCount ?? 3, "warmupSteps": warmup,
                    "prewarmPasses": prewarmPasses,
                    "refinementInterval": runCadence.rawValue, "skippedFramePolicy": "tracker_only",
                    "seedInitializationMs": initialization, "framePreprocessingTimed": false,
                    "referenceSeedComputedOnDevice": false
                ]
                values.merge(timing) { _, measured in measured }
                if let profile = initializationProfile {
                    values["initialization"] = [
                        "modelLoadMs": profile.modelLoadMs,
                        "seedStageMs": profile.seedStageMs,
                        "totalSeedMs": profile.totalSeedMs,
                        "seedWasWarmedUp": warmup > 0,
                        "prewarmMs": profile.prewarmMs
                    ] as [String: Any]
                }
                values["trackingStageTiming"] = TrackingBenchmarkReport.stageTiming(frameStages)
                let result = try evaluation?.report()
                if let result { values[mode == "davis" ? "accuracy" : "parity"] = result.json }
                if mode == "demo" {
                    values["trackerReferenceProbe"] = try replay.benchmarkReferenceInitialization()
                }
                let displayedIoU = result?.meanIoU
                let url = try TrackingBenchmarkReport.write(values, prefix: mode,
                                                            startedAt: startedAt)
                let mean = timing["meanMs"] as? Double
                await MainActor.run { latency = mean; meanIoU = displayedIoU; report = url }
            } catch is CancellationError {
                // Stop preserves the last completed frame.
            } catch let failure {
                await MainActor.run { error = failure.localizedDescription }
            }
            await MainActor.run { task = nil }
        }
    }

    nonisolated static func hardware() -> String {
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
