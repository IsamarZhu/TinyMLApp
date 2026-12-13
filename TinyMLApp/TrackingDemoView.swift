import SwiftUI
import UniformTypeIdentifiers
import UIKit

struct TrackingDemoView: View {
    @State private var task: Task<Void, Never>?
    @State private var frame: CGImage?
    @State private var frameIndex = -1
    @State private var latency: Double?
    @State private var meanIoU: Double?
    @State private var isGroundTruth = false
    @State private var error: String?
    @State private var importing = false
    @State private var showSettings = false
    @State private var live = false
    @State private var cadence = RefinementCadence.everyFrame
    @State private var compute = TrackingCompute.cpu
    @State private var prewarm = false
    @State private var decoupledLive = true
    @State private var decoupledBenchmark = false
    @State private var totalFrames = TrackingFixture.demo.frameCount
    @State private var report: URL?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                header
                if task != nil {
                    runningPanel
                } else {
                    if let report { resultPanel(report) }
                    if let frame { preview(frame) }
                    if let error {
                        Label(error, systemImage: "exclamationmark.circle")
                            .foregroundStyle(Color(red: 1, green: 0.64, blue: 0.63))
                            .workspacePanel()
                    }
                    launchControls
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
            .frame(maxWidth: 680)
            .frame(maxWidth: .infinity)
        }
        .defaultScrollAnchor(.top)
        .background(WorkspaceTheme.background.ignoresSafeArea())
        .toolbarBackground(WorkspaceTheme.background, for: .tabBar)
        .toolbarBackground(.visible, for: .tabBar)
        .sheet(isPresented: $showSettings) { trackingSettings }
        .fullScreenCover(isPresented: $live) {
            NavigationStack {
                LiveTrackingView(cadence: cadence, compute: compute, prewarmPasses: prewarm ? 2 : 0,
                                 decoupledRefinement: decoupledLive)
                    .navigationTitle("Live tracking")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) { Button("Done") { live = false } }
                    }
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

    private var header: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Video tracking").font(.largeTitle.bold())
                    .accessibilityAddTraits(.isHeader)
                Text("DeAOT-T + EfficientViT-SAM")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            Button { showSettings = true } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.title3.weight(.semibold))
                    .frame(width: 44, height: 44)
                    .background(WorkspaceTheme.surface, in: Circle())
            }
            .accessibilityLabel("Tracking settings")
            .disabled(task != nil)
        }
    }

    private var launchControls: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 12) {
                Image(systemName: "viewfinder")
                    .font(.system(size: 38, weight: .light))
                    .foregroundStyle(WorkspaceTheme.accent)
                    .accessibilityHidden(true)
                Text("Live camera").font(.title.weight(.semibold))
                Text("Draw boxes around up to three objects, then track them with the rear camera.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                Button("Open camera", systemImage: "video.fill") { live = true }
                    .buttonStyle(WorkspacePrimaryButton())
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background {
                RoundedRectangle(cornerRadius: 24)
                    .fill(LinearGradient(colors: [WorkspaceTheme.raised, WorkspaceTheme.surface],
                                         startPoint: .topLeading, endPoint: .bottomTrailing))
                    .overlay { RoundedRectangle(cornerRadius: 24).strokeBorder(WorkspaceTheme.border) }
            }

            Text("Benchmarks").font(.headline)
                .accessibilityAddTraits(.isHeader)
                .padding(.top, 4)
            Button { start() } label: {
                WorkspaceAction(title: "Run demo", detail: "Built-in clip · PyTorch agreement", icon: "play.rectangle")
            }
            .buttonStyle(.plain)
            Button { importing = true } label: {
                WorkspaceAction(title: "Import DAVIS benchmark", detail: "Open a prepared folder from Files", icon: "folder")
            }
            .buttonStyle(.plain)
            Button { showSettings = true } label: {
                Label(compute.rawValue + " · " + cadence.title + (prewarm ? " · Prewarm on" : ""),
                      systemImage: "slider.horizontal.3")
                    .font(.footnote)
                    .multilineTextAlignment(.leading)
                    .frame(minHeight: 44, alignment: .leading)
            }
            .accessibilityHint("Opens tracking settings for camera and benchmarks")
        }
    }

    private var runningPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let frame { preview(frame) }
            VStack(alignment: .leading, spacing: 12) {
                Text(isGroundTruth ? "DAVIS benchmark" : "Demo replay").font(.title2.bold())
                if frameIndex < 0 {
                    ProgressView("Preparing models and tracker…")
                } else {
                    ProgressView(value: Double(frameIndex + 1), total: Double(totalFrames)) {
                        Text("Frame \(frameIndex + 1) of \(totalFrames)").monospacedDigit()
                    }
                }
                if isGroundTruth {
                    Text("Comparing masks with DAVIS ground truth. This replay shows progress in place of video.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                Button("Stop run", systemImage: "stop.fill", role: .cancel) { task?.cancel() }
                    .buttonStyle(.bordered)
            }
            .workspacePanel()
        }
        .accessibilityIdentifier("tracking-replay-progress")
    }

    private func preview(_ image: CGImage) -> some View {
        Image(decorative: image, scale: 1)
            .resizable()
            .scaledToFit()
            .frame(maxWidth: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: 19))
            .accessibilityLabel("Tracked objects on frame \(frameIndex + 1)")
    }

    private func resultPanel(_ url: URL) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(isGroundTruth ? "DAVIS results" : "Demo results")
                .font(.title2.bold())
                .accessibilityAddTraits(.isHeader)
            if let latency {
                Text(String(format: "%.0f ms / frame", latency))
                    .font(.title2.weight(.semibold).monospacedDigit())
                Text("Mean tracking latency").font(.footnote).foregroundStyle(.secondary)
            }
            if let meanIoU {
                Text(String(format: isGroundTruth ? "%.4f region IoU vs. DAVIS" : "%.4f mask IoU vs. PyTorch", meanIoU))
                    .font(.subheadline.monospacedDigit())
            }
            ShareLink(item: BenchmarkReportFile(url: url),
                      preview: SharePreview("Benchmark results", image: Image(systemName: "doc.text"))) {
                Label("Export results JSON", systemImage: "square.and.arrow.up")
            }
            .buttonStyle(WorkspacePrimaryButton())
        }
        .workspacePanel()
    }

    private var trackingSettings: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Compute units", selection: $compute) {
                        ForEach(TrackingCompute.allCases, id: \.self) { option in
                            Text(option.rawValue).tag(option)
                        }
                    }
                    Picker("Refinement", selection: $cadence) {
                        ForEach(RefinementCadence.allCases, id: \.self) { option in
                            Text(option.title).tag(option)
                        }
                    }
                    Toggle("Pre-warm models (test)", isOn: $prewarm)
                    Toggle("Decouple live refinement (async)", isOn: $decoupledLive)
                    Toggle("Decouple demo/DAVIS refinement", isOn: $decoupledBenchmark)
                } footer: {
                    Text("DeAOT tracks every selected frame. Refinement controls how often DINO and EfficientViT-SAM run. Decoupled mode runs refinement asynchronously so tracker frames never stall waiting on SAM/DINO.")
                }
            }
            .navigationTitle("Tracking settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { showSettings = false } } }
        }
    }

    private func start(benchmark: URL? = nil) {
        let isDAVIS = benchmark != nil
        let mode = isDAVIS ? "davis" : "demo"
        guard let resources = benchmark ?? Bundle.main.resourceURL else { return }
        frame = nil
        frameIndex = -1
        latency = nil
        meanIoU = nil
        isGroundTruth = isDAVIS
        error = nil
        report = nil
        totalFrames = TrackingFixture.demo.frameCount
        let runCadence = cadence
        let runCompute = compute
        let prewarmPasses = prewarm ? 2 : 0
        let runDecoupled = decoupledBenchmark
        let startedAt = Date()
        let os = UIDevice.current.systemVersion
        let device = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? Self.hardware()
        task = Task.detached(priority: .userInitiated) {
            let accessed = benchmark?.startAccessingSecurityScopedResource() ?? false
            defer { if accessed { benchmark?.stopAccessingSecurityScopedResource() } }
            do {
                let fixture: TrackingFixture
                if isDAVIS {
                    let manifest = resources.appendingPathComponent("benchmark.json")
                    guard FileManager.default.fileExists(atPath: manifest.path) else {
                        throw TrackingReplayError.invalid(
                            "Select the prepared DAVIS folder containing benchmark.json."
                        )
                    }
                    fixture = try JSONDecoder().decode(TrackingFixture.self, from: Data(contentsOf: manifest))
                    guard fixture.dataset == "davis", (2...330).contains(fixture.frameCount),
                          (1...3).contains(fixture.objectCount ?? 0),
                          [fixture.width, fixture.height, fixture.trackerWidth, fixture.trackerHeight,
                           fixture.gridHeight, fixture.gridWidth, fixture.dinoRows, fixture.dinoCols,
                           fixture.refinerWidth, fixture.refinerHeight].allSatisfy({ $0 > 0 && $0 <= 4096 })
                    else { throw TrackingReplayError.invalid("Select a prepared DAVIS benchmark folder.") }
                } else { fixture = .demo }
                let runFrameCount = fixture.frameCount
                await MainActor.run { totalFrames = runFrameCount }
                var evaluation = if isDAVIS {
                    try DemoEvaluation(groundTruth: resources.appendingPathComponent("GroundTruth.bin"), fixture: fixture)
                } else {
                    try DemoEvaluation(resources: resources, fixture: fixture, cadence: runCadence)
                }
                var initializationProfile: TrackingInitialization?
                var frameStages: [TrackingFrameProfile] = []
                let replay = TrackingReplay(resources: resources, fixture: fixture, compute: runCompute)
                let (initialization, timings) = try await replay.run(prewarmPasses: prewarmPasses,
                                                                     cadence: runCadence,
                                                                     decoupledRefinement: runDecoupled,
                         onInitialization: { initializationProfile = $0 },
                         onStageTiming: { frameStages.append($0) }) { index, rgb, labels in
                    evaluation.record(frame: index, labels: labels)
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
                    "objects": fixture.objectCount ?? 3, "warmupSteps": 0,
                    "prewarmPasses": prewarmPasses,
                    "refinementInterval": runCadence.rawValue,
                    "decoupledRefinement": runDecoupled,
                    "skippedFramePolicy": runDecoupled ? "async_tracker_only" : "tracker_only",
                    "seedInitializationMs": initialization, "framePreprocessingTimed": false,
                    "referenceSeedComputedOnDevice": false
                ]
                values.merge(timing) { _, measured in measured }
                if let profile = initializationProfile {
                    values["initialization"] = [
                        "modelLoadMs": profile.modelLoadMs,
                        "seedStageMs": profile.seedStageMs,
                        "totalSeedMs": profile.totalSeedMs,
                        "seedWasWarmedUp": false,
                        "prewarmMs": profile.prewarmMs
                    ] as [String: Any]
                }
                values["trackingStageTiming"] = TrackingBenchmarkReport.stageTiming(frameStages)
                let result = try evaluation.report()
                values[isDAVIS ? "accuracy" : "parity"] = result.json
                if !isDAVIS {
                    values["trackerReferenceProbe"] = try replay.benchmarkReferenceInitialization()
                }
                let url = try TrackingBenchmarkReport.write(values, prefix: mode,
                                                            startedAt: startedAt)
                let mean = timing["meanMs"] as? Double
                await MainActor.run { latency = mean; meanIoU = result.meanIoU; report = url }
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
