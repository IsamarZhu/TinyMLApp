import Accelerate
import CoreML
import Foundation
import os

/// Stage intervals for Instruments (Points of Interest track). Pair with the Core ML instrument.
nonisolated let trackingSignposter = OSSignposter(subsystem: "TinyMLApp.Tracking", category: .pointsOfInterest)

enum TrackingReplayError: LocalizedError {
    case missing(String)
    case invalid(String)

    var errorDescription: String? {
        switch self {
        case .missing(let name): return "Missing demo resource: \(name)."
        case .invalid(let message): return message
        }
    }
}

nonisolated struct TrackingFixture: Codable, Sendable {
    let clip: String
    let frameCount, width, height: Int
    let trackerHeight, trackerWidth, gridHeight, gridWidth: Int
    let dinoRows, dinoCols, refinerHeight, refinerWidth: Int

    var objectCount: Int? = nil
    var dataset: String? = nil

    static let demo = Self(clip: "1001_3iEIq5HBY1s", frameCount: 45, width: 640, height: 360,
                           trackerHeight: 353, trackerWidth: 641, gridHeight: 23, gridWidth: 41,
                           dinoRows: 21, dinoCols: 37, refinerHeight: 576, refinerWidth: 1024)
}

nonisolated enum RefinementCadence: Int, CaseIterable, Sendable {
    case everyFrame = 1
    case everyThirdFrame = 3

    var title: String {
        switch self {
        case .everyFrame: "Every frame"
        case .everyThirdFrame: "Every 3 frames"
        }
    }
}

nonisolated struct RefinementSchedule {
    let cadence: RefinementCadence
    private var memoryPending = false

    init(cadence: RefinementCadence) { self.cadence = cadence }

    // Frame zero is the reference. Match the Python scheduler's 1, 1+n, … phase.
    mutating func step(_ index: Int) -> (refine: Bool, writeMemory: Bool) {
        if index.isMultiple(of: 30) { memoryPending = true }
        let refine = (index - 1).isMultiple(of: cadence.rawValue)
        let write = refine && memoryPending
        if write { memoryPending = false }
        return (refine, write)
    }
}

nonisolated enum TrackingCompute: String, CaseIterable, Sendable {
    case cpu = "CPU only"
    case cpuAndGPU = "CPU + GPU"
    case cpuAndNeuralEngine = "CPU + Neural Engine"
    case all = "All compute units"

    var units: MLComputeUnits {
        switch self {
        case .cpu: .cpuOnly
        case .cpuAndGPU: .cpuAndGPU
        case .cpuAndNeuralEngine: .cpuAndNeuralEngine
        case .all: .all
        }
    }
}

nonisolated struct TrackingInitialization: Sendable {
    let modelLoadMs: [String: Double]
    let seedStageMs: [String: Double]
    let totalSeedMs: Double
    /// Per-model pre-warm prediction times, one entry per pass. Empty when pre-warming is off.
    var prewarmMs: [String: [Double]] = [:]
}

nonisolated struct TrackingFrameProfile: Sendable {
    let index: Int
    let milliseconds: [String: Double]
    let longTermTokens: Int
    let longTermWriteScheduled: Bool
}

nonisolated private struct ModelStepTiming {
    let enabled: Bool
    private(set) var milliseconds: [String: Double] = [:]

    mutating func record(_ name: String, milliseconds value: Double) {
        if enabled { milliseconds[name] = value }
    }

    mutating func measure<T>(_ name: StaticString, _ work: () throws -> T) rethrows -> T {
        let interval = trackingSignposter.beginInterval(name)
        defer { trackingSignposter.endInterval(name, interval) }
        guard enabled else { return try work() }
        let start = ProcessInfo.processInfo.systemUptime
        let result = try work()
        milliseconds["\(name)"] = 1000 * (ProcessInfo.processInfo.systemUptime - start)
        return result
    }
}

/// Maps SAM's 256x256 low-resolution mask logits straight to frame pixels.
///
/// SAM's postprocessing (and the earlier Swift port) resizes 256x256 -> 1024x1024 (the padded
/// square), crops the top-left refinerHeight x refinerWidth image region, then resizes that to the
/// frame. Every step is bilinear (align_corners=False) and works on rows and columns separately,
/// so the whole chain is fixed per-axis weights: frame = rows (H x k) * logits (k x 256) * columns^T.
/// Only the first k logit rows can reach the frame; the rest cover SAM's padding.
nonisolated struct SAMMaskResize: Sendable {
    let height, width, rowsUsed: Int
    let rows: [Float]      // height x rowsUsed
    let columnsT: [Float]  // 256 x width

    init(frameHeight: Int, frameWidth: Int, refinerHeight: Int, refinerWidth: Int) {
        let rowChain = Self.multiply(Self.bilinear(from: refinerHeight, to: frameHeight), frameHeight, refinerHeight,
                                     Array(Self.bilinear(from: 256, to: 1024).prefix(refinerHeight * 256)), 256)
        let columnChain = Self.multiply(Self.bilinear(from: refinerWidth, to: frameWidth), frameWidth, refinerWidth,
                                        Array(Self.bilinear(from: 256, to: 1024).prefix(refinerWidth * 256)), 256)
        // Trim logit rows that never receive weight (SAM's bottom padding).
        var used = 0
        for row in 0..<frameHeight {
            for column in 0..<256 where rowChain[row * 256 + column] != 0 { used = max(used, column + 1) }
        }
        height = frameHeight
        width = frameWidth
        rowsUsed = used
        rows = (0..<frameHeight).flatMap { rowChain[($0 * 256)..<($0 * 256 + used)] }
        columnsT = (0..<256).flatMap { column in (0..<frameWidth).map { columnChain[$0 * 256 + column] } }
    }

    /// Thresholded frame mask for the 256x256 logits starting at `offset`.
    func mask(_ logits: [Float], offset: Int) -> [Bool] {
        var partial = [Float](repeating: 0, count: height * 256)
        var frame = [Float](repeating: 0, count: height * width)
        logits.withUnsafeBufferPointer { source in
            vDSP_mmul(rows, 1, source.baseAddress! + offset, 1, &partial, 1,
                      vDSP_Length(height), 256, vDSP_Length(rowsUsed))
        }
        vDSP_mmul(partial, 1, columnsT, 1, &frame, 1, vDSP_Length(height), vDSP_Length(width), 256)
        return frame.map { $0 > 0 }
    }

    /// Bilinear resize weights (align_corners=False), `to` x `from`, row-major.
    static func bilinear(from: Int, to: Int) -> [Float] {
        var weights = [Float](repeating: 0, count: to * from)
        for index in 0..<to {
            let location = max(0, (Float(index) + 0.5) * Float(from) / Float(to) - 0.5)
            let base = Int(location), next = min(base + 1, from - 1), fraction = location - Float(base)
            weights[index * from + base] += 1 - fraction
            weights[index * from + next] += fraction
        }
        return weights
    }

    private static func multiply(_ a: [Float], _ m: Int, _ p: Int, _ b: [Float], _ n: Int) -> [Float] {
        var result = [Float](repeating: 0, count: m * n)
        vDSP_mmul(a, 1, b, 1, &result, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(p))
        return result
    }
}

// Matches the repository's 640-wide, three-object benchmark fixture.
nonisolated struct TrackingReplay: Sendable {
    let fixture: TrackingFixture
    private var pixels: Int { fixture.width * fixture.height }
    private var grid: Int { fixture.gridHeight * fixture.gridWidth }
    private let channels = [128, 512, 512]
    private let names = ["k", "v", "id"]
    let resources: URL
    let compute: TrackingCompute
    private let maskResize: SAMMaskResize

    init(resources: URL, fixture: TrackingFixture = .demo, compute: TrackingCompute = .cpu) {
        self.resources = resources
        self.fixture = fixture
        self.compute = compute
        maskResize = SAMMaskResize(frameHeight: fixture.height, frameWidth: fixture.width,
                                   refinerHeight: fixture.refinerHeight, refinerWidth: fixture.refinerWidth)
    }

    private struct Entry {
        let frame: Int
        let descriptor: [Float]?
        let features: [[Float]]
    }

    static func resourceURL(_ name: String, in resources: URL) -> URL? {
        let direct = resources.appendingPathComponent(name)
        let nested = resources.appendingPathComponent("TrackingDemo").appendingPathComponent(name)
        return [nested, direct].first { FileManager.default.fileExists(atPath: $0.path) }
    }

    private func data(_ name: String) throws -> Data {
        guard let url = Self.resourceURL(name, in: resources) else {
            throw TrackingReplayError.missing(name)
        }
        return try Data(contentsOf: url)
    }

    private func floats(_ name: String) throws -> [Float] {
        let bytes = try data(name)
        guard bytes.count.isMultiple(of: 4) else { throw TrackingReplayError.invalid("Invalid tensor: \(name)") }
        return bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    private func array(_ values: [Float], _ dimensions: [Int]) throws -> MLMultiArray {
        guard dimensions.reduce(1, *) == values.count else {
            throw TrackingReplayError.invalid("Unexpected tensor length for shape \(dimensions).")
        }
        let tensor = try MLMultiArray(shape: dimensions.map { NSNumber(value: $0) }, dataType: .float32)
        tensor.withUnsafeMutableBufferPointer(ofType: Float.self) { target, _ in
            _ = target.initialize(from: values)
        }
        return tensor
    }

    private func values(_ tensor: MLMultiArray) -> [Float] {
        let shape = tensor.shape.map(\.intValue)
        return tensor.withUnsafeBufferPointer(ofType: Float.self) { source in
            let strides = tensor.strides.map(\.intValue)
            if shape.indices.reversed().reduce((1, true), { state, i in
                (state.0 * shape[i], state.1 && (shape[i] == 1 || strides[i] == state.0))
            }).1 {
                return Array(source.prefix(tensor.count))
            }
            return (0..<tensor.count).map { linear in
                var index = linear
                var offset = 0
                for axis in shape.indices.reversed() {
                    offset += (index % shape[axis]) * strides[axis]
                    index /= shape[axis]
                }
                return source[offset]
            }
        }
    }

    private func model(_ name: String) throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = compute.units
        let compiled = resources.appendingPathComponent(name + "_FP32.mlmodelc")
        if FileManager.default.fileExists(atPath: compiled.path) {
            return try MLModel(contentsOf: compiled, configuration: configuration)
        }
        let source = resources.appendingPathComponent(name + "_FP32.mlpackage")
        guard FileManager.default.fileExists(atPath: source.path) else {
            throw TrackingReplayError.missing(name)
        }
        return try MLModel(contentsOf: MLModel.compileModel(at: source), configuration: configuration)
    }

    private func output(_ result: MLFeatureProvider, _ name: String) throws -> MLMultiArray {
        guard let tensor = result.featureValue(for: name)?.multiArrayValue else {
            throw TrackingReplayError.missing(name)
        }
        return tensor
    }

    private func infer(_ model: MLModel, _ inputs: [String: MLMultiArray]) throws -> MLFeatureProvider {
        try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
    }

    // Uses the demo RGB frame and supplied annotation with the live initializer.
    // The timed replay keeps its existing seed for parity with older reports.
    func benchmarkReferenceInitialization() throws -> [String: Double] {
        var timings: [String: Double] = [:]
        let loadStart = ProcessInfo.processInfo.systemUptime
        let reference = try model("DeAOTTReference")
        timings["modelLoadMs"] = 1000 * (ProcessInfo.processInfo.systemUptime - loadStart)
        let labels = Array(try data("labels.bin"))
        let rgb = try data("rgb_0.bin")

        let start = ProcessInfo.processInfo.systemUptime
        let prepared = try prepare(rgb, refine: false)
        let mask = try oneHot(labels)
        let predictionStart = ProcessInfo.processInfo.systemUptime
        timings["inputPreparationMs"] = 1000 * (predictionStart - start)
        let prediction = try infer(reference, ["image": prepared.tracker, "one_hot": mask])
        let packingStart = ProcessInfo.processInfo.systemUptime
        timings["trackerReferencePredictionMs"] = 1000 * (packingStart - predictionStart)
        let memory = try referenceMemory(prediction, labels: labels, objectCount: 3)
        withExtendedLifetime(memory) {}
        let end = ProcessInfo.processInfo.systemUptime
        timings["trackerMemorySetupMs"] = 1000 * (end - packingStart)
        timings["totalMsExcludingModelLoad"] = 1000 * (end - start)
        return timings
    }

    private func referenceMemory(_ prediction: MLFeatureProvider, labels: [UInt8], objectCount: Int)
        throws -> (short: [[Float]], long: [[[Float]]]) {
        let current = try ["key", "value", "id_value"].map { values(try output(prediction, $0)) }
        let gridLabels = labelsOnGrid(labels)
        let long = try (0...objectCount).map { object in
            let cells = gridLabels.indices.filter { Int(gridLabels[$0]) == object }
            guard !cells.isEmpty else {
                throw TrackingReplayError.invalid("Object \(object) has no tracker cells. Draw larger, distinct boxes.")
            }
            return sliceMemory(current, cells)
        }
        return (spatialMemory(current), long)
    }

    /// Runs each model on zero-filled inputs with the shapes the first tracking steps use, so Core ML's
    /// one-time per-shape setup happens here instead of inside frame 1. Values don't matter; shapes do.
    /// The tracker step is warmed at one and two long-term memory frames (the seed, and the first write).
    private func prewarm(passes: Int, tracker: MLModel, writer: MLModel, encoder: MLModel, decoder: MLModel,
                         appearance: MLModel, reference: MLModel?) throws -> [String: [Double]] {
        func zeros(_ shape: [Int]) throws -> MLMultiArray {
            try array([Float](repeating: 0, count: shape.reduce(1, *)), shape)
        }
        let trackerImage = try zeros([1, 3, fixture.trackerHeight, fixture.trackerWidth])
        let oneHot = try zeros([1, 11, fixture.trackerHeight, fixture.trackerWidth])
        let refinerImage = try zeros([1, 3, 512, 512])
        let dinoImage = try zeros([1, 3, fixture.dinoRows * 14, fixture.dinoCols * 14])
        // The decoder always receives three boxes (unused slots repeat the last box).
        let boxes = try array(Array(repeating: [Float(0), 0, 64, 64], count: 3).flatMap { $0 }, [3, 4])
        // Every grid cell belongs to exactly one object (background included), so the seed's
        // long-term memory holds `grid` tokens, and each long-term write adds another `grid`.
        let stepInputs: [(String, [String: MLMultiArray])] = try [1, 2].map { frames in
            var inputs = ["image": trackerImage]
            for (channel, name) in ["k", "v", "id_v"].enumerated() {
                inputs["long_" + name] = try zeros([frames * grid, 1, channels[channel]])
                inputs["short_" + name] = try zeros([1, channels[channel], fixture.gridHeight, fixture.gridWidth])
            }
            return (frames == 1 ? "trackerStep" : "trackerStepLongMemory\(frames)x", inputs)
        }
        var times: [String: [Double]] = [:]
        func timed(_ name: String, _ work: () throws -> MLFeatureProvider) throws -> MLFeatureProvider {
            let interval = trackingSignposter.beginInterval("prewarm", "\(name)")
            defer { trackingSignposter.endInterval("prewarm", interval) }
            let start = ProcessInfo.processInfo.systemUptime
            let result = try work()
            times[name, default: []].append(1000 * (ProcessInfo.processInfo.systemUptime - start))
            return result
        }
        for _ in 0..<passes {
            try Task.checkCancellation()
            try autoreleasepool {
                let encoded = try timed("refinerEncoder") { try infer(encoder, ["image": refinerImage]) }
                let embedding = try output(encoded, "image_embedding")
                _ = try timed("refinerDecoder") {
                    try infer(decoder, ["image_embedding": embedding, "boxes": boxes])
                }
                _ = try timed("dino") { try infer(appearance, ["image": dinoImage]) }
                for (name, inputs) in stepInputs {
                    _ = try timed(name) { try infer(tracker, inputs) }
                }
                _ = try timed("trackerMemoryWrite") { try infer(writer, ["one_hot": oneHot]) }
                if let reference {
                    _ = try timed("trackerReference") {
                        try infer(reference, ["image": trackerImage, "one_hot": oneHot])
                    }
                }
            }
        }
        return times
    }

    private struct RefinementOutput: Sendable {
        let frameIndex: Int
        let labels: [UInt8]
        let tokens: [Float]
        let currentKV: [[Float]]
        let writeMemory: Bool
        let elapsedMs: Double
    }

    private final class RefinerModels: @unchecked Sendable {
        let encoder: MLModel
        let decoder: MLModel
        let appearance: MLModel
        let writer: MLModel

        init(encoder: MLModel, decoder: MLModel, appearance: MLModel, writer: MLModel) {
            self.encoder = encoder
            self.decoder = decoder
            self.appearance = appearance
            self.writer = writer
        }
    }

    private final class RefinementCoordinator: @unchecked Sendable {
        private let lock = NSLock()
        private var busy = false
        private var completed: RefinementOutput?
        private var currentTask: Task<Void, Never>?

        var isBusy: Bool { lock.withLock { busy } }

        func tryStart(_ work: @escaping @Sendable () async -> RefinementOutput?) -> Bool {
            let started = lock.withLock { () -> Bool in
                guard !busy else { return false }
                busy = true
                return true
            }
            guard started else { return false }
            let task = Task.detached(priority: .utility) {
                let result = await work()
                self.lock.withLock {
                    if let result { self.completed = result }
                    self.busy = false
                    self.currentTask = nil
                }
            }
            lock.withLock {
                if busy { currentTask = task }
            }
            return true
        }

        func takeCompleted() -> RefinementOutput? {
            lock.withLock {
                defer { completed = nil }
                return completed
            }
        }

        func cancel() {
            let task = lock.withLock { () -> Task<Void, Never>? in
                let t = currentTask
                currentTask = nil
                busy = false
                completed = nil
                return t
            }
            task?.cancel()
        }
    }

    /// `prewarmPasses > 0` is a test mode: after loading, each model runs that many throwaway
    /// predictions before the seed. Their cost is reported in `TrackingInitialization.prewarmMs`
    /// and is not part of the seed or per-frame timings.
    ///
    /// When `decoupledRefinement` is true, `DeAOTTVideoStep` and `DeAOTTMemoryWrite` run on every
    /// incoming frame without waiting for `DinoV2Small` + `EfficientViTSamL0`. Refinement executes
    /// asynchronously in the background when idle and retroactively upgrades short-term memory (if
    /// still within the 2-frame window) and long-term SMem banks upon completion.
    func run(warmup: Int = 0, prewarmPasses: Int = 0, cadence: RefinementCadence = .everyFrame,
             decoupledRefinement: Bool = false,
             firstFrame: Data? = nil, boxes: [CGRect] = [],
             nextFrame: (() async -> Data?)? = nil, liveBenchmarkLimit: Int? = nil,
             onInitialization: ((TrackingInitialization) async -> Void)? = nil,
             onStageTiming: ((TrackingFrameProfile) async -> Void)? = nil,
             onFrame: (Int, Data, [UInt8]) async -> Void) async throws -> (Double, [Double]) {
        func measured<T>(_ name: String, _ times: inout [String: Double], _ work: () throws -> T) rethrows -> T {
            let interval = trackingSignposter.beginInterval("setup", "\(name)")
            defer { trackingSignposter.endInterval("setup", interval) }
            let start = ProcessInfo.processInfo.systemUptime
            let result = try work()
            times[name] = (ProcessInfo.processInfo.systemUptime - start) * 1000
            return result
        }

        var loadTimes: [String: Double] = [:]
        let tracker = try measured("trackerStep", &loadTimes) { try model("DeAOTTVideoStep") }
        let writer = try measured("trackerMemoryWrite", &loadTimes) { try model("DeAOTTMemoryWrite") }
        let encoder = try measured("refinerEncoder", &loadTimes) { try model("EfficientViTSamL0Encoder") }
        let decoder = try measured("refinerDecoder", &loadTimes) { try model("EfficientViTSamL0Decoder") }
        let appearance = try measured("dino", &loadTimes) { try model("DinoV2Small") }
        // Dedicated writer for the background refiner so fast tracker steps never contend on `writer`.
        let asyncWriter = decoupledRefinement ? try model("DeAOTTMemoryWrite") : writer
        let reference = try firstFrame.map { _ in
            try measured("trackerReference", &loadTimes) { try model("DeAOTTReference") }
        }
        let prewarmTimes = prewarmPasses > 0
            ? try prewarm(passes: prewarmPasses, tracker: tracker, writer: writer, encoder: encoder,
                          decoder: decoder, appearance: appearance, reference: reference)
            : [:]
        let refinerModels = RefinerModels(encoder: encoder, decoder: decoder, appearance: appearance, writer: asyncWriter)
        func replay(_ count: Int, warmingUp: Bool) async throws -> (Double, [Double]) {
            let started = ProcessInfo.processInfo.systemUptime
            var seedTimes: [String: Double] = [:]
            let initial: [UInt8]
            var banks: [[Entry]]
            var short: [[Float]]
            let objectCount: Int
            if let firstFrame, let reference {
                guard (1...3).contains(boxes.count), nextFrame != nil, !warmingUp else {
                    throw TrackingReplayError.invalid("Draw one to three boxes before starting live tracking.")
                }
                objectCount = boxes.count
                let prepared = try measured("framePreprocessing", &seedTimes) { try prepare(firstFrame, refine: true) }
                guard let refinement = prepared.refinement else {
                    throw TrackingReplayError.invalid("Missing first-frame refiner input.")
                }
                initial = try measured("refinerBoxMasks", &seedTimes) {
                    try seedLabels(boxes: boxes, image: refinement.image, encoder: encoder, decoder: decoder)
                }
                let mask = try measured("trackerMaskPreparation", &seedTimes) { try oneHot(initial) }
                let result = try measured("trackerReferencePrediction", &seedTimes) {
                    try infer(reference, ["image": prepared.tracker, "one_hot": mask])
                }
                let memory = try measured("trackerMemorySetup", &seedTimes) {
                    try referenceMemory(result, labels: initial, objectCount: objectCount)
                }
                short = memory.0
                let tokens = try measured("dinoPrediction", &seedTimes) {
                    values(try output(infer(appearance, ["image": refinement.dino]), "patch_tokens"))
                }
                banks = measured("dinoDescriptorPooling", &seedTimes) {
                    (0...objectCount).map { object in
                        [Entry(frame: 0, descriptor: descriptor(initial.map { Int($0) == object }, tokens),
                               features: memory.1[object])]
                    }
                }
            } else {
                objectCount = fixture.objectCount ?? 3
                let seed = try measured("trackerSeedRead", &seedTimes) {
                    (Array(try data("labels.bin")), try names.map { try floats("short_\($0).bin") },
                     try (0...objectCount).map { object in
                         try names.map { try floats("seed_\(object)_\($0).bin") }
                     })
                }
                initial = seed.0
                short = seed.1
                let dinoInput = try measured("dinoInputRead", &seedTimes) {
                    try array(floats("dino_0.bin"), [1, 3, fixture.dinoRows * 14, fixture.dinoCols * 14])
                }
                let tokens = try measured("dinoPrediction", &seedTimes) {
                    values(try output(infer(appearance, ["image": dinoInput]), "patch_tokens"))
                }
                banks = measured("dinoDescriptorPooling", &seedTimes) {
                    (0...objectCount).map { object in
                        [Entry(frame: 0, descriptor: descriptor(initial.map { Int($0) == object }, tokens),
                               features: seed.2[object])]
                    }
                }
            }
            var recent: [(frame: Int, spatial: [[Float]])] = [(0, short)]
            let initializationMS = 1000 * (ProcessInfo.processInfo.systemUptime - started)
            if !warmingUp {
                await onInitialization?(TrackingInitialization(modelLoadMs: loadTimes, seedStageMs: seedTimes,
                                                                totalSeedMs: initializationMS,
                                                                prewarmMs: prewarmTimes))
            }
            let preview = fixture.clip == TrackingFixture.demo.clip
            if !warmingUp { await onFrame(0, try firstFrame ?? (preview ? data("rgb_0.bin") : Data()), initial) }
            var times: [Double] = []
            var index = 1
            var schedule = RefinementSchedule(cadence: cadence)
            var asyncMemoryPending = false
            let coordinator = RefinementCoordinator()
            defer { coordinator.cancel() }
            let limit = nextFrame == nil ? count - 1 : (liveBenchmarkLimit ?? Int.max)
            while index <= limit {
                try Task.checkCancellation()
                let frame: Data
                let plan = schedule.step(index)
                let frameInterval = trackingSignposter.beginInterval("frame", "\(index)")
                defer { trackingSignposter.endInterval("frame", frameInterval) }
                var stageTiming = ModelStepTiming(enabled: !warmingUp && onStageTiming != nil)
                let start: TimeInterval
                let image: MLMultiArray
                let refinement: (image: MLMultiArray, dino: MLMultiArray)?

                if decoupledRefinement, let completed = coordinator.takeCompleted() {
                    stageTiming.measure("swiftAsyncRefinementCommit") {
                        if let recentSlot = recent.firstIndex(where: { $0.frame == completed.frameIndex }) {
                            recent[recentSlot].spatial = spatialMemory(completed.currentKV)
                            short = recent[0].spatial
                        }
                        if completed.writeMemory {
                            let resized = nearest(completed.labels, (fixture.height, fixture.width),
                                                  (fixture.trackerHeight, fixture.trackerWidth))
                            let gridLabels = nearest(resized, (fixture.trackerHeight, fixture.trackerWidth),
                                                     (fixture.gridHeight, fixture.gridWidth))
                            for object in 0...objectCount {
                                let cells = gridLabels.indices.filter { Int(gridLabels[$0]) == object }
                                guard !cells.isEmpty,
                                      let vector = descriptor(completed.labels.map({ Int($0) == object }), completed.tokens) else {
                                    continue
                                }
                                let entry = Entry(frame: completed.frameIndex, descriptor: vector,
                                                  features: sliceMemory(completed.currentKV, cells))
                                update(&banks[object], entry: entry, vector: vector)
                            }
                        }
                    }
                    stageTiming.record("asyncRefinementElapsedMs", milliseconds: completed.elapsedMs)
                }

                if let nextFrame {
                    guard let next = await nextFrame() else { break }
                    try Task.checkCancellation()
                    frame = next
                    start = ProcessInfo.processInfo.systemUptime
                    let prepared = try stageTiming.measure("swiftFramePreprocessing") {
                        try prepare(next, refine: !decoupledRefinement && plan.refine)
                    }
                    image = prepared.tracker
                    refinement = prepared.refinement
                } else {
                    frame = !warmingUp && (preview || decoupledRefinement) ? try data("rgb_\(index).bin") : Data()
                    image = try array(floats("tracker_\(index).bin"), [1, 3, fixture.trackerHeight, fixture.trackerWidth])
                    if !decoupledRefinement && plan.refine {
                        refinement = (
                            try array(floats("refiner_\(index).bin"), [1, 3, 512, 512]),
                            try array(floats("dino_\(index).bin"), [1, 3, fixture.dinoRows * 14, fixture.dinoCols * 14])
                        )
                    } else { refinement = nil }
                    start = ProcessInfo.processInfo.systemUptime
                }
                let inputs = try stageTiming.measure("swiftTrackerInputPacking") {
                    var inputs = ["image": image]
                    for (channel, name) in ["k", "v", "id_v"].enumerated() {
                        let long = banks.flatMap { $0.flatMap { $0.features[channel] } }
                        inputs["long_" + name] = try array(long, [long.count / channels[channel], 1, channels[channel]])
                        inputs["short_" + name] = try array(short[channel], [1, channels[channel], fixture.gridHeight, fixture.gridWidth])
                    }
                    return inputs
                }
                let prediction = try stageTiming.measure("trackerStep") { try infer(tracker, inputs) }
                let (scores, coarse) = try stageTiming.measure("swiftCoarseMaskProcessing") {
                    let logits = try output(prediction, "mask_logits")
                    let raw = values(logits)
                    let logitHeight = logits.shape[2].intValue, logitWidth = logits.shape[3].intValue
                    let scores = (0...objectCount).map { object in
                        resize(raw, from: (logitHeight, logitWidth), to: (fixture.height, fixture.width),
                               offset: object * logitHeight * logitWidth, aligned: true)
                    }
                    let coarse = (0..<pixels).map { pixel -> UInt8 in
                        var winner = 0
                        for object in 1...objectCount where scores[object][pixel] > scores[winner][pixel] { winner = object }
                        return UInt8(winner)
                    }
                    return (scores, coarse)
                }

                let currentK = try output(prediction, "current_k")
                let currentV = try output(prediction, "current_v")

                let features: [Float]?
                let labels: [UInt8]
                if decoupledRefinement {
                    features = nil
                    labels = coarse
                    if index.isMultiple(of: 30) { asyncMemoryPending = true }
                    let due = (index - 1).isMultiple(of: cadence.rawValue) || asyncMemoryPending
                    if due && !coordinator.isBusy {
                        let jobIndex = index
                        let jobWriteMem = asyncMemoryPending
                        let jobFrame = frame
                        let jobCoarse = coarse
                        let jobScores = scores
                        let jobK = values(currentK)
                        let jobV = values(currentV)
                        let isLiveSource = nextFrame != nil
                        let launched = coordinator.tryStart {
                            let bgInterval = trackingSignposter.beginInterval("asyncRefinement", "\(jobIndex)")
                            defer { trackingSignposter.endInterval("asyncRefinement", bgInterval) }
                            let bgStart = ProcessInfo.processInfo.systemUptime
                            do {
                                try Task.checkCancellation()
                                let refPair: (image: MLMultiArray, dino: MLMultiArray)
                                if isLiveSource {
                                    refPair = try self.prepareRefinement(jobFrame)
                                } else {
                                    refPair = (
                                        try self.array(self.floats("refiner_\(jobIndex).bin"), [1, 3, 512, 512]),
                                        try self.array(self.floats("dino_\(jobIndex).bin"),
                                                       [1, 3, self.fixture.dinoRows * 14, self.fixture.dinoCols * 14])
                                    )
                                }
                                try Task.checkCancellation()
                                let dinoOut = try self.infer(refinerModels.appearance, ["image": refPair.dino])
                                let tokens = self.values(try self.output(dinoOut, "patch_tokens"))
                                var dummyTiming = ModelStepTiming(enabled: false)
                                let refined = try self.refine(jobCoarse, jobScores, tokens, refPair.image,
                                                              refinerModels.encoder, refinerModels.decoder,
                                                              timing: &dummyTiming)
                                try Task.checkCancellation()
                                let maskInput = try self.oneHot(refined)
                                let written = try self.infer(refinerModels.writer, ["one_hot": maskInput])
                                let idV = self.values(try self.output(written, "id_v"))
                                let elapsedMs = 1000 * (ProcessInfo.processInfo.systemUptime - bgStart)
                                return RefinementOutput(
                                    frameIndex: jobIndex, labels: refined, tokens: tokens,
                                    currentKV: [jobK, jobV, idV], writeMemory: jobWriteMem,
                                    elapsedMs: elapsedMs
                                )
                            } catch {
                                return nil
                            }
                        }
                        if launched {
                            if jobWriteMem { asyncMemoryPending = false }
                            stageTiming.record("asyncRefinementDispatched", milliseconds: 1)
                        }
                    }
                } else if let refinement {
                    let dinoOutput = try stageTiming.measure("dino") {
                        try infer(appearance, ["image": refinement.dino])
                    }
                    let tokens = try stageTiming.measure("swiftDinoFeatureRead") {
                        values(try output(dinoOutput, "patch_tokens"))
                    }
                    features = tokens
                    let refineStart = stageTiming.enabled ? ProcessInfo.processInfo.systemUptime : 0
                    labels = try refine(coarse, scores, tokens, refinement.image, encoder, decoder, timing: &stageTiming)
                    if stageTiming.enabled {
                        let total = 1000 * (ProcessInfo.processInfo.systemUptime - refineStart)
                        let modelTime = (stageTiming.milliseconds["refinerEncoder"] ?? 0)
                            + (stageTiming.milliseconds["refinerDecoder"] ?? 0)
                        stageTiming.record("swiftRefinementMaskProcessing", milliseconds: max(0, total - modelTime))
                    }
                } else {
                    features = nil
                    labels = coarse
                }
                let (inputLabels, maskInput) = try stageTiming.measure("swiftMemoryMaskPacking") {
                    let resized = nearest(labels, (fixture.height, fixture.width),
                                          (fixture.trackerHeight, fixture.trackerWidth))
                    return (resized, try oneHot(resized, alreadyResized: true))
                }
                let written = try stageTiming.measure("trackerMemoryWrite") {
                    try infer(writer, ["one_hot": maskInput])
                }
                let current = try stageTiming.measure("swiftShortTermMemory") {
                    let current = [values(currentK), values(currentV),
                                       values(try output(written, "id_v"))]
                    recent.append((index, spatialMemory(current)))
                    if recent.count > 2 { recent.removeFirst() }
                    short = recent[0].spatial
                    return current
                }

                if !decoupledRefinement, plan.writeMemory, let features {
                    stageTiming.measure("swiftLongTermMemory") {
                        let gridLabels = nearest(inputLabels, (fixture.trackerHeight, fixture.trackerWidth), (fixture.gridHeight, fixture.gridWidth))
                        for object in 0...objectCount {
                            let cells = gridLabels.indices.filter { Int(gridLabels[$0]) == object }
                            guard !cells.isEmpty, let vector = descriptor(labels.map({ Int($0) == object }), features) else {
                                continue
                            }
                            let entry = Entry(frame: index, descriptor: vector, features: sliceMemory(current, cells))
                            update(&banks[object], entry: entry, vector: vector)
                        }
                    }
                }
                if nextFrame == nil || liveBenchmarkLimit != nil || stageTiming.enabled {
                    let elapsed = 1000 * (ProcessInfo.processInfo.systemUptime - start)
                    if nextFrame == nil || liveBenchmarkLimit != nil { times.append(elapsed) }
                    if stageTiming.enabled {
                        var stages = stageTiming.milliseconds
                        let overheadKeys = ["asyncRefinementElapsedMs", "asyncRefinementDispatched"]
                        let timedSum = stages.filter { !overheadKeys.contains($0.key) }.values.reduce(0, +)
                        stages["otherTrackingWork"] = max(0, elapsed - timedSum)
                        await onStageTiming?(TrackingFrameProfile(
                            index: index, milliseconds: stages,
                            longTermTokens: inputs["long_k"]?.shape[0].intValue ?? 0,
                            longTermWriteScheduled: decoupledRefinement ? asyncMemoryPending : plan.writeMemory
                        ))
                    }
                }
                if !warmingUp { await onFrame(index, frame, labels) }
                index += 1
            }
            return (initializationMS, times)
        }
        if warmup > 0 { _ = try await replay(min(warmup + 1, fixture.frameCount), warmingUp: true) }
        return try await replay(fixture.frameCount, warmingUp: false)
    }

    private func spatialMemory(_ parts: [[Float]]) -> [[Float]] {
        parts.enumerated().map { part, rows in
            (0..<rows.count).map { rows[($0 % grid) * channels[part] + $0 / grid] }
        }
    }

    private func sliceMemory(_ parts: [[Float]], _ cells: [Int]) -> [[Float]] {
        parts.enumerated().map { part, rows in
            let width = channels[part]
            return cells.flatMap { rows[($0 * width)..<(($0 + 1) * width)] }
        }
    }

    private func labelsOnGrid(_ labels: [UInt8]) -> [UInt8] {
        let input = nearest(labels, (fixture.height, fixture.width), (fixture.trackerHeight, fixture.trackerWidth))
        return nearest(input, (fixture.trackerHeight, fixture.trackerWidth), (fixture.gridHeight, fixture.gridWidth))
    }

    private func oneHot(_ labels: [UInt8], alreadyResized: Bool = false) throws -> MLMultiArray {
        let input = alreadyResized ? labels :
            nearest(labels, (fixture.height, fixture.width), (fixture.trackerHeight, fixture.trackerWidth))
        var encoded = [Float](repeating: 0, count: 11 * input.count)
        for (index, label) in input.enumerated() { encoded[Int(label) * input.count + index] = 1 }
        return try array(encoded, [1, 11, fixture.trackerHeight, fixture.trackerWidth])
    }

    private func normalizedPlanes(_ rgb: Data) throws -> [[Float]] {
        guard rgb.count == pixels * 3 else { throw TrackingReplayError.invalid("Unexpected camera frame size.") }
        let bytes = [UInt8](rgb)
        let means: [Float] = [0.485, 0.456, 0.406], deviations: [Float] = [0.229, 0.224, 0.225]
        var planes = [[Float]](repeating: [Float](repeating: 0, count: pixels), count: 3)
        for channel in 0..<3 {
            for pixel in 0..<pixels {
                let intensity = Float(bytes[3 * pixel + channel]) / 255
                planes[channel][pixel] = (intensity - means[channel]) / deviations[channel]
            }
        }
        return planes
    }

    private func resizedInput(_ planes: [[Float]], height: Int, width: Int, pad: Bool = false) throws -> MLMultiArray {
        let values = planes.flatMap { plane in
            let resized = resize(plane, from: (fixture.height, fixture.width), to: (height, width),
                                 offset: 0, aligned: false)
            return pad ? resized + [Float](repeating: 0, count: (512 - height) * width) : resized
        }
        return try array(values, [1, 3, pad ? 512 : height, width])
    }

    private func prepare(_ rgb: Data, refine: Bool) throws
        -> (tracker: MLMultiArray, refinement: (image: MLMultiArray, dino: MLMultiArray)?) {
        let planes = try normalizedPlanes(rgb)
        let tracker = try resizedInput(planes, height: fixture.trackerHeight, width: fixture.trackerWidth)
        guard refine else { return (tracker, nil) }
        return (tracker, (try resizedInput(planes, height: 288, width: 512, pad: true),
                          try resizedInput(planes, height: fixture.dinoRows * 14, width: fixture.dinoCols * 14)))
    }

    private func prepareRefinement(_ rgb: Data) throws -> (image: MLMultiArray, dino: MLMultiArray) {
        let planes = try normalizedPlanes(rgb)
        return (try resizedInput(planes, height: 288, width: 512, pad: true),
                try resizedInput(planes, height: fixture.dinoRows * 14, width: fixture.dinoCols * 14))
    }

    private func seedLabels(boxes: [CGRect], image: MLMultiArray, encoder: MLModel, decoder: MLModel) throws -> [UInt8] {
        let prompts = boxes.flatMap { box in
            [box.minX * CGFloat(fixture.refinerWidth), box.minY * CGFloat(fixture.refinerHeight),
             box.maxX * CGFloat(fixture.refinerWidth), box.maxY * CGFloat(fixture.refinerHeight)].map(Float.init)
        }
        var timing = ModelStepTiming(enabled: false)
        let result = try proposals(prompts, count: boxes.count, image: image, encoder: encoder,
                                   decoder: decoder, timing: &timing)
        let logits = values(try output(result, "mask_logits"))
        let scores = values(try output(result, "iou_scores"))
        var labels = [UInt8](repeating: 0, count: pixels)
        for slot in boxes.indices {
            let best = (0..<3).max { scores[slot * 3 + $0] < scores[slot * 3 + $1] } ?? 0
            let mask = proposalMask(logits, slot: slot, candidate: best)
            for pixel in mask.indices where mask[pixel] && labels[pixel] == 0 { labels[pixel] = UInt8(slot + 1) }
        }
        return labels
    }

    private func proposals(_ boxes: [Float], count: Int, image: MLMultiArray, encoder: MLModel,
                           decoder: MLModel, timing: inout ModelStepTiming) throws -> MLFeatureProvider {
        let lastBox = Array(boxes.suffix(4))
        let padded = boxes + Array(repeating: lastBox, count: 3 - count).flatMap { $0 }
        let prediction = try timing.measure("refinerEncoder") { try infer(encoder, ["image": image]) }
        let embedding = try output(prediction, "image_embedding")
        let boxes = try array(padded, [3, 4])
        return try timing.measure("refinerDecoder") {
            try infer(decoder, ["image_embedding": embedding, "boxes": boxes])
        }
    }

    private func proposalMask(_ logits: [Float], slot: Int, candidate: Int) -> [Bool] {
        maskResize.mask(logits, offset: (slot * 3 + candidate) * 256 * 256)
    }

    private func refine(_ coarse: [UInt8], _ scores: [[Float]], _ tokens: [Float],
                        _ image: MLMultiArray, _ encoder: MLModel, _ decoder: MLModel,
                        timing: inout ModelStepTiming) throws -> [UInt8] {
        let objects = (1..<4).filter { coarse.contains(UInt8($0)) }
        guard !objects.isEmpty else { return coarse }
        var masks = objects.map { id in coarse.map { Int($0) == id } }
        let boxes = masks.flatMap { mask -> [Float] in
            var x0 = fixture.width, y0 = fixture.height, x1 = 0, y1 = 0
            for pixel in mask.indices where mask[pixel] {
                let x = pixel % fixture.width, y = pixel / fixture.width
                x0 = min(x0, x); x1 = max(x1, x)
                y0 = min(y0, y); y1 = max(y1, y)
            }
            let xScale = Float(fixture.refinerWidth) / Float(fixture.width)
            let yScale = Float(fixture.refinerHeight) / Float(fixture.height)
            return [Float(x0) * xScale, Float(y0) * yScale,
                    Float(x1) * xScale, Float(y1) * yScale]
        }
        let decoded = try proposals(boxes, count: objects.count, image: image, encoder: encoder,
                                    decoder: decoder, timing: &timing)
        let proposals = values(try output(decoded, "mask_logits"))
        for slot in objects.indices {
            guard let reference = descriptor(masks[slot], tokens) else { continue }
            var best: Float = 0.8
            for candidate in 0..<3 {
                let mask = proposalMask(proposals, slot: slot, candidate: candidate)
                guard let vector = descriptor(mask, tokens) else { continue }
                let similarity = dot(reference, vector)
                if similarity > best {
                    best = similarity
                    masks[slot] = mask
                }
            }
        }
        return (0..<pixels).map { pixel in
            var winner = 0
            for (slot, object) in objects.enumerated() where masks[slot][pixel] {
                if Int(coarse[pixel]) == object { return UInt8(object) }
                if winner == 0 || scores[object][pixel] > scores[winner][pixel] { winner = object }
            }
            return UInt8(winner)
        }
    }

    private func descriptor(_ mask: [Bool], _ tokens: [Float]) -> [Float]? {
        var vector = [Float](repeating: 0, count: 384)
        for y in 0..<fixture.dinoRows {
            let y0 = y * fixture.height / fixture.dinoRows, y1 = ((y + 1) * fixture.height + fixture.dinoRows - 1) / fixture.dinoRows
            for x in 0..<fixture.dinoCols {
                let x0 = x * fixture.width / fixture.dinoCols, x1 = ((x + 1) * fixture.width + fixture.dinoCols - 1) / fixture.dinoCols
                var count = 0
                for row in y0..<y1 {
                    for col in x0..<x1 where mask[row * fixture.width + col] { count += 1 }
                }
                let weight = Float(count) / Float((y1 - y0) * (x1 - x0))
                let base = (y * fixture.dinoCols + x) * 384
                for channel in vector.indices { vector[channel] += weight * tokens[base + channel] }
            }
        }
        let norm = sqrt(dot(vector, vector))
        return norm.isFinite && norm > 0 ? vector.map { $0 / norm } : nil
    }

    private func dot(_ a: [Float], _ b: [Float]) -> Float {
        var sum: Float = 0
        for i in a.indices { sum += a[i] * b[i] }
        return sum
    }

    private func update(_ bank: inout [Entry], entry: Entry, vector: [Float]) {
        var bestIndex: Int?
        var bestScore = -Float.infinity
        var relevance: Float = 0
        for (index, old) in bank.enumerated() where old.frame != 0 {
            guard let descriptor = old.descriptor else { continue }
            let candidate = dot(descriptor, vector)
            let score = candidate * (1 - 0.2 / Float(entry.frame - old.frame))
            if score > bestScore || (score == bestScore && old.frame < bank[bestIndex ?? index].frame) {
                bestIndex = index
                bestScore = score
                relevance = candidate
            }
        }
        if let bestIndex, relevance >= 0.5 {
            bank[bestIndex] = entry
        } else {
            if bank.count == 10 {
                guard let bestIndex else { return }
                bank.remove(at: bestIndex)
            }
            bank.insert(entry, at: 0)
        }
    }

    private func nearest(_ input: [UInt8], _ source: (Int, Int), _ target: (Int, Int)) -> [UInt8] {
        (0..<(target.0 * target.1)).map { pixel in
            let row = (pixel / target.1) * source.0 / target.0
            let col = (pixel % target.1) * source.1 / target.1
            return input[row * source.1 + col]
        }
    }

    private func resize(_ input: [Float], from source: (Int, Int), to target: (Int, Int),
                        offset: Int, aligned: Bool) -> [Float] {
        func coordinates(_ from: Int, _ to: Int) -> [(Int, Int, Float)] {
            (0..<to).map { index in
                let location = aligned
                    ? Float(index) * Float(from - 1) / Float(to - 1)
                    : max(0, (Float(index) + 0.5) * Float(from) / Float(to) - 0.5)
                let base = Int(location)
                return (base, min(base + 1, from - 1), location - Float(base))
            }
        }
        let rows = coordinates(source.0, target.0), cols = coordinates(source.1, target.1)
        var result = [Float](repeating: 0, count: target.0 * target.1)
        for (y, row) in rows.enumerated() {
            for (x, col) in cols.enumerated() {
                let a = offset + row.0 * source.1, b = offset + row.1 * source.1
                let top = input[a + col.0] * (1 - col.2) + input[a + col.1] * col.2
                let bottom = input[b + col.0] * (1 - col.2) + input[b + col.1] * col.2
                result[y * target.1 + x] = top * (1 - row.2) + bottom * row.2
            }
        }
        return result
    }
}
