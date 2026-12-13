import CoreML
import UIKit

/// Keeps model work off the main actor and reuses embeddings while a photo is selected.
actor LightHQSAMService {
    private var encoderBenchmarkActive = false
    private var encoder: MLModel?
    private var decoder: MLModel?
    private var cachedID: UUID?
    private var embedding: MLMultiArray?
    private var intermediate: MLMultiArray?

    func segment(image: UIImage, imageID: UUID, box: CGRect) throws -> CGImage {
        if encoder == nil { encoder = try loadModel("LightHQEncoder_FP16") }
        if decoder == nil { decoder = try loadModel("LightHQDecoder_FP16") }
        guard let encoder, let decoder else { throw SAMError.invalidOutput }
        if cachedID != imageID {
            let input = try MLDictionaryFeatureProvider(dictionary: ["image": pixelBuffer(image)])
            let output = try encoder.prediction(from: input)
            guard let features = output.featureValue(for: "image_embedding")?.multiArrayValue,
                  let detail = output.featureValue(for: "intermediate")?.multiArrayValue else {
                throw SAMError.invalidOutput
            }
            embedding = features
            intermediate = detail
            cachedID = imageID
        }
        guard let embedding, let intermediate else { throw SAMError.invalidOutput }
        let prompt = try MLMultiArray(shape: [1, 4], dataType: .float32)
        for (index, value) in [box.minX, box.minY, box.maxX, box.maxY].enumerated() {
            prompt[index] = NSNumber(value: Double(value * 1024))
        }
        #if DEBUG
        print("HQ-SAM normalized box:", box)
        print("HQ-SAM model box:", (0..<4).map { prompt[$0].floatValue })
        #endif
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "image_embedding": embedding, "intermediate": intermediate, "box": prompt
        ])
        let output = try decoder.prediction(from: input)
        guard let logits = output.featureValue(for: "mask_logits")?.multiArrayValue,
              logits.shape.map(\.intValue) == [1, 1, 256, 256] else {
            throw SAMError.invalidOutput
        }
        return try makeOverlay(logits)
    }

    func clearCache() {
        cachedID = nil
        embedding = nil
        intermediate = nil
    }

    /// Runs the three standalone LightHQ-SMem exports independently of photo segmentation.
    func benchmarkEncoderVariants(
        image: UIImage,
        family: EncoderBenchmarkFamily,
        compute: EncoderBenchmarkCompute,
        quick: Bool,
        progress: @MainActor @Sendable (String) -> Void
    ) async throws -> EncoderBenchmarkReport {
        guard !encoderBenchmarkActive else { throw SAMError.encoderBenchmarkStillRunning }
        encoderBenchmarkActive = true
        defer { encoderBenchmarkActive = false }
        try Task.checkCancellation()
        let tensor = try benchmarkImageTensor(image, side: family.imageSize, dataType: family.inputDataType)
        let input = try MLDictionaryFeatureProvider(dictionary: ["image": tensor])
        let warmups = quick ? 2 : 5
        let iterations = quick ? 5 : 50
        let variants = [
            family.baseline,
            ("int8_weights", "INT8 weight-only"),
            ("palette6", "6-bit palettized")
        ]
        var results: [EncoderBenchmarkReport.Result] = []
        for (index, variant) in variants.enumerated() {
            try Task.checkCancellation()
            let (suffix, label) = variant
            let modelProgress = "\(index + 1)/\(variants.count) · \(label)"
            results.append(try await benchmarkEncoder(name: "\(family.packageStem)_\(suffix)", label: label,
                                                       family: family, units: compute.units, input: input,
                                                       warmups: warmups, iterations: iterations) { stage in
                progress("\(modelProgress) · \(stage)")
            })
        }
        return EncoderBenchmarkReport(family: family.title, compute: compute.title, warmups: warmups,
                                      iterations: iterations, results: results)
    }

    private func benchmarkEncoder(
        name: String,
        label: String,
        family: EncoderBenchmarkFamily,
        units: MLComputeUnits,
        input: MLDictionaryFeatureProvider,
        warmups: Int,
        iterations: Int,
        progress: @MainActor @Sendable (String) -> Void
    ) async throws -> EncoderBenchmarkReport.Result {
        await progress("Loading model…")
        try Task.checkCancellation()
        print("Encoder benchmark (\(units)): loading \(family.title) · \(label)")
        let (url, configuration) = try modelLoadSettings(name, computeUnits: units)
        let loadStarted = ProcessInfo.processInfo.systemUptime
        let model = try await MLModel.load(contentsOf: url, configuration: configuration)
        let loadMs = (ProcessInfo.processInfo.systemUptime - loadStarted) * 1000
        try Task.checkCancellation()
        guard let constraint = model.modelDescription.inputDescriptionsByName["image"]?.multiArrayConstraint,
              constraint.shape.map(\.intValue) == [1, 3, family.imageSize, family.imageSize],
              constraint.dataType == family.inputDataType else {
            throw SAMError.incompatibleEncoder(name)
        }
        print("Encoder benchmark: \(label) loaded in \(milliseconds(loadMs)) ms")
        await progress("First prediction…")
        try Task.checkCancellation()
        let firstPredictionMs = try autoreleasepool {
            let (output, ms) = try measure { try model.prediction(from: input) }
            guard family.outputs.allSatisfy({ output.featureValue(for: $0)?.multiArrayValue != nil }) else {
                throw SAMError.incompatibleEncoder(name)
            }
            return ms
        }
        print("Encoder benchmark: \(label) first prediction succeeded in \(milliseconds(firstPredictionMs)) ms")
        await progress("Warming up (1/\(warmups))")
        var samples: [Double] = []
        samples.reserveCapacity(iterations)
        // The first prediction above counts as the first warm-up.
        for iteration in 1..<(warmups + iterations) {
            try Task.checkCancellation()
            let elapsed = try autoreleasepool {
                try measure { try model.prediction(from: input) }.1
            }
            if iteration < warmups {
                let completed = iteration + 1
                if completed == warmups {
                    await progress("Measuring (0/\(iterations))")
                } else {
                    await progress("Warming up (\(completed)/\(warmups))")
                }
            } else {
                samples.append(elapsed)
                if iterations <= 5 || samples.count.isMultiple(of: 5) {
                    await progress("Measuring (\(samples.count)/\(iterations))")
                }
            }
        }
        let p95 = samples.sorted()[Int(ceil(Double(samples.count) * 0.95)) - 1]
        let result = EncoderBenchmarkReport.Result(name: label, medianMs: median(samples), p95Ms: p95,
                                                   loadMs: loadMs, firstPredictionMs: firstPredictionMs)
        print("Encoder benchmark: \(label), median \(milliseconds(result.medianMs)) ms, "
              + "p95 \(milliseconds(result.p95Ms)) ms")
        return result
    }

    private func benchmarkImageTensor(
        _ image: UIImage, side: Int, dataType: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        let longest = max(image.size.width, image.size.height)
        guard longest.isFinite, longest > 0 else { throw SAMError.invalidImage }
        let scale = CGFloat(side) / longest
        let width = max(1, Int((image.size.width * scale).rounded()))
        let height = max(1, Int((image.size.height * scale).rounded()))
        let buffer = try pixelBuffer(image, width: width, height: height)
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else {
            throw SAMError.invalidImage
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { throw SAMError.invalidImage }
        let pixels = base.assumingMemoryBound(to: UInt8.self)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)

        // The standalone exports expect SAM normalization in RGB order, followed by zero padding.
        let shape: [NSNumber] = [1, 3, NSNumber(value: side), NSNumber(value: side)]
        let tensor = try MLMultiArray(shape: shape, dataType: dataType)
        let strides = tensor.strides.map(\.intValue)
        let mean: [Float] = [123.675, 116.28, 103.53]
        let std: [Float] = [58.395, 57.12, 57.375]
        func fill<Scalar: BinaryFloatingPoint>(_ values: UnsafeMutablePointer<Scalar>) {
            for channel in 0..<3 {
                let offset = channel * strides[1]
                let byte = 2 - channel
                for y in 0..<side {
                    let row = offset + y * strides[2]
                    for x in 0..<side {
                        let index = row + x * strides[3]
                        if y < height && x < width {
                            let value = Float(pixels[y * bytesPerRow + x * 4 + byte])
                            values[index] = Scalar((value - mean[channel]) / std[channel])
                        } else {
                            values[index] = 0
                        }
                    }
                }
            }
        }
        switch dataType {
        case .float16: fill(tensor.dataPointer.assumingMemoryBound(to: Float16.self))
        case .float32: fill(tensor.dataPointer.assumingMemoryBound(to: Float.self))
        default: throw SAMError.invalidImage
        }
        return tensor
    }

    /// Measures fresh encoder and decoder predictions, without changing the segmentation cache.
    func benchmark(image: UIImage, box: CGRect, iterations: Int = 30) throws {
        guard iterations > 0 else { return }
        let imageInput = try MLDictionaryFeatureProvider(dictionary: ["image": pixelBuffer(image)])
        let prompt = try MLMultiArray(shape: [1, 4], dataType: .float32)
        for (index, value) in [box.minX, box.minY, box.maxX, box.maxY].enumerated() {
            prompt[index] = NSNumber(value: Double(value * 1024))
        }
        // Load each configuration separately so four additional models aren't retained together.
        for (label, units) in [("CPU only", MLComputeUnits.cpuOnly),
                               ("CPU + GPU", MLComputeUnits.cpuAndGPU)] {
            try Task.checkCancellation()
            try benchmarkConfiguration(label: label, units: units, imageInput: imageInput,
                                       prompt: prompt, iterations: iterations)
        }
    }

    private func benchmarkConfiguration(
        label: String,
        units: MLComputeUnits,
        imageInput: MLDictionaryFeatureProvider,
        prompt: MLMultiArray,
        iterations: Int
    ) throws {
        let encoder = try loadModel("LightHQEncoder_FP16", computeUnits: units)
        let decoder = try loadModel("LightHQDecoder_FP16", computeUnits: units)
        let warmups = 5
        var encoderTimes: [Double] = []
        var decoderTimes: [Double] = []
        var combinedTimes: [Double] = []
        print("HQ-SAM benchmark starting: \(label), \(warmups) warmups + \(iterations) iterations")

        for iteration in 0..<(warmups + iterations) {
            try Task.checkCancellation()
            // Release prediction temporaries after each iteration to avoid accumulating memory.
            let times = try autoreleasepool {
                let (features, encoderMS) = try measure {
                    try encoder.prediction(from: imageInput)
                }
                guard let embedding = features.featureValue(for: "image_embedding")?.multiArrayValue,
                      let intermediate = features.featureValue(for: "intermediate")?.multiArrayValue else {
                    throw SAMError.invalidOutput
                }
                let decoderInput = try MLDictionaryFeatureProvider(dictionary: [
                    "image_embedding": embedding, "intermediate": intermediate, "box": prompt
                ])
                try Task.checkCancellation()
                let (_, decoderMS) = try measure {
                    try decoder.prediction(from: decoderInput)
                }
                return (encoderMS, decoderMS)
            }
            if iteration >= warmups {
                encoderTimes.append(times.0)
                decoderTimes.append(times.1)
                combinedTimes.append(times.0 + times.1)
            }
        }
        let combinedMedian = median(combinedTimes)
        print("""

        ═══════════════════════════════════════════
               LIGHT HQ-SAM BENCHMARK
        ═══════════════════════════════════════════
        Compute:             \(label)
        Models:              FP16 encoder + decoder
        Warmups:             \(warmups)
        Iterations:          \(iterations)
        Encoder median:      \(milliseconds(median(encoderTimes))) ms
        Decoder median:      \(milliseconds(median(decoderTimes))) ms
        Prediction sum median: \(milliseconds(combinedMedian)) ms
        Model-only rate:     \(milliseconds(1000 / max(combinedMedian, 0.001))) runs/s
        ───────────────────────────────────────────
        Median of paired encoder + decoder times.
        Excludes model loading, preprocessing,
        feature-provider construction, mask rendering,
        and UI. Wall-clock time, not GPU-only time.
        CPU + GPU permits Core ML to choose either.
        OS: \(ProcessInfo.processInfo.operatingSystemVersionString)
        Thermal state: \(ProcessInfo.processInfo.thermalState.rawValue)
        ═══════════════════════════════════════════

        """)
    }

    private func measure<T>(_ operation: () throws -> T) rethrows -> (T, Double) {
        let start = ProcessInfo.processInfo.systemUptime
        let result = try operation()
        return (result, (ProcessInfo.processInfo.systemUptime - start) * 1000)
    }

    private func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count.isMultiple(of: 2)
            ? (sorted[middle - 1] + sorted[middle]) / 2
            : sorted[middle]
    }

    private func milliseconds(_ value: Double) -> String {
        String(format: "%.2f", value)
    }

    private func loadModel(
        _ name: String,
        computeUnits: MLComputeUnits = .cpuAndGPU
    ) throws -> MLModel {
        let (url, configuration) = try modelLoadSettings(name, computeUnits: computeUnits)
        return try MLModel(contentsOf: url, configuration: configuration)
    }

    private func modelLoadSettings(
        _ name: String, computeUnits: MLComputeUnits
    ) throws -> (URL, MLModelConfiguration) {
        guard let url = Bundle.main.url(
            forResource: name,
            withExtension: "mlmodelc"
        ) else {
            throw SAMError.missingModel(name)
        }

        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        return (url, configuration)
    }

    private func pixelBuffer(_ image: UIImage, width: Int = 1024, height: Int = 1024) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
                                        [kCVPixelBufferCGImageCompatibilityKey: true,
                                         kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary,
                                        &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw SAMError.invalidImage }
        guard CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else {
            throw SAMError.invalidImage
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height,
                                      bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue |
                                        CGImageAlphaInfo.noneSkipFirst.rawValue) else {
            throw SAMError.invalidImage
        }
        // UIImage drawing applies camera/EXIF orientation.
        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1, y: -1)
        UIGraphicsPushContext(context)
        image.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        UIGraphicsPopContext()
        return buffer
    }

    private func makeOverlay(_ logits: MLMultiArray) throws -> CGImage {
        let side = 1024
        let rowStride = logits.strides[2].intValue
        let columnStride = logits.strides[3].intValue
        var values = [Float](repeating: 0, count: 256 * 256)
        for y in 0..<256 {
            for x in 0..<256 { values[y * 256 + x] = logits[y * rowStride + x * columnStride].floatValue }
        }
        let nonfiniteCount = values.reduce(0) { $0 + ($1.isFinite ? 0 : 1) }
        #if DEBUG
        let finiteValues = values.filter { $0.isFinite }
        let positiveCount = values.reduce(0) { $0 + ($1 > 0 ? 1 : 0) }
        print("HQ-SAM logits shape:", logits.shape, "strides:", logits.strides)
        print("HQ-SAM finite logits min/max:", finiteValues.min() ?? 0, finiteValues.max() ?? 0)
        print("HQ-SAM positive logits (%):", Float(positiveCount) / Float(values.count) * 100,
              "nonfinite logits:", nonfiniteCount)
        #endif
        guard nonfiniteCount == 0 else { throw SAMError.nonfiniteOutput }
        var pixels = [UInt8](repeating: 0, count: side * side * 4)
        // Bilinear interpolation of logits before thresholding, matching align_corners=False.
        for y in 0..<side {
            let sourceY = max(0, min(255, (Float(y) + 0.5) / 4 - 0.5))
            let y0 = Int(sourceY), y1 = min(255, y0 + 1)
            let fy = sourceY - Float(y0)
            for x in 0..<side {
                let sourceX = max(0, min(255, (Float(x) + 0.5) / 4 - 0.5))
                let x0 = Int(sourceX), x1 = min(255, x0 + 1)
                let fx = sourceX - Float(x0)
                let top = values[y0 * 256 + x0] * (1 - fx) + values[y0 * 256 + x1] * fx
                let bottom = values[y1 * 256 + x0] * (1 - fx) + values[y1 * 256 + x1] * fx
                if top * (1 - fy) + bottom * fy > 0 {
                    let i = (y * side + x) * 4
                    pixels[i] = 0
                    pixels[i + 1] = 110
                    pixels[i + 2] = 55
                    pixels[i + 3] = 110
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let result = CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32,
                                   bytesPerRow: side * 4, space: CGColorSpaceCreateDeviceRGB(),
                                   bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                   provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            throw SAMError.invalidOutput
        }
        return result
    }
}

enum SAMError: LocalizedError {
    case missingModel(String)
    case incompatibleEncoder(String)
    case encoderBenchmarkStillRunning
    case invalidImage
    case invalidOutput
    case nonfiniteOutput

    var errorDescription: String? {
        switch self {
        case .missingModel(let name): "The bundled model \(name) could not be found."
        case .incompatibleEncoder(let name): "The bundled encoder \(name) has an unexpected input or output."
        case .encoderBenchmarkStillRunning: "A previous encoder benchmark is still waiting for Core ML. Stop and relaunch the app if it does not return."
        case .invalidImage: "This photo could not be processed. Please choose another photo."
        case .invalidOutput: "The model returned an unexpected output."
        case .nonfiniteOutput: "The model returned invalid mask values. Please try another photo."
        }
    }
}

nonisolated enum EncoderBenchmarkCompute: Sendable {
    case all
    case cpuAndGPU
    case cpuAndNeuralEngine
    case cpuOnly

    var units: MLComputeUnits {
        switch self {
        case .all: .all
        case .cpuAndGPU: .cpuAndGPU
        case .cpuAndNeuralEngine: .cpuAndNeuralEngine
        case .cpuOnly: .cpuOnly
        }
    }

    var title: String {
        switch self {
        case .all: "All compute units (CPU + GPU + Neural Engine)"
        case .cpuAndGPU: "CPU + GPU"
        case .cpuAndNeuralEngine: "CPU + Neural Engine"
        case .cpuOnly: "CPU only"
        }
    }
}

nonisolated enum EncoderBenchmarkFamily: CaseIterable, Hashable, Sendable {
    case lightHQSAM
    case lightHQSAMiOS18
    case efficientViTSAM
    case efficientViTSAMMixed

    var title: String {
        switch self {
        case .lightHQSAM: "Light HQ-SAM"
        case .lightHQSAMiOS18: "Light HQ-SAM (iOS 18 export)"
        case .efficientViTSAM: "EfficientViT-SAM L0"
        case .efficientViTSAMMixed: "EfficientViT-SAM L0 (Mixed precision)"
        }
    }
    var imageSize: Int { isLightHQSAM ? 1024 : 512 }
    var inputDataType: MLMultiArrayDataType { self == .efficientViTSAMMixed ? .float32 : .float16 }
    var baseline: (String, String) {
        self == .efficientViTSAMMixed ? ("baseline", "Mixed-precision baseline") : ("fp16", "FP16")
    }
    var packageStem: String {
        switch self {
        case .lightHQSAM: "refiner_image_encoder"
        case .lightHQSAMiOS18: "refiner_image_encoder_ios18"
        case .efficientViTSAM: "efficientvit_sam_l0_encoder"
        case .efficientViTSAMMixed: "efficientvit_sam_l0_mixed"
        }
    }
    var outputs: [String] {
        isLightHQSAM ? ["image_embeddings", "hq_features"] : ["image_embeddings"]
    }
    private var isLightHQSAM: Bool {
        self == .lightHQSAM || self == .lightHQSAMiOS18
    }
}

nonisolated struct EncoderBenchmarkReport: Identifiable, Sendable {
    struct Result: Identifiable, Sendable {
        let name: String
        let medianMs: Double
        let p95Ms: Double
        let loadMs: Double
        let firstPredictionMs: Double

        var id: String { name }
    }

    let id = UUID()
    let family: String
    let compute: String
    let warmups: Int
    let iterations: Int
    let results: [Result]
}
