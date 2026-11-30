import CoreML
import UIKit

/// Keeps model work off the main actor and reuses embeddings while a photo is selected.
actor LightHQSAMService {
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
        guard let url = Bundle.main.url(
            forResource: name,
            withExtension: "mlmodelc"
        ) else {
            throw SAMError.missingModel(name)
        }

        let config = MLModelConfiguration()

        config.computeUnits = computeUnits

        return try MLModel(
            contentsOf: url,
            configuration: config
        )
    }

    private func pixelBuffer(_ image: UIImage) throws -> CVPixelBuffer {
        let size = 1024
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, size, size, kCVPixelFormatType_32BGRA,
                                        [kCVPixelBufferCGImageCompatibilityKey: true,
                                         kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary,
                                        &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw SAMError.invalidImage }
        guard CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else {
            throw SAMError.invalidImage
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: size, height: size,
                                      bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue |
                                        CGImageAlphaInfo.noneSkipFirst.rawValue) else {
            throw SAMError.invalidImage
        }
        // UIImage drawing applies camera/EXIF orientation before the square resize.
        context.translateBy(x: 0, y: CGFloat(size))
        context.scaleBy(x: 1, y: -1)
        UIGraphicsPushContext(context)
        image.draw(in: CGRect(x: 0, y: 0, width: size, height: size))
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
    case invalidImage
    case invalidOutput
    case nonfiniteOutput

    var errorDescription: String? {
        switch self {
        case .missingModel(let name): "The bundled model \(name) could not be found."
        case .invalidImage: "This photo could not be processed. Please choose another photo."
        case .invalidOutput: "The model returned an unexpected output."
        case .nonfiniteOutput: "The model returned invalid mask values. Please try another photo."
        }
    }
}
