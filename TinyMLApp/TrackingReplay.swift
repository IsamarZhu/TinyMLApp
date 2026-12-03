import CoreML
import Foundation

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

    static let demo = Self(clip: "1001_3iEIq5HBY1s", frameCount: 45, width: 640, height: 360,
                           trackerHeight: 353, trackerWidth: 641, gridHeight: 23, gridWidth: 41,
                           dinoRows: 21, dinoCols: 37, refinerHeight: 576, refinerWidth: 1024)
}

// Matches the repository's 640-wide, three-object benchmark fixture.
nonisolated struct TrackingReplay: Sendable {
    let fixture: TrackingFixture
    private var pixels: Int { fixture.width * fixture.height }
    private var grid: Int { fixture.gridHeight * fixture.gridWidth }
    private let channels = [128, 512, 512]
    private let names = ["k", "v", "id"]
    let resources: URL

    init(resources: URL, fixture: TrackingFixture = .demo) {
        self.resources = resources
        self.fixture = fixture
    }

    private struct Entry {
        let frame: Int
        let descriptor: [Float]?
        let features: [[Float]]
    }

    private func data(_ name: String) throws -> Data {
        let direct = resources.appendingPathComponent(name)
        let nested = resources.appendingPathComponent("TrackingDemo").appendingPathComponent(name)
        for url in [nested, direct] where FileManager.default.fileExists(atPath: url.path) {
            return try Data(contentsOf: url)
        }
        throw TrackingReplayError.missing(name)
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
        configuration.computeUnits = .cpuOnly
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

    func run(warmup: Int = 0, firstFrame: Data? = nil, boxes: [CGRect] = [],
             nextFrame: (() async -> Data?)? = nil,
             onFrame: (Int, Data, [UInt8]) async -> Void) async throws -> (Double, [Double]) {
        let tracker = try model("DeAOTTVideoStep")
        let writer = try model("DeAOTTMemoryWrite")
        let encoder = try model("EfficientViTSamL0Encoder")
        let decoder = try model("EfficientViTSamL0Decoder")
        let appearance = try model("DinoV2Small")
        func replay(_ count: Int, warmingUp: Bool) async throws -> (Double, [Double]) {
            let started = ProcessInfo.processInfo.systemUptime
            let initial: [UInt8]
            var banks: [[Entry]]
            var short: [[Float]]
            let objectCount: Int
            if let firstFrame {
                guard (1...3).contains(boxes.count), nextFrame != nil, !warmingUp else {
                    throw TrackingReplayError.invalid("Draw one to three boxes before starting live tracking.")
                }
                objectCount = boxes.count
                let prepared = try prepare(firstFrame)
                initial = try seedLabels(boxes: boxes, image: prepared.refiner, encoder: encoder, decoder: decoder)
                let reference = try model("DeAOTTReference")
                let result = try infer(reference, ["image": prepared.tracker, "one_hot": oneHot(initial)])
                let current = try ["key", "value", "id_value"].map { values(try output(result, $0)) }
                short = spatialMemory(current)
                let tokens = values(try output(infer(appearance, ["image": prepared.dino]), "patch_tokens"))
                let gridLabels = labelsOnGrid(initial)
                banks = try (0...objectCount).map { object in
                    let cells = gridLabels.indices.filter { Int(gridLabels[$0]) == object }
                    guard !cells.isEmpty else {
                        throw TrackingReplayError.invalid("Object \(object) has no tracker cells. Draw larger, distinct boxes.")
                    }
                    return [Entry(frame: 0, descriptor: descriptor(initial.map { Int($0) == object }, tokens),
                                  features: sliceMemory(current, cells))]
                }
            } else {
                objectCount = 3
                initial = Array(try data("labels.bin"))
                short = try names.map { try floats("short_\($0).bin") }
                let firstTokens = try tokens(appearance, 0)
                banks = try (0...objectCount).map { object in
                    [Entry(frame: 0, descriptor: descriptor(initial.map { Int($0) == object }, firstTokens),
                           features: try names.map { try floats("seed_\(object)_\($0).bin") })]
                }
            }
            var recent = [short]
            let initializationMS = 1000 * (ProcessInfo.processInfo.systemUptime - started)
            let preview = fixture.clip == TrackingFixture.demo.clip
            if !warmingUp { await onFrame(0, try firstFrame ?? (preview ? data("rgb_0.bin") : Data()), initial) }
            var times: [Double] = []
            var index = 1
            while nextFrame != nil || index < count {
                try Task.checkCancellation()
                let frame: Data
                let image, refinerImage, dinoImage: MLMultiArray
                if let nextFrame {
                    guard let next = await nextFrame() else { break }
                    try Task.checkCancellation()
                    frame = next
                    (image, refinerImage, dinoImage) = try prepare(next)
                } else {
                    frame = !warmingUp && preview ? try data("rgb_\(index).bin") : Data()
                    image = try array(floats("tracker_\(index).bin"), [1, 3, fixture.trackerHeight, fixture.trackerWidth])
                    refinerImage = try array(floats("refiner_\(index).bin"), [1, 3, 512, 512])
                    dinoImage = try array(floats("dino_\(index).bin"), [1, 3, fixture.dinoRows * 14, fixture.dinoCols * 14])
                }
                let start = ProcessInfo.processInfo.systemUptime
                var inputs = ["image": image]
                for (channel, name) in ["k", "v", "id_v"].enumerated() {
                    let long = banks.flatMap { $0.flatMap { $0.features[channel] } }
                    inputs["long_" + name] = try array(long, [long.count / channels[channel], 1, channels[channel]])
                    inputs["short_" + name] = try array(short[channel], [1, channels[channel], fixture.gridHeight, fixture.gridWidth])
                }
                let prediction = try infer(tracker, inputs)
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

                let dinoOutput = try infer(appearance, ["image": dinoImage])
                let features = values(try output(dinoOutput, "patch_tokens"))
                let labels = try refine(coarse, scores, features, refinerImage, encoder, decoder)
                let inputLabels = nearest(labels, (fixture.height, fixture.width), (fixture.trackerHeight, fixture.trackerWidth))
                let written = try infer(writer, ["one_hot": oneHot(inputLabels, alreadyResized: true)])
                let current = [try output(prediction, "current_k"), try output(prediction, "current_v"),
                               try output(written, "id_v")].map(values)
                recent.append(spatialMemory(current))
                if recent.count > 2 { recent.removeFirst() }
                short = recent[0]

                if index.isMultiple(of: 30) {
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
                if nextFrame == nil { times.append(1000 * (ProcessInfo.processInfo.systemUptime - start)) }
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

    private func prepare(_ rgb: Data) throws -> (tracker: MLMultiArray, refiner: MLMultiArray, dino: MLMultiArray) {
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
        func input(height: Int, width: Int, pad: Bool = false) throws -> MLMultiArray {
            let values = planes.flatMap { plane in
                let resized = resize(plane, from: (fixture.height, fixture.width), to: (height, width),
                                     offset: 0, aligned: false)
                return pad ? resized + [Float](repeating: 0, count: (512 - height) * width) : resized
            }
            return try array(values, [1, 3, pad ? 512 : height, width])
        }
        return (try input(height: fixture.trackerHeight, width: fixture.trackerWidth),
                try input(height: 288, width: 512, pad: true),
                try input(height: fixture.dinoRows * 14, width: fixture.dinoCols * 14))
    }

    private func seedLabels(boxes: [CGRect], image: MLMultiArray, encoder: MLModel, decoder: MLModel) throws -> [UInt8] {
        let prompts = boxes.flatMap { box in
            [box.minX * CGFloat(fixture.refinerWidth), box.minY * CGFloat(fixture.refinerHeight),
             box.maxX * CGFloat(fixture.refinerWidth), box.maxY * CGFloat(fixture.refinerHeight)].map(Float.init)
        }
        let result = try proposals(prompts, count: boxes.count, image: image, encoder: encoder, decoder: decoder)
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
                           decoder: MLModel) throws -> MLFeatureProvider {
        let lastBox = Array(boxes.suffix(4))
        let padded = boxes + Array(repeating: lastBox, count: 3 - count).flatMap { $0 }
        let encoded = try output(infer(encoder, ["image": image]), "image_embedding")
        return try infer(decoder, ["image_embedding": encoded, "boxes": array(padded, [3, 4])])
    }

    private func proposalMask(_ logits: [Float], slot: Int, candidate: Int) -> [Bool] {
        let enlarged = resize(logits, from: (256, 256), to: (1024, 1024),
                              offset: (slot * 3 + candidate) * 256 * 256, aligned: false)
        return resize(enlarged, from: (fixture.refinerHeight, fixture.refinerWidth),
                      to: (fixture.height, fixture.width), offset: 0, aligned: false).map { $0 > 0 }
    }

    private func tokens(_ model: MLModel, _ index: Int) throws -> [Float] {
        let input = try array(floats("dino_\(index).bin"), [1, 3, fixture.dinoRows * 14, fixture.dinoCols * 14])
        return values(try output(infer(model, ["image": input]), "patch_tokens"))
    }

    private func refine(_ coarse: [UInt8], _ scores: [[Float]], _ tokens: [Float],
                        _ image: MLMultiArray, _ encoder: MLModel, _ decoder: MLModel) throws -> [UInt8] {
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
        let decoded = try proposals(boxes, count: objects.count, image: image, encoder: encoder, decoder: decoder)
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
