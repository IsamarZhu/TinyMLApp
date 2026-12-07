import Foundation

nonisolated struct DemoEvaluation {
    private struct Reference: Decodable {
        let clip: String
        let width, height, evaluatedFrames: Int
        let configuration, repoCommit, torchVersion, precision: String
        let refinementIntervals: [Int]
    }

    private struct ObjectScore {
        let id, intersection, union: Int

        var iou: Double { union == 0 ? 1 : Double(intersection) / Double(union) }
    }

    private struct FrameScore {
        let index, differingPixels: Int
        let objects: [ObjectScore]
    }

    private let reference: Reference?
    private let evaluatedFrames: Int
    private let objectCount: Int
    private let masks: Data
    private let pixels: Int
    private let interval: Int
    private var frames: [FrameScore] = []

    init(resources: URL, fixture: TrackingFixture, cadence: RefinementCadence) throws {
        let maskName = "DemoReferenceEvery\(cadence.rawValue).bin"
        guard let metadataURL = TrackingReplay.resourceURL("DemoReferenceMetadata.json", in: resources),
              let masksURL = TrackingReplay.resourceURL(maskName, in: resources) else {
            throw TrackingReplayError.invalid(
                "The demo needs its PyTorch comparison files. On your Mac, follow the README’s "
                + "demo repair steps, then rebuild and reinstall the app."
            )
        }
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: metadataURL))
        self.reference = reference
        evaluatedFrames = reference.evaluatedFrames
        objectCount = 3
        interval = cadence.rawValue
        pixels = fixture.width * fixture.height
        guard reference.clip == fixture.clip, reference.width == fixture.width,
              reference.height == fixture.height, reference.evaluatedFrames == fixture.frameCount - 1,
              reference.refinementIntervals.contains(interval) else {
            throw TrackingReplayError.invalid("PyTorch references do not match the demo and refinement cadence.")
        }
        masks = try Data(contentsOf: masksURL, options: .mappedIfSafe)
        guard masks.count == reference.evaluatedFrames * pixels else {
            throw TrackingReplayError.invalid("The PyTorch reference masks have an unexpected size.")
        }
    }

    init(groundTruth: URL, fixture: TrackingFixture) throws {
        reference = nil
        evaluatedFrames = fixture.frameCount - 1
        objectCount = fixture.objectCount ?? 0
        interval = 0
        pixels = fixture.width * fixture.height
        masks = try Data(contentsOf: groundTruth, options: .mappedIfSafe)
        guard (1...3).contains(objectCount), masks.count == evaluatedFrames * pixels else {
            throw TrackingReplayError.invalid("Invalid DAVIS ground-truth mask file.")
        }
    }

    mutating func record(frame index: Int, labels: [UInt8]) {
        // Frame zero supplies the seed and is excluded from evaluation.
        guard index == frames.count + 1, index <= evaluatedFrames,
              labels.count == pixels else { return }

        var intersections = [Int](repeating: 0, count: objectCount + 1)
        var unions = intersections
        var different = 0
        masks.withUnsafeBytes { bytes in
            let referenceLabels = bytes.bindMemory(to: UInt8.self)
            let offset = (index - 1) * pixels
            for pixel in labels.indices {
                let expected = Int(referenceLabels[offset + pixel])
                let actual = Int(labels[pixel])
                if expected == actual {
                    if expected > 0 && expected <= objectCount {
                        intersections[expected] += 1
                        unions[expected] += 1
                    }
                } else {
                    different += 1
                    if expected > 0 && expected <= objectCount { unions[expected] += 1 }
                    if actual > 0 && actual <= objectCount { unions[actual] += 1 }
                }
            }
        }
        let objects = (1...objectCount).compactMap { id in
            unions[id] == 0 && reference != nil ? nil : ObjectScore(id: id, intersection: intersections[id], union: unions[id])
        }
        frames.append(FrameScore(index: index, differingPixels: different, objects: objects))
    }

    func report() throws -> (meanIoU: Double, json: [String: Any]) {
        guard frames.count == evaluatedFrames else {
            throw TrackingReplayError.invalid("The demo ended before all reference masks could be compared.")
        }
        let ious = frames.flatMap(\.objects).map(\.iou)
        guard let minimum = ious.min() else {
            throw TrackingReplayError.invalid("The demo produced no masks to evaluate.")
        }
        let mean = ious.reduce(0, +) / Double(ious.count)
        var json: [String: Any] = [
            "comparison": reference == nil ? "DAVIS ground-truth label maps" : "PyTorch label maps",
            "evaluatedFrames": frames.count,
            "objectFramePairs": ious.count,
            "pixelIdenticalFrames": frames.filter { $0.differingPixels == 0 }.count,
            "meanObjectIoU": mean,
            "minObjectIoU": minimum,
            "perFrame": frames.map { frame in
                [
                    "frameIndex": frame.index,
                    "differingPixels": frame.differingPixels,
                    "objects": frame.objects.map { object in
                        ["objectID": object.id, "intersection": object.intersection,
                         "union": object.union, "iou": object.iou] as [String: Any]
                    }
                ] as [String: Any]
            }
        ]
        if let reference {
            json["referenceRepoCommit"] = reference.repoCommit
            json["referenceTorchVersion"] = reference.torchVersion
            json["referencePrecision"] = reference.precision
            json["referenceConfiguration"] = reference.configuration
            json["referenceRefinementInterval"] = interval
        } else {
            json["metric"] = "Region J (IoU), excluding the initialization frame"
        }
        return (mean, json)
    }
}
