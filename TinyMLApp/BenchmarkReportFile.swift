import CoreTransferable
import Foundation
import UniformTypeIdentifiers

/// Advertises the report as a JSON attachment rather than a generic URL.
struct BenchmarkReportFile: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .json) { report in
            guard try report.url.checkResourceIsReachable() else {
                throw CocoaError(.fileNoSuchFile)
            }
            return SentTransferredFile(report.url)
        }
    }
}


nonisolated enum TrackingBenchmarkReport {
    static var buildConfiguration: String {
        #if DEBUG
        "Debug"
        #else
        "Release"
        #endif
    }

    static func write(_ values: [String: Any], prefix: String, startedAt: Date) throws -> URL {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let name = "\(prefix)-\(formatter.string(from: startedAt)).json"
        // Unique parent paths allow two runs to start in the same second.
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent(name)
        var report = values
        report["runSettings"] = runSettings(values, mode: prefix, startedAt: startedAt)
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: url, options: .atomic)
        return url
    }

    private static func runSettings(_ values: [String: Any], mode: String, startedAt: Date) -> [String: Any] {
        let keys: Set<String> = [
            "mode", "clip", "configuration", "device", "iOS", "buildConfiguration", "precision",
            "computeUnits", "width", "height", "trackerWidth", "trackerHeight", "objects",
            "fixtureFrameCount", "benchmarkFrameLimit", "refinementInterval", "decoupledRefinement", "skippedFramePolicy",
            "warmupSteps", "prewarmPasses", "framePreprocessingTimed", "referenceSeedComputedOnDevice"
        ]
        let live = mode == "live"
        var settings = values.filter { keys.contains($0.key) }
        settings["startedAt"] = ISO8601DateFormatter().string(from: startedAt)
        settings["models"] = [
            "tracker": "DeAOT-T", "refiner": "EfficientViT-SAM L0", "appearance": "DINOv2-S"
        ]
        settings["modelSource"] = live || mode == "demo" ? "app_bundle" : "imported_fixture"
        settings["frameSelection"] = live ? "latest_available_camera_frame" : "every_fixture_frame"
        settings["prewarmEnabled"] = (values["prewarmPasses"] as? Int ?? 0) > 0
        if let interval = values["refinementInterval"] as? Int,
           let cadence = RefinementCadence(rawValue: interval) {
            settings["refinementSchedule"] = cadence.title
        }
        return settings
    }

    static func stageTiming(_ frames: [TrackingFrameProfile]) -> [String: Any]? {
        guard let first = frames.first else { return nil }
        let later = frames.dropFirst()
        let keys = Set(later.flatMap { $0.milliseconds.keys })
        let medians = keys.reduce(into: [String: Double]()) { result, key in
            let samples = later.compactMap { $0.milliseconds[key] }.sorted()
            let middle = samples.count / 2
            result[key] = samples.count.isMultiple(of: 2)
                ? (samples[middle - 1] + samples[middle]) / 2 : samples[middle]
        }
        let perFrame = frames.map { frame in
            ["frameIndex": frame.index, "stageMs": frame.milliseconds,
             "longTermTokens": frame.longTermTokens,
             "longTermWriteScheduled": frame.longTermWriteScheduled] as [String: Any]
        }
        return ["firstStepMs": first.milliseconds, "laterStepMedianMs": medians, "perFrame": perFrame]
    }

    static func timing(_ times: [Double]) -> [String: Any] {
        guard !times.isEmpty else { return ["timedFrames": 0, "perFrameMs": times] }
        let sorted = times.sorted()
        let middle = sorted.count / 2
        let median = sorted.count.isMultiple(of: 2)
            ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
        return [
            "timedFrames": times.count,
            "meanMs": times.reduce(0, +) / Double(times.count),
            "medianMs": median,
            "p90Ms": sorted[Int(ceil(Double(sorted.count) * 0.9)) - 1],
            "perFrameMs": times
        ]
    }
}
