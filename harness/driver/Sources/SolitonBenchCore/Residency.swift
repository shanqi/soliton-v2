import CoreML
import Darwin
import Foundation

/// One reading of a residency run: the host's wired memory and this process's physical footprint.
public struct ResidencyStep: Codable, Sendable {
    /// `baseline`, `load` (after loading `function`) or `predict` (after its first prediction).
    public let event: String
    public let function: String?
    public let wiredBytes: UInt64
    public let footprintBytes: UInt64
    /// Duration of the load or the prediction.
    public let seconds: Double

    enum CodingKeys: String, CodingKey {
        case event, function, seconds
        case wiredBytes = "wired_bytes"
        case footprintBytes = "footprint_bytes"
    }
}

/// Weight residency across the functions of one compiled model: load them one after another, keep every one
/// loaded, and read wired memory before any load, after each load and after each first prediction.
public enum Residency {
    /// Wired memory on the host (`host_statistics64` wire count), which includes Neural Engine allocations that a
    /// process's own footprint does not show.
    public static func wiredBytes() -> UInt64 {
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let result = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        return result == KERN_SUCCESS ? UInt64(stats.wire_count) * UInt64(getpagesize()) : 0
    }

    /// This process's physical footprint (`task_info`, `TASK_VM_INFO`).
    public static func footprintBytes() -> UInt64 {
        vmInfo().map { $0.phys_footprint } ?? 0
    }

    /// This process's peak physical footprint (`ledger_phys_footprint_peak` of `TASK_VM_INFO`), which `footprint`
    /// reports as `phys_footprint_peak`; 0 if the kernel does not report it.
    public static func peakFootprintBytes() -> UInt64 {
        vmInfo().map { UInt64(max($0.ledger_phys_footprint_peak, 0)) } ?? 0
    }

    static func vmInfo() -> task_vm_info_data_t? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? info : nil
    }

    static func reading(_ event: String, _ function: String?, seconds: Double) -> ResidencyStep {
        ResidencyStep(event: event, function: function, wiredBytes: wiredBytes(), footprintBytes: footprintBytes(),
                      seconds: seconds)
    }

    /// Loads each named function of `url` in order (keeping all of them loaded) and runs one prediction on zero
    /// inputs after each load, waiting `settle` seconds before every reading.
    public static func run(compiledModel url: URL, functions: [String], units: String,
                           settle: TimeInterval) throws -> [ResidencyStep] {
        guard let computeUnits = PredictionRun.computeUnits[units] else {
            throw PredictionRunError.unknownComputeUnits(units)
        }
        Thread.sleep(forTimeInterval: settle)
        var steps = [reading("baseline", nil, seconds: 0)]
        var loaded: [MLModel] = []
        for function in functions {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = computeUnits
            configuration.functionName = function
            var start = Date()
            let model = try MLModel(contentsOf: url, configuration: configuration)
            let loadSeconds = Date().timeIntervalSince(start)
            Thread.sleep(forTimeInterval: settle)
            steps.append(reading("load", function, seconds: loadSeconds))
            let inputs = try PredictionRun.zeroInputs(for: model.modelDescription)
            start = Date()
            if model.modelDescription.stateDescriptionsByName.isEmpty {
                _ = try model.prediction(from: inputs)
            } else {
                _ = try model.prediction(from: inputs, using: model.makeState())
            }
            let predictSeconds = Date().timeIntervalSince(start)
            Thread.sleep(forTimeInterval: settle)
            steps.append(reading("predict", function, seconds: predictSeconds))
            loaded.append(model)
        }
        withExtendedLifetime(loaded) {}
        return steps
    }
}
