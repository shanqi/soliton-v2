import CoreML
import Darwin
import Foundation
import os

/// One diagnostic prediction run: the start and end of every call on the `mach_continuous_time` clock,
/// so that Instruments' hardware intervals can be attributed to calls.
public struct CallLog: Codable, Sendable {
    public let displayName: String
    public let computeUnits: String
    public let processID: Int32
    public let timebaseNumer: UInt32
    public let timebaseDenom: UInt32
    /// [start, end] of the model load, in clock ticks.
    public let load: [UInt64]
    /// [start, end] of each prediction, in clock ticks.
    public let calls: [[UInt64]]

    enum CodingKeys: String, CodingKey {
        case displayName = "display_name"
        case computeUnits = "compute_units"
        case processID = "pid"
        case timebaseNumer = "timebase_numer"
        case timebaseDenom = "timebase_denom"
        case load, calls
    }
}

public enum PredictionRunError: Error, CustomStringConvertible {
    case unknownComputeUnits(String)
    case unsupportedInput(String)

    public var description: String {
        switch self {
        case .unknownComputeUnits(let name): "unknown compute units \(name)"
        case .unsupportedInput(let name): "input \(name) is not a multi-array"
        }
    }
}

public enum PredictionRun {
    public static let computeUnits: [String: MLComputeUnits] = [
        "cpuAndNeuralEngine": .cpuAndNeuralEngine, "cpuAndGPU": .cpuAndGPU, "cpuOnly": .cpuOnly,
    ]

    /// Loads a compiled model (or one function of a multifunction model) under `displayName` and runs `iterations`
    /// signposted predictions on zero inputs, with a fresh state when the model has states.
    public static func run(compiledModel url: URL, units: String, displayName: String, iterations: Int,
                           functionName: String? = nil) throws -> CallLog {
        guard let computeUnits = computeUnits[units] else { throw PredictionRunError.unknownComputeUnits(units) }
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        let signposter = OSSignposter(subsystem: "dev.soliton.harness", category: .pointsOfInterest)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        configuration.modelDisplayName = displayName
        configuration.functionName = functionName

        let loadStart = mach_continuous_time()
        let model = try MLModel(contentsOf: url, configuration: configuration)
        let loadEnd = mach_continuous_time()
        let inputs = try zeroInputs(for: model.modelDescription)
        let state = model.modelDescription.stateDescriptionsByName.isEmpty ? nil : model.makeState()

        var calls: [[UInt64]] = []
        calls.reserveCapacity(iterations)
        for _ in 0..<iterations {
            let start = mach_continuous_time()
            let interval = signposter.beginInterval("predict", id: signposter.makeSignpostID())
            if let state {
                _ = try model.prediction(from: inputs, using: state)
            } else {
                _ = try model.prediction(from: inputs)
            }
            signposter.endInterval("predict", interval)
            calls.append([start, mach_continuous_time()])
        }
        return CallLog(displayName: displayName, computeUnits: units, processID: ProcessInfo.processInfo.processIdentifier,
                       timebaseNumer: timebase.numer, timebaseDenom: timebase.denom, load: [loadStart, loadEnd],
                       calls: calls)
    }

    static func zeroInputs(for description: MLModelDescription) throws -> MLFeatureProvider {
        var features: [String: MLFeatureValue] = [:]
        for (name, input) in description.inputDescriptionsByName {
            guard let constraint = input.multiArrayConstraint else { throw PredictionRunError.unsupportedInput(name) }
            let array = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
            array.withUnsafeMutableBytes { bytes, _ in
                _ = bytes.initializeMemory(as: UInt8.self, repeating: 0)
            }
            features[name] = MLFeatureValue(multiArray: array)
        }
        return try MLDictionaryFeatureProvider(dictionary: features)
    }
}
