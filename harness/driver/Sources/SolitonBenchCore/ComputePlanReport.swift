import CoreML
import Foundation

/// One operation of a compute plan: its operator, preferred and supported devices, and estimated cost.
public struct PlannedOperation: Codable, Sendable {
    public let op: String
    public let preferred: String
    public let supported: [String]
    public let cost: Double?
}

public enum ComputePlanError: Error, CustomStringConvertible {
    case notAProgram
    case unknownFunction(String, available: [String])

    public var description: String {
        switch self {
        case .notAProgram: return "the model is not an ML program"
        case let .unknownFunction(name, available):
            return "no function \(name) in the model (functions: \(available.joined(separator: ", ")))"
        }
    }
}

/// The compute plan of one function of a compiled model, as Core ML plans it for the given compute units.
public enum ComputePlanReport {
    static func name(_ device: MLComputeDevice) -> String {
        switch device {
        case .cpu: return "cpu"
        case .gpu: return "gpu"
        case .neuralEngine: return "ne"
        @unknown default: return "unknown"
        }
    }

    /// The operations of `functionName` (default `main`) with a device usage, in program order.
    public static func operations(compiledModel url: URL, units: String,
                                  functionName: String?) async throws -> [PlannedOperation] {
        guard let computeUnits = PredictionRun.computeUnits[units] else {
            throw PredictionRunError.unknownComputeUnits(units)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        configuration.functionName = functionName
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
        guard case let .program(program) = plan.modelStructure else { throw ComputePlanError.notAProgram }
        let function = functionName ?? "main"
        guard let body = program.functions[function] else {
            throw ComputePlanError.unknownFunction(function, available: program.functions.keys.sorted())
        }
        return body.block.operations.compactMap { operation in
            guard let usage = plan.deviceUsage(for: operation) else { return nil }
            return PlannedOperation(op: operation.operatorName, preferred: name(usage.preferred),
                                    supported: usage.supported.map(name).sorted(),
                                    cost: plan.estimatedCost(of: operation)?.weight)
        }
    }
}
