import CoreML
import Foundation

/// Machine state the harness records with every run, and the configuration this driver was built in.
public struct EnvironmentSnapshot: Codable, Equatable, Sendable {
    public let thermalState: String
    public let lowPowerMode: Bool
    public let neCores: Int?
    /// `release` or `debug`: scored runs need a release driver, since a debug build's host work is slower.
    public let driverBuild: String

    enum CodingKeys: String, CodingKey {
        case thermalState = "thermal_state"
        case lowPowerMode = "low_power_mode"
        case neCores = "ne_cores"
        case driverBuild = "driver_build"
    }

    /// The build configuration of this binary.
    public static var build: String {
        #if DEBUG
            "debug"
        #else
            "release"
        #endif
    }

    /// The current thermal state and Low Power Mode, and the Neural Engine's core count.
    public static func current() -> EnvironmentSnapshot {
        let info = ProcessInfo.processInfo
        var neCores: Int?
        for device in MLComputeDevice.allComputeDevices {
            if case .neuralEngine(let engine) = device {
                neCores = engine.totalCoreCount
            }
        }
        return EnvironmentSnapshot(thermalState: name(of: info.thermalState), lowPowerMode: info.isLowPowerModeEnabled,
                                   neCores: neCores, driverBuild: build)
    }

    static func name(of state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    public func json() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return String(decoding: try encoder.encode(self), as: UTF8.self)
    }
}
