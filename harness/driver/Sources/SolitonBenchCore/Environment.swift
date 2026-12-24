import CoreML
import CryptoKit
import Foundation

/// Machine state the harness records with every run, and the configuration and identity of this driver's build.
public struct EnvironmentSnapshot: Codable, Equatable, Sendable {
    public let thermalState: String
    public let lowPowerMode: Bool
    public let neCores: Int?
    /// `release` or `debug`: scored runs need a release driver, since a debug build's host work is slower.
    public let driverBuild: String
    /// The sha256 of this driver's executable (the runtime is linked into it), or nil when it cannot be read: which
    /// build `env` and each `run` came from, whatever commit the harness's working tree is at.
    public let driverSHA256: String?

    enum CodingKeys: String, CodingKey {
        case thermalState = "thermal_state"
        case lowPowerMode = "low_power_mode"
        case neCores = "ne_cores"
        case driverBuild = "driver_build"
        case driverSHA256 = "driver_sha256"
    }

    /// The sha256 of the running executable's file (`sha256:<hex>`), read once for the process; nil when the process
    /// has no executable file it can read (a test host).
    public static let executableSHA256: String? = {
        let named = Bundle.main.executableURL ?? CommandLine.arguments.first.map { URL(fileURLWithPath: $0) }
        return named.flatMap(fileSHA256)
    }()

    /// The sha256 of a file (`sha256:<hex>`), read 1 MB at a time, or nil when it cannot be read.
    public static func fileSHA256(_ url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        var hasher = SHA256()
        do {
            var more = true
            while more {
                more = try autoreleasepool {            // the end of the file reads as nil or as no bytes
                    guard let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty else { return false }
                    hasher.update(data: chunk)
                    return true
                }
            }
        } catch {
            return nil
        }
        return "sha256:" + hasher.finalize().map { String(format: "%02x", $0) }.joined()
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
                                   neCores: neCores, driverBuild: build, driverSHA256: executableSHA256)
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
