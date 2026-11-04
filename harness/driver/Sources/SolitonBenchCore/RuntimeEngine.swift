import CSoliton
import Foundation

public struct RuntimeError: Error, CustomStringConvertible {
    public let call: String
    public let status: UInt32
    public let message: String

    public var description: String { "\(call): status \(status): \(message)" }
}

/// A bundle and one session on it, through the runtime's C ABI (soliton.h, ABI 1) and nothing else.
public final class RuntimeEngine: BenchEngine {
    public enum Units: String, CaseIterable, Sendable {
        case cpuAndNeuralEngine, cpuOnly
    }

    public enum KVBuffers: String, CaseIterable, Sendable {
        case surface, host
    }

    /// How long each part of getting ready took: the bundle's open, the session's creation, and `soliton_prepare`
    /// (the decode program's functions loaded).
    public struct LoadTimes: Codable, Sendable {
        public let openNs: UInt64
        public let sessionNs: UInt64
        public let prepareNs: UInt64

        enum CodingKeys: String, CodingKey {
            case openNs = "open_ns"
            case sessionNs = "session_ns"
            case prepareNs = "prepare_ns"
        }
    }

    let bundle: OpaquePointer
    let session: OpaquePointer
    public let loadTimes: LoadTimes

    static func check(_ status: soliton_status, _ call: String) throws {
        guard status != SOLITON_OK else { return }
        throw RuntimeError(call: call, status: status.rawValue, message: String(cString: soliton_last_error()))
    }

    /// Opens the bundle at `path`, creates a session at KV capacity `capacity` (the largest bucket when nil) with
    /// greedy sampling, and prepares its decode program.
    public init(bundle path: String, units: Units, kvBuffers: KVBuffers, capacity: Int?,
                verifyContentHash: Bool = false, clock: @Sendable () -> UInt64 = BenchClocks.system.monotonicNs) throws {
        guard BenchCore.runtimeABIVersion == BenchCore.expectedABIVersion else {
            throw RuntimeError(call: "soliton_abi_version", status: 0,
                               message: "runtime ABI \(BenchCore.runtimeABIVersion), expected \(BenchCore.expectedABIVersion)")
        }
        var openOpts = soliton_open_opts()
        openOpts.size = UInt32(MemoryLayout<soliton_open_opts>.size)
        openOpts.compute_units = (units == .cpuOnly ? SOLITON_UNITS_CPU_ONLY : SOLITON_UNITS_CPU_AND_NE).rawValue
        openOpts.verify_content_hash = verifyContentHash ? 1 : 0
        openOpts.kv_buffers = (kvBuffers == .host ? SOLITON_KV_HOST : SOLITON_KV_SURFACE).rawValue
        var b: OpaquePointer?
        let t0 = clock()
        try Self.check(soliton_bundle_open(path, &openOpts, &b), "soliton_bundle_open")
        guard let b else { throw RuntimeError(call: "soliton_bundle_open", status: 0, message: "no bundle") }
        let t1 = clock()
        var sessionOpts = soliton_session_opts()
        sessionOpts.size = UInt32(MemoryLayout<soliton_session_opts>.size)
        sessionOpts.capacity = UInt32(capacity ?? 0)
        var s: OpaquePointer?
        let created = soliton_session_create(b, &sessionOpts, &s)
        guard created == SOLITON_OK, let s else {
            let message = String(cString: soliton_last_error())
            soliton_bundle_close(b)
            throw RuntimeError(call: "soliton_session_create", status: created.rawValue, message: message)
        }
        let t2 = clock()
        let prepared = soliton_prepare(s)
        guard prepared == SOLITON_OK else {
            let message = String(cString: soliton_last_error())
            soliton_session_destroy(s)
            soliton_bundle_close(b)
            throw RuntimeError(call: "soliton_prepare", status: prepared.rawValue, message: message)
        }
        let t3 = clock()
        bundle = b
        session = s
        loadTimes = LoadTimes(openNs: t1 &- t0, sessionNs: t2 &- t1, prepareNs: t3 &- t2)
    }

    deinit {
        soliton_session_destroy(session)
        soliton_bundle_close(bundle)
    }

    public func reset() throws {
        try Self.check(soliton_reset(session), "soliton_reset")
    }

    public func prefill(_ tokens: UnsafeBufferPointer<Int32>) throws {
        try Self.check(soliton_prefill(session, tokens.baseAddress, tokens.count), "soliton_prefill")
    }

    public func decode(_ token: Int32) throws -> Int32 {
        try Self.check(soliton_decode(session, token), "soliton_decode")
        var next: Int32 = 0
        try Self.check(soliton_sample(session, nil, &next), "soliton_sample")
        return next
    }

    public func counters() throws -> RuntimeCounters {
        var stats = soliton_step_stats()
        stats.size = UInt32(MemoryLayout<soliton_step_stats>.size)
        try Self.check(soliton_stats(session, &stats), "soliton_stats")
        return RuntimeCounters(predictions: stats.predictions, loads: stats.loads, loadNs: stats.load_ns,
                               kvHandovers: stats.kv_handovers, lastDecodePredictNs: stats.last_decode_predict_ns)
    }

    /// The session's position (tokens in its states).
    public func position() throws -> UInt64 {
        var stats = soliton_step_stats()
        stats.size = UInt32(MemoryLayout<soliton_step_stats>.size)
        try Self.check(soliton_stats(session, &stats), "soliton_stats")
        return stats.position
    }
}
