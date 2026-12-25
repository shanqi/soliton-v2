import Darwin
import Foundation

/// What a timed run needs of an engine: a session it can return to position 0, and a prefill and decode steps on
/// token ids. Everything a trial times goes through these calls.
public protocol BenchEngine: AnyObject {
    /// Return the session to position 0 with zero states, as a new one (untimed, before each trial).
    func reset() throws
    /// Every token of `tokens` into the session's states, giving no logits.
    func prefill(_ tokens: UnsafeBufferPointer<Int32>) throws
    /// One decode step of `token`; returns the token the step program drew.
    func decode(_ token: Int32) throws -> Int32
    /// The runtime's own counters since the session's creation or its last reset (diagnostics only).
    func counters() throws -> RuntimeCounters
}

/// A snapshot of the runtime's own counters (`soliton_stats`). Diagnostics: the harness times with its own clock.
public struct RuntimeCounters: Equatable, Sendable {
    public var predictions: UInt64 = 0
    public var loads: UInt64 = 0
    public var loadNs: UInt64 = 0
    public var kvHandovers: UInt64 = 0
    /// The Core ML calls' part of the last decode step.
    public var lastDecodePredictNs: UInt64 = 0

    public init(predictions: UInt64 = 0, loads: UInt64 = 0, loadNs: UInt64 = 0, kvHandovers: UInt64 = 0,
                lastDecodePredictNs: UInt64 = 0) {
        self.predictions = predictions
        self.loads = loads
        self.loadNs = loadNs
        self.kvHandovers = kvHandovers
        self.lastDecodePredictNs = lastDecodePredictNs
    }
}

/// The runtime's counters over one trial (diagnostics only).
public struct TrialCounters: Codable, Equatable, Sendable {
    /// Core ML calls over the whole trial, and those of the decode steps after the first token.
    public let predictions: UInt64
    public let decodePredictions: UInt64
    /// Functions loaded during the trial, and the time those loads took.
    public let loads: UInt64
    public let loadNs: UInt64
    /// Time inside Core ML calls over the decode steps after the first token.
    public let decodePredictNs: UInt64
    public let kvHandovers: UInt64

    enum CodingKeys: String, CodingKey {
        case predictions, loads
        case decodePredictions = "decode_predictions"
        case loadNs = "load_ns"
        case decodePredictNs = "decode_predict_ns"
        case kvHandovers = "kv_handovers"
    }
}

public struct ThermalRange: Codable, Equatable, Sendable {
    public let start: String
    public let end: String

    public init(start: String, end: String) {
        self.start = start
        self.end = end
    }
}

/// One trial: a prompt's prefill and `generate` decode steps, each token's time since the request began.
public struct TrialResult: Codable, Sendable {
    public let warmup: Bool
    /// Each generated token's time since the request began, on the harness's monotonic clock.
    public let tokenTimesNs: [UInt64]
    /// When the prefill returned (the prompt but its last token in the states), since the request began.
    public let prefillEndNs: UInt64
    /// The request's start on the wall clock (ns since 1970), to align samplers that run beside the process.
    public let wallStartNs: UInt64
    public let thermal: ThermalRange
    public let runtime: TrialCounters
    /// The generated tokens, the step program's draws.
    public let tokens: [Int32]

    enum CodingKeys: String, CodingKey {
        case warmup, thermal, runtime, tokens
        case tokenTimesNs = "token_times_ns"
        case prefillEndNs = "prefill_end_ns"
        case wallStartNs = "wall_start_ns"
    }
}

public enum BundleRunError: Error, CustomStringConvertible {
    case emptyPrompt
    case nothingToGenerate
    case noTrials
    case tooManyTrials

    public var description: String {
        switch self {
        case .emptyPrompt: "the prompt has no tokens"
        case .nothingToGenerate: "a trial generates at least one token"
        case .noTrials: "a run has at least one trial"
        case .tooManyTrials: "the warm-up and the measured trials together are more than a count holds"
        }
    }
}

/// The clocks a run reads: monotonic nanoseconds for every timing, the wall clock for the request's start.
public struct BenchClocks: Sendable {
    public let monotonicNs: @Sendable () -> UInt64
    public let wallNs: @Sendable () -> UInt64
    public let thermalState: @Sendable () -> String

    public init(monotonicNs: @escaping @Sendable () -> UInt64, wallNs: @escaping @Sendable () -> UInt64,
                thermalState: @escaping @Sendable () -> String) {
        self.monotonicNs = monotonicNs
        self.wallNs = wallNs
        self.thermalState = thermalState
    }

    /// `CLOCK_UPTIME_RAW` (what Python's `time.perf_counter_ns` reads on macOS), `CLOCK_REALTIME`, and
    /// `ProcessInfo.thermalState`.
    public static let system = BenchClocks(
        monotonicNs: { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) },
        wallNs: { clock_gettime_nsec_np(CLOCK_REALTIME) },
        thermalState: { EnvironmentSnapshot.name(of: ProcessInfo.processInfo.thermalState) })
}

/// The timed trials of one run, the protocol of `mlx_lm.benchmark` on a bundle: `warmup` trials (kept, never
/// scored), then `trials` measured ones, each on the same prompt from position 0.
///
/// A trial is a request: its clock starts before the prefill of the prompt but its last token, which the first decode
/// step takes, so the first token's time is the time to the first token (the prefill, the decode functions' reload
/// after it, the head and the draw). Each later decode step takes the token the previous one drew. Nothing but the
/// engine's calls and the clock runs between the request's start and its last token, apart from one read of the
/// runtime's counters after each step (a struct copy); the session's reset, the thermal readings and every other
/// reading come before the start or after the last token.
public enum BundleRun {
    /// The trials of a run, warm-up ones included: at least one measured trial, no negative warm-up, and a sum that
    /// a count holds (an error, where the addition would trap).
    public static func trialCount(trials: Int, warmup: Int) throws -> Int {
        guard trials >= 1, warmup >= 0 else { throw BundleRunError.noTrials }
        let (total, overflow) = warmup.addingReportingOverflow(trials)
        guard !overflow else { throw BundleRunError.tooManyTrials }
        return total
    }

    public static func trials(engine: BenchEngine, prompt: [Int32], generate: Int, trials: Int, warmup: Int,
                              clocks: BenchClocks = .system,
                              progress: ((Int, TrialResult) -> Void)? = nil) throws -> [TrialResult] {
        guard let last = prompt.last else { throw BundleRunError.emptyPrompt }
        guard generate >= 1 else { throw BundleRunError.nothingToGenerate }
        let total = try trialCount(trials: trials, warmup: warmup)
        let head = Array(prompt.dropLast())
        var results: [TrialResult] = []
        for index in 0..<total {
            try engine.reset()
            let before = try engine.counters()
            var times = [UInt64](), tokens = [Int32]()
            times.reserveCapacity(generate)
            tokens.reserveCapacity(generate)
            var decodePredictNs: UInt64 = 0
            let thermalStart = clocks.thermalState()
            let wallStart = clocks.wallNs()
            let start = clocks.monotonicNs()
            try head.withUnsafeBufferPointer { try engine.prefill($0) }
            let prefillEnd = clocks.monotonicNs() &- start
            var token = try engine.decode(last)
            times.append(clocks.monotonicNs() &- start)
            tokens.append(token)
            let first = try engine.counters()
            for _ in 1..<generate {
                token = try engine.decode(token)
                times.append(clocks.monotonicNs() &- start)
                tokens.append(token)
                decodePredictNs &+= try engine.counters().lastDecodePredictNs
            }
            let end = try engine.counters()
            let result = TrialResult(
                warmup: index < warmup, tokenTimesNs: times, prefillEndNs: prefillEnd, wallStartNs: wallStart,
                thermal: ThermalRange(start: thermalStart, end: clocks.thermalState()),
                runtime: TrialCounters(predictions: delta(end.predictions, before.predictions),
                                       decodePredictions: delta(end.predictions, first.predictions),
                                       loads: delta(end.loads, before.loads),
                                       loadNs: delta(end.loadNs, before.loadNs),
                                       decodePredictNs: decodePredictNs,
                                       kvHandovers: delta(end.kvHandovers, before.kvHandovers)),
                tokens: tokens)
            results.append(result)
            progress?(index, result)
        }
        return results
    }

    static func delta(_ later: UInt64, _ earlier: UInt64) -> UInt64 { later >= earlier ? later - earlier : 0 }

    /// The line prefix of a run's report on standard output, the harness's engine protocol.
    public static let resultPrefix = "soliton-engine-result "

    /// One whole run in this process: the bundle opened, its session created and prepared (the load), the trials,
    /// and the process's and the machine's memory around them. Host-wide wired memory is read before the open,
    /// after the load and after each trial, each a Mach call (nothing is spawned).
    public static func execute(bundle: String, prompt: [Int32], generate: Int, trials count: Int, warmup: Int,
                               units: RuntimeEngine.Units, kvBuffers: RuntimeEngine.KVBuffers, capacity: Int?,
                               clocks: BenchClocks = .system,
                               progress: ((Int, TrialResult) -> Void)? = nil) throws -> RunReport {
        let wiredBefore = Residency.wiredBytes()
        let start = clocks.monotonicNs()
        let engine = try RuntimeEngine(bundle: bundle, units: units, kvBuffers: kvBuffers, capacity: capacity,
                                       clock: clocks.monotonicNs)
        let loadNs = clocks.monotonicNs() &- start
        let wiredLoaded = Residency.wiredBytes()
        var trialEnds: [UInt64] = []
        let results = try trials(engine: engine, prompt: prompt, generate: generate, trials: count, warmup: warmup,
                                 clocks: clocks) { index, result in
            trialEnds.append(Residency.wiredBytes())
            progress?(index, result)
        }
        return RunReport(engine: units == .cpuOnly ? "soliton/coreml/cpu" : "soliton/coreml/ne", units: units.rawValue,
                         kvBuffers: kvBuffers.rawValue, capacity: capacity, promptTokens: prompt.count,
                         generate: generate, loadNs: loadNs, load: engine.loadTimes, trials: results,
                         physFootprintPeakBytes: Residency.peakFootprintBytes(),
                         wiredBytes: WiredReadings(beforeOpen: wiredBefore, afterLoad: wiredLoaded, trialEnds: trialEnds),
                         versions: ["runtime_abi": String(BenchCore.runtimeABIVersion),
                                    "driver_build": EnvironmentSnapshot.build,
                                    // read after the trials; the run's raw result, which the harness keeps in the
                                    // run's folder, names the build that made it
                                    "driver_sha256": EnvironmentSnapshot.executableSHA256 ?? "unknown"])
    }
}

/// Host-wide wired memory around a run (it holds the Neural Engine's copies of the weights, which the process's
/// footprint does not count).
public struct WiredReadings: Codable, Sendable {
    public let beforeOpen: UInt64
    public let afterLoad: UInt64
    public let trialEnds: [UInt64]

    enum CodingKeys: String, CodingKey {
        case beforeOpen = "before_open"
        case afterLoad = "after_load"
        case trialEnds = "trial_ends"
    }
}

/// Everything one run reports to the harness, as one JSON object.
public struct RunReport: Encodable, Sendable {
    public let engine: String
    public let units: String
    public let kvBuffers: String
    public let capacity: Int?
    public let promptTokens: Int
    public let generate: Int
    /// The bundle's open, the session's creation and its prepare, in all and part by part.
    public let loadNs: UInt64
    public let load: RuntimeEngine.LoadTimes
    public let trials: [TrialResult]
    public let physFootprintPeakBytes: UInt64
    public let wiredBytes: WiredReadings
    public let versions: [String: String]

    enum CodingKeys: String, CodingKey {
        case engine, units, capacity, generate, load, trials, versions
        case kvBuffers = "kv_buffers"
        case promptTokens = "prompt_tokens"
        case loadNs = "load_ns"
        case physFootprintPeakBytes = "phys_footprint_peak_bytes"
        case wiredBytes = "wired_bytes"
    }

    public func json() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return String(decoding: try encoder.encode(self), as: UTF8.self)
    }
}
