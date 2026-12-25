import Foundation
import SolitonBenchCore
import Testing

/// A fake clock the fake engine advances: prefill costs `prefillNs` per token, a decode step `stepNs`, a load
/// `loadNs`.
final class FakeClock: @unchecked Sendable {
    var now: UInt64 = 1_000

    func advance(_ ns: UInt64) { now += ns }
}

/// An engine on the fake clock: it loads its decode functions once after each prefill, as the runtime does, and
/// counts its calls; its step program draws token + 1.
final class FakeEngine: BenchEngine {
    let clock: FakeClock
    let prefillNs: UInt64, stepNs: UInt64, loadNs: UInt64
    var calls: [String] = []
    var counts = RuntimeCounters()
    var needsLoad = false

    init(clock: FakeClock, prefillNs: UInt64 = 10, stepNs: UInt64 = 1_000, loadNs: UInt64 = 5_000) {
        self.clock = clock
        self.prefillNs = prefillNs
        self.stepNs = stepNs
        self.loadNs = loadNs
    }

    func reset() throws {
        calls.append("reset")
        counts = RuntimeCounters()
    }

    func prefill(_ tokens: UnsafeBufferPointer<Int32>) throws {
        calls.append("prefill \(tokens.count)")
        clock.advance(prefillNs * UInt64(tokens.count))
        counts.predictions += 2
        needsLoad = true
    }

    func decode(_ token: Int32) throws -> Int32 {
        calls.append("decode \(token)")
        if needsLoad {
            clock.advance(loadNs)
            counts.loads += 1
            counts.loadNs += loadNs
            needsLoad = false
        }
        clock.advance(stepNs)
        counts.predictions += 3
        counts.kvHandovers += 2
        counts.lastDecodePredictNs = stepNs - 100
        return token + 1
    }

    func counters() throws -> RuntimeCounters { counts }
}

func clocks(_ clock: FakeClock, thermal: String = "nominal") -> BenchClocks {
    BenchClocks(monotonicNs: { clock.now }, wallNs: { 1_700_000_000_000_000_000 + clock.now },
                thermalState: { thermal })
}

@Test func eachTrialTimesItsTokensFromTheRequestsStart() throws {
    let clock = FakeClock()
    let engine = FakeEngine(clock: clock)
    let results = try BundleRun.trials(engine: engine, prompt: [5, 6, 7, 8], generate: 3, trials: 2, warmup: 1,
                                       clocks: clocks(clock))
    #expect(results.map(\.warmup) == [true, false, false])
    for result in results {
        // prefill of 3 tokens (30 ns), then the first step with the decode set's reload, then two steps
        #expect(result.prefillEndNs == 30)
        let expected: [UInt64] = [6_030, 7_030, 8_030]
        #expect(result.tokenTimesNs == expected)
        #expect(result.tokens == [9, 10, 11])
        #expect(result.runtime.predictions == 2 + 3 * 3)
        #expect(result.runtime.decodePredictions == 2 * 3)
        #expect(result.runtime.loads == 1 && result.runtime.loadNs == 5_000)
        #expect(result.runtime.decodePredictNs == 2 * 900)
        #expect(result.runtime.kvHandovers == 6)
        #expect(result.thermal == ThermalRange(start: "nominal", end: "nominal"))
    }
    // a reset before every trial, the prompt but its last token prefilled, the last token decoded first
    let first = ["reset", "prefill 3", "decode 8", "decode 9", "decode 10"]
    #expect(engine.calls == first + first + first)
}

@Test func theWallClockMarksEachRequestsStart() throws {
    let clock = FakeClock()
    let results = try BundleRun.trials(engine: FakeEngine(clock: clock), prompt: [1, 2], generate: 2, trials: 2,
                                       warmup: 0, clocks: clocks(clock))
    #expect(results[1].wallStartNs - results[0].wallStartNs == results[0].tokenTimesNs.last!)
}

@Test func oneTokenPromptsAndOneTokenTrials() throws {
    let clock = FakeClock()
    let engine = FakeEngine(clock: clock)
    let results = try BundleRun.trials(engine: engine, prompt: [42], generate: 1, trials: 1, warmup: 0,
                                       clocks: clocks(clock))
    #expect(results.count == 1 && results[0].tokens == [43] && results[0].tokenTimesNs.count == 1)
    #expect(engine.calls == ["reset", "prefill 0", "decode 42"])
}

@Test func badArgumentsAreRefused() {
    let clock = FakeClock()
    let engine = FakeEngine(clock: clock)
    #expect(throws: BundleRunError.self) {
        try BundleRun.trials(engine: engine, prompt: [], generate: 4, trials: 1, warmup: 0, clocks: clocks(clock))
    }
    #expect(throws: BundleRunError.self) {
        try BundleRun.trials(engine: engine, prompt: [1], generate: 0, trials: 1, warmup: 0, clocks: clocks(clock))
    }
    #expect(throws: BundleRunError.self) {
        try BundleRun.trials(engine: engine, prompt: [1], generate: 1, trials: 0, warmup: 0, clocks: clocks(clock))
    }
    #expect(engine.calls.isEmpty)
}

@Test func trialCountsThatDoNotAddUpAreRefusedWhereTheSumWouldTrap() throws {
    let clock = FakeClock()
    let engine = FakeEngine(clock: clock)
    #expect(try BundleRun.trialCount(trials: 3, warmup: 1) == 4)
    #expect(throws: BundleRunError.tooManyTrials) { try BundleRun.trialCount(trials: 1, warmup: .max) }
    #expect(throws: BundleRunError.noTrials) { try BundleRun.trialCount(trials: 1, warmup: -1) }
    #expect(throws: BundleRunError.tooManyTrials) {
        try BundleRun.trials(engine: engine, prompt: [1], generate: 1, trials: 1, warmup: .max, clocks: clocks(clock))
    }
    #expect(engine.calls.isEmpty)
}

@Test func progressReportsEveryTrialInOrder() throws {
    let clock = FakeClock()
    var seen: [Int] = []
    _ = try BundleRun.trials(engine: FakeEngine(clock: clock), prompt: [1, 2], generate: 2, trials: 2, warmup: 1,
                             clocks: clocks(clock)) { index, _ in seen.append(index) }
    #expect(seen == [0, 1, 2])
}

@Test func aTrialRecordUsesTheHarnessKeys() throws {
    let clock = FakeClock()
    let result = try BundleRun.trials(engine: FakeEngine(clock: clock), prompt: [1, 2], generate: 2, trials: 1,
                                      warmup: 0, clocks: clocks(clock))[0]
    let object = try JSONSerialization.jsonObject(with: try JSONEncoder().encode(result)) as? [String: Any]
    #expect(Set(object?.keys.map { $0 } ?? []) == ["warmup", "token_times_ns", "prefill_end_ns", "wall_start_ns",
                                                    "thermal", "runtime", "tokens"])
    let runtime = object?["runtime"] as? [String: Any]
    #expect(Set(runtime?.keys.map { $0 } ?? []) == ["predictions", "decode_predictions", "loads", "load_ns",
                                                     "decode_predict_ns", "kv_handovers"])
}

@Test func aBundleThatDoesNotOpenIsARuntimeError() {
    #expect(throws: RuntimeError.self) {
        _ = try RuntimeEngine(bundle: "/nonexistent/x.soliton", units: .cpuOnly, kvBuffers: .host, capacity: nil)
    }
}

@Test func theProcessReportsItsPeakFootprint() {
    #expect(Residency.peakFootprintBytes() >= Residency.footprintBytes() / 2)
    #expect(Residency.peakFootprintBytes() > 0)
}
