import CoreML
import Foundation
@testable import SolitonRuntime
import Testing

// The step executor and the model host on fake functions (testing.md: fakes only below the C ABI); the real Core ML
// path runs in tests/runtime/test_binding.py on compiled bundles.

/// A fake function. With int32 ports it mixes, as the prototype's fake session: each output an integer mixed from the
/// function's index, its inputs in port order and its states, plus the output's port index, each state's next value
/// mixed from that; of a KV cache, an integer per chunk, it sees those of the chunks before the one its port `i99`
/// names, as a call's mask shows it. With fp16 ports it fills each output with its first input's first value plus one and counts its
/// calls in its states. It counts its binds and calls.
final class FakeFunction: LoadedFunction {
    let spec: FunctionSpec
    let index: Int
    var binds = 0
    var calls = 0
    var fails = false
    /// Its call that fails when it has made this many calls (then never again).
    var failsAtCall: Int?
    /// Its call sites hold only their inputs' Core ML arrays, as Core ML's do, not the tensors.
    var arraysOnly = false
    /// The KV caches each of its calls reports handing to the device, before it can fail.
    var handsOver = 0
    /// Each call's time, in seconds, and what each call reports first, on the run's thread.
    var callTime = 0.0
    var onCall: ((String) -> Void)?

    init(_ spec: FunctionSpec) {
        self.spec = spec
        index = Int(spec.name.filter(\.isNumber)) ?? 0
    }

    var outputs: [String: (DType, [Int])] {
        Dictionary(uniqueKeysWithValues: spec.outputs.map { ($0.name, ((try? DType(manifest: $0.dtype)) ?? .float16, $0.shape)) })
    }

    func makeState() throws -> FunctionState { FakeState() }

    func bind(inputs: [String: Tensor], outputs: [String: Tensor]) throws -> CallSite {
        binds += 1
        for port in spec.inputs where inputs[port.name] == nil { throw SolitonError.runtime("\(port.name) is not bound") }
        if arraysOnly {
            return FakeSite(function: self, inputs: [:], arrays: try inputs.mapValues { try $0.multiArray }, outputs: outputs)
        }
        return FakeSite(function: self, inputs: inputs, outputs: outputs)
    }
}

final class FakeState: FunctionState {
    var values: [String: Float] = [:]

    func read(_ port: String, into tensor: Tensor) throws { HostOps.store(tensor, 0, values[port] ?? 0) }

    func write(_ port: String, from tensor: Tensor?) throws { values[port] = tensor?.float(at: 0) ?? 0 }
}

final class FakeSite: CallSite {
    let function: FakeFunction
    let inputs: [String: Tensor]
    let arrays: [String: MLMultiArray]
    let outputs: [String: Tensor]
    private(set) var handOvers = 0

    init(function: FakeFunction, inputs: [String: Tensor], arrays: [String: MLMultiArray] = [:],
         outputs: [String: Tensor]) {
        self.function = function
        self.inputs = inputs
        self.arrays = arrays
        self.outputs = outputs
    }

    /// An int32 input's value, from its tensor or, for an arrays-only site, from the memory its array holds.
    func value(_ port: String) -> Int {
        if let t = inputs[port] {
            guard t.count > 1, let chunk = inputs["i99"] else { return Int(t.ints()[0]) }
            return seen(ints(t), Int(chunk.ints()[0]))
        }
        return Int(arrays[port]!.withUnsafeBytes { $0.load(as: Int32.self) })
    }

    func run(state: FunctionState?) throws {
        function.onCall?(function.spec.key)
        handOvers = function.handsOver                       // as Core ML's call site: counted before the call can fail
        if function.fails || function.failsAtCall == function.calls {
            function.fails = false
            function.failsAtCall = nil
            throw SolitonError.runtime("the call failed")
        }
        if function.callTime > 0 { Thread.sleep(forTimeInterval: function.callTime) }
        function.calls += 1
        let states = function.spec.states.map(\.name), fake = state as? FakeState
        if outputs.values.allSatisfy({ $0.dtype == .int32 }) {
            let ports = Set(inputs.keys).union(arrays.keys).sorted { Int($0.dropFirst())! < Int($1.dropFirst())! }
            var seed = mixed(function.index, ports.map(value))
            seed = mixed(seed, states.map { Int(fake?.values[$0] ?? 0) })
            for p in states { fake?.values[p] = Float(mixed(seed, [Int(fake?.values[p] ?? 0)])) }
            for (port, t) in outputs { _ = t.filled(Int32(seed + Int(port.dropFirst())!)) }
        } else {
            let first = inputs.keys.sorted().first.map { inputs[$0]!.float(at: 0) } ?? 0
            for t in outputs.values { for i in 0..<t.count { HostOps.store(t, i, first + 1) } }
            for p in states { fake?.values[p] = (fake?.values[p] ?? 0) + 1 }
        }
    }
}

/// Makes fake functions. A runtime that loads ahead calls it from background threads, so its records are locked; the
/// settings below are set before a run.
final class FakeLoader: FunctionLoader, @unchecked Sendable {
    private let lock = NSLock()
    private var log: [String] = []
    private var made: [(String, () -> FakeFunction?)] = []
    private var failures: Set<String> = []
    private var refusals: [String: Int] = [:]
    private var running = 0
    private var peak = 0
    private var loaders: Set<UInt> = []
    var arraysOnly = false
    /// Each load's time and each call's, in seconds.
    var loadTime = 0.0
    var callTime = 0.0
    /// Called by each function the loader makes as each call starts, on the run's thread.
    var onCall: ((String) -> Void)?

    private func locked<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }

    /// The functions loaded, in the order their loads started.
    var loads: [String] { locked { log } }
    /// Functions whose first call fails.
    var failing: Set<String> {
        get { locked { failures } }
        set { locked { failures = newValue } }
    }
    /// Functions whose next load fails, as a function Core ML cannot load.
    var unloadable: Set<String> {
        get { locked { Set(refusals.filter { $0.value > 0 }.keys) } }
        set { locked { refusals = Dictionary(uniqueKeysWithValues: newValue.map { ($0, 1) }) } }
    }

    /// Makes the next `times` loads of `key` fail.
    func refuse(_ key: String, times: Int) { locked { refusals[key] = times } }
    /// The most loads in flight at once.
    var mostInFlight: Int { locked { peak } }
    /// The threads the loads ran on.
    var threads: Set<UInt> { locked { loaders } }

    func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction {
        let refused = locked {
            log.append(spec.key)
            running += 1
            peak = max(peak, running)
            loaders.insert(currentThread())
            guard let n = refusals[spec.key], n > 0 else { return false }
            refusals[spec.key] = n - 1
            return true
        }
        defer { locked { running -= 1 } }
        if loadTime > 0 { Thread.sleep(forTimeInterval: loadTime) }
        if refused { throw SolitonError(.residency, "\(spec.key): cannot load function \(spec.name)") }
        let f = FakeFunction(spec)
        f.arraysOnly = arraysOnly
        f.callTime = callTime
        f.onCall = onCall
        locked {
            f.fails = failures.remove(spec.key) != nil
            made.append((spec.key, { [weak f] in f }))
        }
        return f
    }

    /// The functions made for `key` that are still alive.
    func alive(_ key: String) -> Int { locked { made.filter { $0.0 == key && $0.1() != nil }.count } }
}

func currentThread() -> UInt { UInt(bitPattern: pthread_self()) }

/// The load policies the executor's tests run under: ADR-038's, the default (one function ahead, four loads at once),
/// and others with one or two on-demand functions ahead and one or two loads at once.
let policies: [LoadPolicy] = [.onCall, .ahead, LoadPolicy(ahead: 2, threads: 2), LoadPolicy(ahead: 1, threads: 1)]

/// The on-demand functions a policy may hold loaded or loading at once.
func onDemandLimit(_ policy: LoadPolicy) -> Int { 1 + (policy.threads > 0 ? policy.ahead : 0) }

/// The most on-demand functions a runtime holds resident (loaded or loading) at once from now on, as each load starts.
final class Residency {
    var most = 0
    var sets: [Set<String>] = []

    init(_ runtime: Runtime) {
        runtime.host.onLoad = { [unowned self, unowned runtime] resident in
            self.sets.append(resident)
            self.most = max(self.most, resident.filter { runtime.bundle.functions[$0]?.load == .onDemand }.count)
        }
    }
}

// --------------------------------------------------------------------------------- random step programs

let stateBindings = [["s[0]"], ["s[1]"], [], ["s[0]"]]     // pkg.f0 and pkg.f3 share a state group

/// What a call at chunk `chunk`, or a window read there, sees of a KV cache.
func seen(_ cache: [Int], _ chunk: Int) -> Int { mixed(7, Array(cache.prefix(chunk))) }

func ints(_ t: Tensor) -> [Int] { (0..<t.count).map { Int(t.ints()[$0]) } }

/// Steps over the inputs, two KV caches and two states, as the prototype's test draws them. Each call is given its
/// chunk, which says what it sees of a cache.
func randomProgram(_ r: inout Stream) -> [Step] {
    var available = ["tokens", "position"], steps: [Step] = []
    for i in 0..<r.int(2..<10) {
        let kind = r.uniform()
        let reads = (0..<r.int(1..<4)).map { _ in r.choice(available + ["kv[0]", "kv[1]"]) }
        var outs = ["v\(i)"]
        if r.uniform() < 0.2 {
            let b = r.choice(available)
            if !outs.contains(b) { outs.append(b) }
        }
        let id = JSON.number("\(i)")
        if kind < 0.35 {
            var writes = outs.enumerated().map { ("o\($0)", $1) }
            if r.uniform() < 0.1 { writes.append(("o9", "kv[\(r.int(0..<2))]")) }     // some write a cache
            let f = r.int(0..<4)
            steps.append(step(i, op: "predict", function: "pkg.f\(f)",
                              named: reads.enumerated().map { ("i\($0)", $1) } + [("i99", "chunk")],
                              out: writes, states: stateBindings[f]))
        } else if kind < 0.6 {
            let rebind = r.uniform() < 0.5
            let inputs = ["kv[\(r.int(0..<2))]", r.choice(available), "chunk"]
            let named = rebind || r.uniform() < 0.5
            steps.append(step(i, op: "host.kv_store", inputs: inputs, outputs: named ? [inputs[0]] : nil,
                              attrs: ["id": id, "rebind": .bool(rebind)]))
            outs = []
        } else if kind < 0.7 {
            steps.append(step(i, op: "host.sample", inputs: [r.choice(available)], outputs: [outs[0]]))
            outs = [outs[0]]
        } else if kind < 0.85 {
            outs = [outs.last!]
            steps.append(step(i, op: "host.kv_window", inputs: ["kv[\(r.int(0..<2))]", "chunk"], outputs: outs))
        } else {
            steps.append(step(i, op: "host.mix", inputs: reads.filter { !$0.hasPrefix("kv") }, outputs: outs,
                              attrs: ["id": id, "n": .number("\(outs.count)")]))
        }
        for b in outs where !available.contains(b) { available.append(b) }
    }
    return steps
}

let persistentStates = ["kv[0]": [1, 2, 3, 4], "kv[1]": [5, 6, 7, 8], "s[0]": [3], "s[1]": [4]]

/// The program as written, chunk by chunk: each chunk's bindings, those it writes that persist written there.
func inOrder(_ steps: [Step], _ chunks: [[String: Int]], _ persistent: inout [String: [Int]]) -> [[String: Int]] {
    var out: [[String: Int]] = [], draws = 0
    for inputs in chunks {
        var local = inputs
        let chunk = inputs["chunk"] ?? 0
        func get(_ b: String) -> Int {
            if let v = local[b] { return v }
            return b.hasPrefix("kv") ? seen(persistent[b]!, chunk) : persistent[b]![0]
        }
        func set(_ b: String, _ v: Int) {
            if let old = persistent[b] { persistent[b] = old.map { _ in v } } else { local[b] = v }
        }
        for s in steps {
            let id = s.attrs["id"]?.int ?? 0
            switch s.op {
            case "predict":
                let f = Int(s.function!.filter(\.isNumber))!
                var seed = mixed(f, s.namedInputs.map { get($0.binding) })
                seed = mixed(seed, s.states.map { persistent[$0]![0] })
                for st in s.states { persistent[st] = [mixed(seed, persistent[st]!)] }
                for p in s.namedOutputs { set(p.binding, seed + Int(p.port.dropFirst())!) }
            case "host.kv_store":
                persistent[s.inputs[0]]![chunk] = mixed(id, [get(s.inputs[1])])
            case "host.kv_window":
                set(s.outputs[0], get(s.inputs[0]))
            case "host.sample":
                draws += 1
                set(s.outputs[0], mixed(draws, [get(s.inputs[0])]))
            default:
                for k in 0..<s.outputs.count { set(s.outputs[k], mixed(id + k, s.inputs.map(get))) }
            }
        }
        out.append(local)
    }
    return out
}

func mixingRuntime(_ program: [Step], loading: LoadPolicy = .ahead) -> (Runtime, FakeLoader) {
    let int1 = TensorPort(name: "", shape: [1], dtype: "int32")
    var functions: [String: FunctionSpec] = [:]
    for k in 0..<4 {
        let states = stateBindings[k].map { _ in TensorPort(name: k == 1 ? "s1" : "s0", shape: [1], dtype: "int32") }
        functions["pkg.f\(k)"] = FunctionSpec(
            key: "pkg.f\(k)", package: "components/text/pkg.mlpackage", name: "f\(k)", displayName: nil,
            load: k % 2 == 1 ? .onDemand : .eager, inputs: [],
            outputs: (0..<3).map { TensorPort(name: "o\($0)", shape: int1.shape, dtype: "int32") }
                + [TensorPort(name: "o9", shape: [4], dtype: "int32")], states: states,
            plannedResidency: [:])
    }
    let states = [StateSpec(kind: "kv", layers: [0, 1], shapePerLayer: [4], dtype: "int32", names: ["kv"], buckets: [],
                            pattern: "readonly_io"),
                  StateSpec(kind: "conv", layers: [0, 1], shapePerLayer: [1], dtype: "int32", names: ["s"], buckets: [],
                            pattern: nil)]
    let bundle = BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "text", states: states,
                                functions: functions, programs: ["p": program])
    let loader = FakeLoader()
    let runtime = Runtime(bundle: bundle, loader: loader, loading: loading)
    var draws: [ObjectIdentifier: Int] = [:]
    runtime.hostOverride = { session, step, args in
        let values = args.map { Int($0.ints()[0]) }, id = step.attrs["id"]?.int ?? 0
        switch step.op {
        case "host.kv_store":
            let cache = step.attrs["rebind"]!.bool! ? try tensor(ints(args[0])) : args[0]
            cache.ints()[values[2]] = Int32(mixed(id, [values[1]]))
            return [cache]
        case "host.kv_window":
            return [try int(seen(ints(args[0]), values[1]))]
        case "host.sample":
            draws[ObjectIdentifier(session), default: 0] += 1
            return [try int(mixed(draws[ObjectIdentifier(session)]!, values))]
        case "host.mix":
            return try (0..<step.attrs["n"]!.int!).map { try int(mixed(id + $0, values)) }
        default:
            return nil
        }
    }
    return (runtime, loader)
}

/// An int32 tensor of these values.
func tensor(_ values: [Int]) throws -> Tensor {
    let t = try Tensor(.int32, [values.count])
    for (i, v) in values.enumerated() { t.ints()[i] = Int32(v) }
    return t
}

/// A session with the persistent values the oracle starts from: the KV caches on the host, the states in their groups.
func mixingSession(_ runtime: Runtime) throws -> Session {
    let session = try runtime.session()
    for b in ["kv[0]", "kv[1]"] { session.persistent[b] = try tensor(persistentStates[b]!) }
    session.groups[.init(package: "pkg", bindings: ["s[0]"])] = .host(maker: "pkg.f0", values: ["s[0]": try int(3)])
    session.groups[.init(package: "pkg", bindings: ["s[1]"])] = .host(maker: "pkg.f1", values: ["s[1]": try int(4)])
    return session
}

/// Every persistent value the session holds: the KV caches, and the states wherever they are now.
func persistentValues(_ session: Session) throws -> [String: [Int]] {
    var out = ["kv[0]": ints(session.persistent["kv[0]"]!), "kv[1]": ints(session.persistent["kv[1]"]!)]
    for (group, held) in session.groups {
        switch held {
        case .live(let maker, let state):
            for (port, b) in zip(session.bundle.functions[maker]!.states, group.bindings) {
                let t = try int(0)
                try state.read(port.name, into: t)
                out[b] = ints(t)
            }
        case .host(_, let values):
            for (b, t) in values { out[b] = [Int(t.float(at: 0))] }
        }
    }
    return out
}

@Test(arguments: policies) func aStagedRunEndsAsTheProgramRunChunkByChunk(_ policy: LoadPolicy) throws {
    // Under every load policy: each run's values are the program's run in order, chunk by chunk, and no more
    // on-demand functions are resident at once than the policy allows; loading ahead does fill its allowance.
    var r = Stream(7), staged = 0, full = 0
    for _ in 0..<1000 {
        let program = randomProgram(&r)
        let chunks = (0..<r.int(1..<5)).map { c in ["tokens": 100 + c, "position": 64 * c, "chunk": c] }
        var reference = persistentStates
        let want = inOrder(program, chunks, &reference)
        for keep in [true, false] {
            let (runtime, _) = mixingRuntime(program, loading: policy)
            let residency = Residency(runtime)
            let session = try mixingSession(runtime)
            let inputs = try chunks.map { c in try c.mapValues { try int($0) } }
            let got = try session.run("p", inputs, keep: keep).map { values in
                values.filter { persistentStates[$0.key] == nil }.mapValues { Int($0.ints()[0]) }
            }
            #expect(try persistentValues(session) == reference, "\(program.map(\.op))")
            if keep {
                #expect(got == want, "\(program.map(\.op))")
            } else {
                #expect(got.allSatisfy { $0.isEmpty }, "\(program.map(\.op))")
            }
            #expect(residency.most <= onDemandLimit(policy), "\(program.map(\.op))")
            #expect(runtime.host.pending.isEmpty, "a run left a load in flight")
            full += residency.most > 1 ? 1 : 0              // the programs call two on-demand functions at most
            if keep { staged += session.staged["p"]!.count > 1 ? 1 : 0 }
        }
    }
    #expect(staged > 200, "\(staged) of 1000 programs ran in more than one stage")
    #expect(policy.threads == 0 || full > 100, "\(full) runs loaded an on-demand function ahead")
}

@Test(arguments: policies) func aFailedRunLeavesNoOnDemandFunctionBesideTheNext(_ policy: LoadPolicy) throws {
    // A run that fails in its second function's stage leaves that function loaded; the next run releases it before it
    // loads its first, so no more on-demand functions are resident at once than the policy allows.
    let program = [step(0, op: "predict", function: "pkg.f1", named: [("i0", "tokens")], out: [("o0", "h")]),
                   step(1, op: "predict", function: "pkg.f3", named: [("i0", "h")], out: [("o0", "h2")])]
    let (runtime, loader) = mixingRuntime(program, loading: policy)
    let session = try mixingSession(runtime)
    let chunks = try (0..<2).map { ["tokens": try int($0)] }
    loader.failing = ["pkg.f3"]
    #expect(throws: SolitonError.self) { _ = try session.run("p", chunks, keep: false, keeping: ["h2"]) }
    // both loaded (at once when several loads may run together), then f3's call failed
    #expect(loader.loads.sorted() == ["pkg.f1", "pkg.f3"] && runtime.loaded == ["pkg.f3"])
    let residency = Residency(runtime)
    _ = try session.run("p", chunks, keep: false, keeping: ["h2"])
    #expect(residency.most == min(onDemandLimit(policy), 2) && runtime.resident.isEmpty)
    #expect(residency.sets.first == ["pkg.f1"])                             // the failed run's function released first
}

@Test(arguments: policies) func aRunThatFailsWithALoadAheadInFlightLeavesItToTheNextRunsRelease(_ policy: LoadPolicy)
    throws {
    // The first function's first call fails while the second loads ahead: the run leaves both resident, and the next
    // run releases both (waiting for the load) before it loads anything.
    let program = [step(0, op: "predict", function: "pkg.f1", named: [("i0", "tokens")], out: [("o0", "h")]),
                   step(1, op: "predict", function: "pkg.f3", named: [("i0", "h")], out: [("o0", "h2")])]
    let (runtime, loader) = mixingRuntime(program, loading: policy)
    loader.loadTime = 0.02
    let session = try mixingSession(runtime)
    let chunks = try (0..<2).map { ["tokens": try int($0)] }
    loader.failing = ["pkg.f1"]
    #expect(throws: SolitonError.self) { _ = try session.run("p", chunks, keep: false, keeping: ["h2"]) }
    #expect(runtime.resident == (policy.threads > 0 ? ["pkg.f1", "pkg.f3"] : ["pkg.f1"]))
    let residency = Residency(runtime)
    _ = try session.run("p", chunks, keep: false, keeping: ["h2"])
    #expect(residency.sets.first == ["pkg.f1"] && residency.most <= onDemandLimit(policy))
    #expect(runtime.resident.isEmpty && loader.alive("pkg.f1") == 0 && loader.alive("pkg.f3") == 0)
}

/// A runtime of `n` on-demand functions called in a chain, each once per chunk.
func chainRuntime(_ n: Int, loading: LoadPolicy) -> (Runtime, FakeLoader) {
    let program = (0..<n).map { k in
        step(k, op: "predict", function: "pkg.f\(2 * k + 1)", named: [("i0", k == 0 ? "tokens" : "h\(k - 1)")],
             out: [("o0", "h\(k)")])
    }
    let int1 = TensorPort(name: "o0", shape: [1], dtype: "int32")
    var functions: [String: FunctionSpec] = [:]
    for k in 0..<n {
        functions["pkg.f\(2 * k + 1)"] = FunctionSpec(
            key: "pkg.f\(2 * k + 1)", package: "components/text/pkg.mlpackage", name: "f\(2 * k + 1)", displayName: nil,
            load: .onDemand, inputs: [], outputs: [int1], states: [], plannedResidency: [:])
    }
    let bundle = BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "text", states: [],
                                functions: functions, programs: ["p": program])
    let loader = FakeLoader()
    return (Runtime(bundle: bundle, loader: loader, loading: loading), loader)
}

@Test func aRunMakesOnlyTheCallsThatWhatItKeepsNeeds() throws {
    // Three functions in a chain, none of which writes a state: a run that keeps nothing calls and loads none, one
    // that keeps the second's result the first two, and one that keeps every binding all three.
    for (keep, keeping, called) in [(false, [], 0), (false, ["h1"], 2), (true, [], 3)] as [(Bool, Set<String>, Int)] {
        let (runtime, loader) = chainRuntime(3, loading: .onCall)
        let out = try runtime.session().run("p", [["tokens": try int(3)]], keep: keep, keeping: keeping)
        #expect(loader.loads == (0..<called).map { "pkg.f\(2 * $0 + 1)" })
        #expect(Set(out[0].keys) == (keep ? ["tokens", "h0", "h1", "h2"] : keeping))
    }
}

@Test func loadsAheadOverlapTheCallsBeforeThem() throws {
    // Six on-demand functions in a chain, each load and each call 40 ms: on call, the run waits for every load; ahead,
    // each load after the first runs during the call before it, and the run waits for little of it.
    var waited: [LoadPolicy: Double] = [:]
    for policy in [LoadPolicy.onCall, .ahead] {
        let (runtime, loader) = chainRuntime(6, loading: policy)
        loader.loadTime = 0.04
        loader.callTime = 0.04
        let session = try runtime.session()
        let out = try session.run("p", [["tokens": try int(3)]], keep: false, keeping: ["h5"])
        #expect(Array(out[0].keys) == ["h5"] && runtime.resident.isEmpty && loader.loads.count == 6)
        #expect(session.stats.loads == 6 && session.stats.loadNanos >= 6 * 40_000_000)
        waited[policy] = Double(session.stats.loadWaitNanos) / Double(session.stats.loadNanos)
        #expect(loader.threads.contains(currentThread()) == (policy.threads == 0))   // ahead: never on the run's
    }
    #expect(waited[.onCall] == 1)
    #expect(waited[.ahead]! < 0.5, "the run waited for \(waited[.ahead]!) of the loads' time")
}

@Test func aLoadAheadThatFailsIsMadeAgainAtItsFunctionsCall() throws {
    // A load ahead that fails once (memory pressure, say) is made again when the run calls the function, as a load on
    // call would be, and the run goes on; only a load at the call that fails too fails the run, and the next run
    // loads the function again.
    let (runtime, loader) = chainRuntime(3, loading: LoadPolicy(ahead: 1, threads: 1))     // loads in a known order
    loader.callTime = 0.01     // f3's load ahead has failed by the time the run comes to call f3
    let session = try runtime.session()
    let residency = Residency(runtime)
    loader.unloadable = ["pkg.f3"]
    _ = try session.run("p", [["tokens": try int(3)]], keep: false, keeping: ["h2"])
    #expect(loader.loads == ["pkg.f1", "pkg.f3", "pkg.f3", "pkg.f5"] && runtime.resident.isEmpty)
    #expect(session.stats.loads == 3 && session.stats.loadWaitNanos > 0)
    // f3 is made again on the run's thread with no load ahead beside it; f5 starts after
    #expect(residency.sets == [["pkg.f1"], ["pkg.f1", "pkg.f3"], ["pkg.f3"], ["pkg.f3", "pkg.f5"]])
    loader.refuse("pkg.f3", times: 2)
    do {
        _ = try session.run("p", [["tokens": try int(3)]], keep: false, keeping: ["h2"])
        Issue.record("a function that cannot load ran")
    } catch let e as SolitonError {
        #expect(e.kind == .residency && e.message.contains("step 1 of p (pkg.f3): pkg.f3: cannot load"), "\(e.message)")
    }
    // f1 was released after its call, and no load ahead started beside f3's failed one
    #expect(runtime.resident.isEmpty && session.stats.loads == 4)
    _ = try session.run("p", [["tokens": try int(3)]], keep: false, keeping: ["h2"])
    #expect(Array(loader.loads.suffix(3)) == ["pkg.f1", "pkg.f3", "pkg.f5"] && runtime.resident.isEmpty)
    #expect(session.stats.loads == 7)
}

@Test(.opensABundle) func eagerLoadsAheadThatFailedAreMadeAgainByTheNextRun() throws {
    // The decode set loads three at once; the second segment's load fails, and the run fails before it calls that
    // segment (the first one's call fails). The failed load, still pending and kept by the next run as one of its
    // eager functions, is made again there rather than failing that run with the old error.
    let scratch = try Scratch()
    let loader = FakeLoader()
    loader.loadTime = 0.01
    let runtime = try Runtime(url: try twoSegments(scratch), loading: LoadPolicy(ahead: 1, threads: 4), loader: loader)
    let session = try runtime.session()
    loader.refuse("sb01.decode_t16", times: 1)
    loader.failing = ["sb00.decode_t16"]
    #expect(throws: SolitonError.self) { try session.decode(3) }
    #expect(runtime.host.pending["sb01.decode_t16"] != nil)
    try session.reset()
    try session.decode(3)
    let decode: Set = ["sb00.decode_t16", "sb01.decode_t16", "head_00.head"]
    #expect(runtime.loaded == decode && session.logits != nil)
    #expect(loader.loads.filter { $0 == "sb01.decode_t16" }.count == 2)
}

@Test(.opensABundle, arguments: [1, 2, 4]) func theEagerFunctionsLoadAheadAsManyAtOnceAsThePolicyAllows(_ threads: Int) throws {
    // prepare() and a decode program's first run load its eager functions in the order it calls them, `threads` at a
    // time, off the run's thread.
    for prepared in [true, false] {
        let scratch = try Scratch()
        let loader = FakeLoader()
        loader.loadTime = 0.03
        let runtime = try Runtime(url: try twoSegments(scratch), loading: LoadPolicy(ahead: 1, threads: threads),
                                  loader: loader)
        let session = try runtime.session()
        if prepared { try session.prepare() } else { try session.decode(3) }
        let decode: Set = ["sb00.decode_t16", "sb01.decode_t16", "head_00.head"]
        #expect(runtime.loaded == decode && Set(loader.loads) == decode && session.stats.loads == 3)
        #expect(loader.mostInFlight == min(threads, 3) && !loader.threads.contains(currentThread()))
        if threads == 1 { #expect(loader.loads == ["sb00.decode_t16", "sb01.decode_t16", "head_00.head"]) }
    }
}

// ------------------------------------------------------------------ a two-segment bundle on fake functions

/// Two segments, each with an eager decode and an on-demand prefill function sharing a KV cache and a state, and a
/// head shard; prefill chunks of 4, capacity 16; the fixtures' embedding table.
func twoSegments(_ scratch: Scratch, secondDecodeState: String = "conv[1]") throws -> URL {
    try syntheticBundle(scratch) { _ in
        func segment(_ k: Int, _ entry: String, _ s: Int, load: String) -> String {
            """
            {"package": "components/text/sb0\(k).mlpackage", "name": "\(entry)_t16", "load": "\(load)",
             "inputs": [{"name": "hidden", "shape": [1, 24, 1, \(s)], "dtype": "fp16"},
                        {"name": "kv", "shape": [1, 4, 1, 16], "dtype": "fp16"}],
             "outputs": [{"name": "hidden_out", "shape": [1, 24, 1, \(s)], "dtype": "fp16"},
                         {"name": "kv_new", "shape": [1, 4, 1, \(s)], "dtype": "fp16"}],
             "states": [{"name": "conv_0", "shape": [1, 2], "dtype": "fp16"}]}
            """
        }
        func calls(_ entry: String, _ extra: String) -> String {
            """
            {"op": "predict", "function": "sb00.\(entry)_t16", "in": {"hidden": "h", "kv": "kv_k[0]"},
             "states": ["conv[0]"], "out": {"hidden_out": "h1", "kv_new": "new0"}},
            {"op": "host.kv_store", "pattern": "readonly_io", "in": ["kv_k[0]", "new0", "position"\(extra)], "out": ["kv_k[0]"]},
            {"op": "predict", "function": "sb01.\(entry)_t16", "in": {"hidden": "h1", "kv": "kv_k[1]"},
             "states": ["\(entry == "decode" ? secondDecodeState : "conv[1]")"], "out": {"hidden_out": "h_out", "kv_new": "new1"}},
            {"op": "host.kv_store", "pattern": "readonly_io", "in": ["kv_k[1]", "new1", "position"\(extra)], "out": ["kv_k[1]"]}
            """
        }
        return """
        {"format": "soliton-bundle", "format_version": 1, "backend": {"kind": "coreml", "min_os": {"macOS": "27.0.1"}},
         "components": [{"name": "text",
           "states": [{"kind": "kv", "layers": [0, 1], "shape_per_layer": [1, 4, 1, "T"], "dtype": "fp16",
                       "names": ["kv_k"], "buckets": [16], "pattern": "readonly_io"},
                      {"kind": "conv", "layers": [0, 1], "shape_per_layer": [1, 2], "dtype": "fp16", "names": ["conv"],
                       "update": "overwrite"}],
           "functions": [\(segment(0, "decode", 1, load: "eager")), \(segment(0, "prefill", 4, load: "on_demand")),
                         \(segment(1, "decode", 1, load: "eager")), \(segment(1, "prefill", 4, load: "on_demand")),
             {"package": "components/text/head_00.mlpackage", "name": "head", "load": "eager",
              "inputs": [{"name": "hidden", "shape": [1, 24, 1, 1], "dtype": "fp16"}],
              "outputs": [{"name": "logits", "shape": [1, 40, 1, 1], "dtype": "fp16"}]}],
           "step_programs": {
             "decode_t16": [
               {"op": "host.embedding_lookup", "in": "tokens", "out": "h", "attrs": {"shape": [1, 24, 1, 1], "dtype": "fp16"}},
               \(calls("decode", "")),
               {"op": "predict", "function": "head_00.head", "in": {"hidden": "h_out"}, "out": {"logits": "shard"}},
               {"op": "host.logits_merge", "in": ["shard"], "out": ["logits"], "attrs": {}},
               {"op": "host.sample", "in": "logits", "out": "next_token"}],
             "prefill_t16": [
               {"op": "host.embedding_lookup", "in": "tokens", "out": "h", "attrs": {"shape": [1, 24, 1, 4], "dtype": "fp16"}},
               \(calls("prefill", ", \"lengths\""))]}}],
         "pipelines": [{"name": "chat", "driver": "autoregressive", "components": ["text"],
                        "host": {"embedding": "host/embedding"}}],
         "content_hash": ""}
        """
    }
}

@Test(.opensABundle, arguments: [LoadPolicy.onCall, .ahead])
func aSessionHoldsOneEntryPointsFunctionsAtATimeAndReleasesTheirModels(_ policy: LoadPolicy) throws {
    let scratch = try Scratch()
    let loader = FakeLoader()
    let runtime = try Runtime(url: try twoSegments(scratch), loading: policy, loader: loader)
    let session = try runtime.session()
    let residency = Residency(runtime)
    var calls: [(String, Set<String>)] = []                  // each call, and the functions resident then
    loader.onCall = { [unowned runtime] key in calls.append((key, runtime.resident)) }
    #expect(runtime.loaded.isEmpty)                          // nothing loads before a program runs
    try session.prefill(Array(1...9))                        // three chunks
    #expect(loader.loads.sorted() == ["sb00.prefill_t16", "sb01.prefill_t16"])     // each once, however many chunks
    #expect(runtime.resident.isEmpty)
    let first = calls.filter { $0.0 == "sb00.prefill_t16" }, second = calls.filter { $0.0 == "sb01.prefill_t16" }
    #expect(first.count == 3 && second.count == 3)
    if policy == .onCall {
        // ADR-038: no function loaded while another loads; one prefill function at a time
        #expect(residency.sets == [["sb00.prefill_t16"], ["sb01.prefill_t16"]])
        #expect(calls.allSatisfy { $0.1 == [$0.0] })
    } else {
        // ADR-041: the second prefill function loads while the first runs its chunks; never a third beside them
        #expect(residency.sets == [["sb00.prefill_t16"], ["sb00.prefill_t16", "sb01.prefill_t16"]])
        #expect(first.allSatisfy { $0.1 == ["sb00.prefill_t16", "sb01.prefill_t16"] })
        #expect(second.allSatisfy { $0.1 == ["sb01.prefill_t16"] })
    }
    for t in [3, 4, 5] as [Int32] { try session.decode(t) }
    let decode: Set = ["sb00.decode_t16", "sb01.decode_t16", "head_00.head"]
    #expect(runtime.loaded == decode && Set(loader.loads.dropFirst(2)) == decode && loader.loads.count == 5)
    #expect(residency.most == onDemandLimit(policy))
    try session.prefill([7])
    #expect(runtime.loaded.isEmpty)
    for key in decode { #expect(loader.alive(key) == 0, "\(key)'s model outlived its release") }
    for key in ["sb00.prefill_t16", "sb01.prefill_t16"] { #expect(loader.alive(key) == 0, "\(key) outlived the prefill") }
    try session.prepare()
    #expect(runtime.loaded == decode)
    #expect(session.position == 13 && session.stats.decodeSteps == 3 && session.stats.prefillTokens == 10)
    #expect(session.stats.loads == 10)
}

@Test(.opensABundle) func statesCarryFromPrefillIntoDecodeAndDecodeReusesItsCallSites() throws {
    let scratch = try Scratch()
    let loader = FakeLoader()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: loader)
    let session = try runtime.session()
    try session.prefill(Array(1...9))                        // each prefill function called for three chunks
    for t in [3, 4, 5, 6] as [Int32] { try session.decode(t) }
    var counts: [String: Float] = [:]
    for (group, held) in session.groups {
        guard case .live(let maker, let state) = held else { Issue.record("\(group) is not live"); continue }
        #expect(maker.hasSuffix("decode_t16"))
        counts[group.bindings[0]] = (state as! FakeState).values["conv_0"]
    }
    #expect(counts == ["conv[0]": 7, "conv[1]": 7])          // 3 prefill calls, then 4 decode calls, each
    let functions = runtime.host.loaded.mapValues { $0 as! FakeFunction }
    #expect(functions.values.allSatisfy { $0.binds == 1 && $0.calls == 4 })
    let logits = session.logits
    try session.decode(7)
    #expect(session.logits === logits)                        // the same tensor, rewritten
    #expect(session.persistent["kv_k[0]"]!.halves()[16 * 0 + 9] != 0)   // column 9, the first decode step's
    try session.reset()
    #expect(session.position == 0 && session.groups.isEmpty && session.logits == nil)
    #expect(session.persistent.values.allSatisfy { t in t.halves().allSatisfy { $0 == 0 } })
}

/// The two-segment bundle whose prefill takes token 3's rows from the caller.
func pictureRuntime(_ scratch: Scratch, _ loader: FakeLoader) throws -> Runtime {
    let url = try twoSegments(scratch), manifest = url.appendingPathComponent("manifest.json")
    let shape = "\"shape\": [1, 24, 1, 4], \"dtype\": \"fp16\"}}", text = try String(contentsOf: manifest, encoding: .utf8)
    #expect(text.contains(shape))
    try text.replacingOccurrences(of: shape, with: "\(shape.dropLast(2)), \"placeholders\": [{\"token\": 3}]}}")
        .write(to: manifest, atomically: true, encoding: .utf8)
    return try Runtime(url: url, loader: loader)
}

@Test(.opensABundle) func aPromptsPlaceholdersTakeTheCallersRowsAcrossItsChunks() throws {
    let scratch = try Scratch()
    let runtime = try pictureRuntime(scratch, FakeLoader())
    let session = try runtime.session(), name = "prefill_t16", program = session.bundle.programs[name]!
    let ids: [Int32] = [1, 3, 3, 2, 5, 6, 7, 8, 3, 9, 3]
    let rows = try Tensor(.float32, [4, 24])
    for i in 0..<rows.count { rows.floats()[i] = Float(100 * (i / 24) + i % 24) }
    try session.check(rows, for: ids, of: name)
    let plain = try runtime.session().byProgram(name, program, ids, keeping: ["h"])
    let given = try session.byProgram(name, program, ids, keeping: ["h"], given: rows)
    var next = 0
    for (c, (a, b)) in zip(plain, given).enumerated() {
        let table = a.values["h"]!, got = b.values["h"]!
        for j in 0..<4 {
            let index = 4 * c + j, taken = index < ids.count && ids[index] == 3
            for d in 0..<24 {
                #expect(got.float(at: 4 * d + j) == (taken ? rows.floats()[24 * next + d] : table.float(at: 4 * d + j)))
            }
            next += taken ? 1 : 0
        }
    }
    #expect(next == 4 && session.position == 11)
}

@Test(.opensABundle) func rowsThatAreNotThePlaceholdersAreRefused() throws {
    let scratch = try Scratch(), loader = FakeLoader()
    let session = try pictureRuntime(scratch, loader).session()
    for shape in [[3, 24], [2, 23]] {
        #expect(throws: SolitonError(.invalid, "rows of shape \(shape) for 2 placeholder tokens of width 24")) {
            try session.prefill([3, 1, 3], rows: Tensor(.float32, shape))
        }
    }
    #expect(session.position == 0 && loader.loads.isEmpty)
    try session.prefill([3, 1, 3], rows: Tensor(.float32, [2, 24]))
    #expect(session.position == 3)
    let other = try Scratch(), plain = try Runtime(url: try twoSegments(other), loader: FakeLoader()).session()
    #expect(throws: SolitonError.self) { try plain.prefill([3], rows: Tensor(.float32, [1, 24])) }
}

@Test(.opensABundle) func theKVCapacityBoundsASessionBeforeAnyCall() throws {
    let scratch = try Scratch()
    let loader = FakeLoader()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: loader)
    let session = try runtime.session(capacity: 16)
    #expect(throws: SolitonError(.capacity, "the KV cache holds 16 positions; 17 more at position 0 would overflow it")) {
        try session.prefill(Array(repeating: 2, count: 17))
    }
    try session.prefill(Array(repeating: 2, count: 15))
    try session.decode(2)
    #expect(throws: SolitonError(.capacity, "the KV cache holds 16 positions; 1 more at position 16 would overflow it")) {
        try session.decode(2)
    }
    #expect(session.position == 16 && session.stats.decodeSteps == 1)
    #expect(throws: SolitonError.self) { _ = try runtime.session(capacity: 32) }      // not a bucket
}

@Test(.opensABundle) func aStateGroupBoundAgainDifferentlyIsRefused() throws {
    // Decode's second segment binds the first segment's state: another grouping than prefill's, which would start
    // that state from zero.
    let scratch = try Scratch()
    let runtime = try Runtime(url: try twoSegments(scratch, secondDecodeState: "conv[0]"), loader: FakeLoader())
    let session = try runtime.session()
    try session.prefill([1, 2])
    do {
        try session.decode(3)
        Issue.record("a state bound in two groups was not refused")
    } catch let e as SolitonError {
        #expect(e.message.contains("would start from zero"), "\(e.message)")
    }
}

@Test(.opensABundle) func aPrefillByDecodeStepsCountsItsTokensAsPrefilledAndGivesNoLogits() throws {
    // A bundle without a prefill program prefills by decode steps; the C ABI says a prefill gives no logits.
    let scratch = try Scratch()
    let runtime = try Runtime(url: try syntheticBundle(scratch), loader: FakeLoader())
    let session = try runtime.session()
    try session.decode(4)
    #expect(session.logits != nil)
    try session.prefill([1, 2, 3])
    #expect(session.logits == nil && session.nextToken == nil)
    #expect(session.position == 4 && session.stats.prefillTokens == 3 && session.stats.decodeSteps == 1)
    #expect(throws: SolitonError.self) { _ = try runtime.session(sampling: SamplingParams(temperature: -1)) }
    #expect(throws: SolitonError.self) { _ = try runtime.session(sampling: SamplingParams(temperature: 1, topP: 0)) }
}

@Test(.opensABundle) func generationStopsAtAStopToken() throws {
    let scratch = try Scratch()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: FakeLoader())
    let (tokens, logits) = try runtime.session().generate([1, 2, 3], maxTokens: 4)
    #expect(tokens.count == 4 && logits.count == 4 && logits[0].count == 40)
    let (stopped, _) = try runtime.session().generate([1, 2, 3], maxTokens: 4, stop: [tokens[0]])
    #expect(stopped == [tokens[0]])
    #expect(throws: SolitonError.self) { _ = try runtime.session().generate([], maxTokens: 1) }
}

final class Held: @unchecked Sendable {
    var tensor: Tensor?
}

/// A decode program's cached call site never runs on an input tensor that was replaced: a site holds only its inputs'
/// arrays (as Core ML's does), and the session's check of what a site was bound to must hold even when the old input
/// is freed just before its replacement is allocated, at what may be the same address.
@Test func aCachedCallSiteIsRebuiltForAReplacedInput() throws {
    let program = [step(0, op: "host.mix", inputs: ["tokens"], outputs: ["x"], attrs: ["id": .number("1"), "n": .number("1")]),
                   step(1, op: "predict", function: "pkg.f2", named: [("i0", "x")], out: [("o0", "y")])]
    let (runtime, loader) = mixingRuntime(program)
    loader.arraysOnly = true
    let previous = Held()
    let mix = runtime.hostOverride!
    runtime.hostOverride = { session, step, args in
        if step.op == "host.mix" { previous.tensor = nil }   // the last run's input freed, unless the site holds it
        return try mix(session, step, args)
    }
    let session = try mixingSession(runtime)
    for i in 0..<64 {
        previous.tensor = session.frames["p"]?["x"]
        session.frames["p"]?["x"] = nil
        let y = try session.run("p", [["tokens": try int(100 + i)]], keep: true)[0]["y"]!
        #expect(Int(y.ints()[0]) == mixed(2, [mixed(1, [100 + i])]), "run \(i)")
    }
}

/// A state its function takes and returns (a bundle's conv and recurrent states) has two tensors that change places at
/// each call: no value is copied, and a decode loop keeps its two call sites. A call that fails leaves the state as it
/// was, and a snapshot put back holds whichever of the two is the state's by then.
@Test func aReturnedStateAlternatesBetweenTwoTensorsAndCallSites() throws {
    let program = [step(0, op: "predict", function: "pkg.f2", named: [("i0", "s[0]")],
                        out: [("o0", "s[0]"), ("o1", "y")])]
    let (runtime, _) = mixingRuntime(program)
    let session = try runtime.session()
    var want = 0, tensors: [ObjectIdentifier] = []
    func next() throws {
        want = mixed(2, [want])
        let out = try session.run("p", [[:]], keep: true)[0]
        #expect(Int(out["s[0]"]!.ints()[0]) == want && Int(out["y"]!.ints()[0]) == want + 1)
        tensors.append(ObjectIdentifier(session.persistent["s[0]"]!))
    }
    for _ in 0..<6 { try next() }
    #expect(tensors[0] != tensors[1] && Set(tensors).count == 2)
    #expect((2..<6).allSatisfy { tensors[$0] == tensors[$0 - 2] })
    let function = runtime.host.loaded["pkg.f2"] as! FakeFunction
    #expect(function.binds == 2 && function.calls == 6)
    function.fails = true
    #expect(throws: SolitonError.self) { try session.run("p", [[:]], keep: true) }
    #expect(Int(session.persistent["s[0]"]!.ints()[0]) == want)
    let snapshot = StateSnapshot(), kept = want
    try session.snapshot(into: snapshot)
    try next()                                               // the state is now the other tensor
    try session.restore(snapshot)
    want = kept
    for _ in 0..<3 { try next() }
    #expect(function.binds == 2 && Set(tensors).count == 2)
}

/// A call that fails after handing its caches to the device still counts them in the session's stats.
@Test func aFailedCallCountsTheCachesItHandedOver() throws {
    let program = [step(0, op: "predict", function: "pkg.f2", named: [("i0", "tokens")], out: [("o0", "y")])]
    let (runtime, loader) = mixingRuntime(program)
    loader.failing = ["pkg.f2"]
    let session = try mixingSession(runtime)
    let f = try #require(try runtime.host.function("pkg.f2").0 as? FakeFunction)
    f.handsOver = 2
    #expect(throws: SolitonError.self) { _ = try session.run("p", [["tokens": try int(1)]], keep: true) }
    #expect(session.stats.kvHandOvers == 2 && session.stats.predictions == 1)
    _ = try session.run("p", [["tokens": try int(1)]], keep: true)
    #expect(session.stats.kvHandOvers == 4)
}

// ------------------------------------------------------------------ prefill routes (ADR-041)

@Test(.opensABundle) func aSessionPrefillsByDecodeStepsWhenItsRouteSaysSo() throws {
    // By decode steps: no prefill function loads, the decode program's stay loaded, the tokens count as prefilled
    // through decode steps, the prefill gives no logits and draws nothing from the session's sampler.
    let scratch = try Scratch()
    let loader = FakeLoader()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: loader)
    let session = try runtime.session(sampling: SamplingParams(temperature: 1, seed: 7), prefill: .decodeSteps)
    try session.decode(3)
    let decode: Set = ["sb00.decode_t16", "sb01.decode_t16", "head_00.head"]
    #expect(runtime.loaded == decode)
    let stream = session.sampler.stream.state
    try session.prefill([4, 5, 6])
    #expect(Set(loader.loads) == decode && loader.loads.count == 3 && runtime.loaded == decode)
    #expect(session.logits == nil && session.nextToken == nil && session.sampler.stream.state == stream)
    #expect(session.position == 4 && session.stats.prefillTokens == 3 && session.stats.prefillDecodeTokens == 3)
    #expect(session.stats.decodeSteps == 1)
    let program = try runtime.session(prefill: .program)
    try program.prefill([1, 2])
    #expect(program.stats.prefillDecodeTokens == 0 && loader.loads.contains("sb00.prefill_t16"))
}

@Test(.opensABundle) func theAutoRouteTakesDecodeStepsForPromptsItsMeasuredCostsFavour() throws {
    let scratch = try Scratch()
    let loader = FakeLoader()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: loader)
    let decode: Set = ["sb00.decode_t16", "sb01.decode_t16", "head_00.head"]
    // Nothing measured: the prefill program. The decode step after its one chunk loads the decode set again, which
    // gives a staged sample; the next one, which loads nothing, a step. One staged sample is not enough to choose.
    let first = try runtime.session(prefill: .auto)
    try first.prefill([1, 2])
    #expect(first.stats.prefillDecodeTokens == 0 && runtime.costs.isEmpty)
    try first.decode(3)
    #expect(runtime.costs["decode_t16"]?.stagedCount == 1 && runtime.costs["decode_t16"]?.step == nil)
    try first.decode(4)
    #expect(runtime.costs["decode_t16"]?.step != nil && runtime.costs["decode_t16"]?.threshold == nil)
    // A step of 100 and staged prefills of at least 1000: decode steps reach the first token sooner up to 8 tokens.
    let costs = PrefillCosts(steps: [100], staged: [1000, 1500])
    runtime.costs["decode_t16"] = costs
    let second = try runtime.session(prefill: .auto)
    try second.prefill(Array(1...8))                          // the decode set loaded: decode steps
    #expect(second.stats.prefillDecodeTokens == 8 && runtime.loaded == decode)
    let pinned = try runtime.session()                        // the default route is the program's, whatever the costs
    runtime.costs["decode_t16"] = costs
    try pinned.prefill(Array(1...8))
    #expect(pinned.route == .program && pinned.stats.prefillDecodeTokens == 0 && runtime.loaded.isEmpty)
    try pinned.decode(3)
    runtime.costs["decode_t16"] = costs
    let third = try runtime.session(prefill: .auto)
    try third.prefill(Array(1...9))                           // one token more: the prefill program
    #expect(third.stats.prefillDecodeTokens == 0 && runtime.loaded.isEmpty)
    runtime.costs["decode_t16"] = costs
    let fourth = try runtime.session(prefill: .auto)
    try fourth.prefill([1, 2])                                // the decode set not loaded: the prefill program
    #expect(fourth.stats.prefillDecodeTokens == 0)
    try fourth.reset()
    #expect(fourth.stats == SessionStats())
}

@Test func theCostModelTakesTheMedianStepAndTheLeastStagedPrefill() {
    // The threshold is the largest n with (n + 1) steps under the staged cost. It needs two staged samples; the least
    // of them counts, so a first, cold one gives way; the step is the median of the latest nine, so one slow step
    // does not move it.
    #expect(PrefillCosts(steps: [100], staged: [1000, 1000]).threshold == 8)
    #expect(PrefillCosts(steps: [100], staged: [1001, 1001]).threshold == 9)
    #expect(PrefillCosts(steps: [600], staged: [1000, 1000]).threshold == 0)
    #expect(PrefillCosts(steps: [100], staged: [1000]).threshold == nil)
    #expect(PrefillCosts(steps: [], staged: [1000, 1000]).threshold == nil)
    #expect(PrefillCosts(steps: [100], staged: [10_000, 1000]).threshold == 8)
    #expect(PrefillCosts(steps: [100], staged: [1000, 10_000]).threshold == 8)
    var costs = PrefillCosts(steps: Array(repeating: 100, count: 8) + [5000], staged: [1000, 1000])
    #expect(costs.step == 100 && costs.threshold == 8)
    for _ in 0..<9 { costs.record(step: 200) }                  // only the latest nine count
    #expect(costs.recentSteps.count == 9 && costs.step == 200 && costs.threshold == 3)
}

@Test(.opensABundle) func aPrefillByDecodeStepsThatFailsLeavesNoLogits() throws {
    // Its second decode step fails: the first one's logits, a prefill token's, are not the session's.
    let scratch = try Scratch()
    let loader = FakeLoader()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: loader)
    let session = try runtime.session(prefill: .decodeSteps)
    try session.decode(3)
    #expect(session.logits != nil && session.nextToken != nil)
    let head = try #require(runtime.host.loaded["head_00.head"] as? FakeFunction)
    head.failsAtCall = head.calls + 1                         // the prefill's first step calls it; its second fails
    #expect(throws: SolitonError.self) { try session.prefill([4, 5, 6]) }
    #expect(session.logits == nil && session.nextToken == nil)
}

// -------------------------------------------------------------------- a call that fails part-way through its program

/// The loads and calls of `twoCalls` that fail next, each once, by function.
final class Failures: @unchecked Sendable {
    var loads: Set<String> = [], calls: Set<String> = []
}

/// Loads the functions of `inner` but those `failures` refuses.
final class RefusingLoader: FunctionLoader, @unchecked Sendable {
    let inner: RowLoader, failures: Failures

    init(_ inner: RowLoader, _ failures: Failures) {
        self.inner = inner
        self.failures = failures
    }

    func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction {
        if failures.loads.remove(spec.key) != nil { throw SolitonError(.residency, "\(spec.key): cannot load") }
        return try inner.load(spec, bundle: bundle)
    }
}

/// A runtime whose decode program calls two functions, each loaded when the run calls it: the speculative tests'
/// target (a recurrence kept in a state, which fails a call that is not at the position its states hold), then a
/// function without states.
func twoCalls(_ failures: Failures) -> Runtime {
    let kv = StateSpec(kind: "kv", layers: [0], shapePerLayer: [1, nil], dtype: "fp16", names: ["kv"], buckets: [64],
                       pattern: "readonly_io")
    let recurrent = StateSpec(kind: "recurrent", layers: [0], shapePerLayer: [1], dtype: "fp32", names: ["s"],
                              buckets: [], pattern: nil)
    let count = StateSpec(kind: "conv", layers: [0], shapePerLayer: [1], dtype: "fp32", names: ["n"], buckets: [],
                          pattern: nil)
    let first = spec("sb00.decode_t64", rows: 1, state: true, inputs: ["position"])
    let second = spec("sb01.decode_t64", rows: 1, state: false, inputs: ["position"], head: false)
    let ports = [("position", "position"), ("tokens", "tokens")]
    let program = [
        step(0, op: "predict", function: first.key, named: ports,
             out: [("hidden_out", "h_out"), ("next", "next_token"), ("logits", "logits")], states: ["s[0]", "n[0]"],
             attrs: ["shape": .array([.number("1"), .number("2"), .number("1"), .number("1")])]),
        step(1, op: "predict", function: second.key, named: ports, out: [("hidden_out", "h2")]),
    ]
    let target = targetBody(capacity: 64)
    func failing(_ key: String, _ body: RowFunction.Body? = nil) -> RowFunction.Body {
        { inputs, state, outputs, rows in
            if failures.calls.remove(key) != nil { throw SolitonError.runtime("the call of \(key) failed") }
            try body?(inputs, state, outputs, rows)
        }
    }
    let loader = RefusingLoader(RowLoader([first.key: failing(first.key, target), second.key: failing(second.key)]),
                                failures)
    let manifest = BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "text",
                                  states: [kv, recurrent, count], functions: [first.key: first, second.key: second],
                                  programs: ["decode_t64": program])
    return Runtime(bundle: manifest, loader: loader, loading: .onCall)
}

/// The error of `body`, which must fail.
func failure(_ body: () throws -> Void) -> SolitonError? {
    do {
        try body()
        Issue.record("the call did not fail")
    } catch let e as SolitonError {
        return e
    } catch {
        Issue.record("\(error)")
    }
    return nil
}

@Test(arguments: [(["sb01.decode_t64"], [String]()), (["sb00.decode_t64"], []), ([], ["sb01.decode_t64"])])
func aCallAfterOneThatFailedPartWayIsRefusedUntilAReset(_ calls: [String], _ loads: [String]) throws {
    // A decode step fails after its program's first call advanced the states by the step's token (the second
    // function's call or load fails), or in that call itself. The step made again would run its token on states
    // that may hold it already and give another token than plain decode's, without an error: it is refused, and so
    // is every other call, until a reset.
    let failures = Failures()
    let session = try twoCalls(failures).session()
    let want = reference([3], 4)
    if loads.isEmpty { #expect(try session.decode(3).next == want[0]) }      // a load fails in the first step
    let token = loads.isEmpty ? want[0] : 3, position = session.position
    failures.calls = Set(calls)
    failures.loads = Set(loads)
    let first = try #require(failure { try session.decode(token) })
    #expect(first.kind == (loads.isEmpty ? .runtime : .residency) && session.position == position)
    let retries: [() throws -> Void] = [{ _ = try session.decode(token) }, { try session.prefill([token]) }]
    for again in retries {
        let refused = try #require(failure(again))
        #expect(refused.kind == .invalid && refused.message.contains("reset the session"), "\(refused.message)")
        #expect(refused.message.contains(first.message) && session.position == position)
    }
    try session.reset()
    #expect(try session.generate([3], maxTokens: 4).0 == want)
}

@Test func aStepThatFailsBeforeItsProgramChangesAStateMayBeMadeAgain() throws {
    // The first function's load fails before any call: the states are as they were, and the step made again is plain
    // decode's.
    let failures = Failures()
    let session = try twoCalls(failures).session()
    let want = reference([3], 3)
    failures.loads = ["sb00.decode_t64"]
    #expect(failure { try session.decode(3) }?.kind == .residency && session.position == 0)
    #expect(try session.decode(3).next == want[0] && session.decode(want[0]).next == want[1])
    #expect(try session.decode(want[1]).next == want[2] && session.position == 3)
}

/// A caller's drafter that proposes nothing and fails to take the target's rows when asked.
final class FailingDrafter: Drafter {
    let name = "failing", functions: Set<String> = []
    var fails = false

    func reset() throws {}
    func release() throws {}
    func prepare() throws {}

    func accept(_ rows: TargetRows) throws {
        if fails {
            fails = false
            throw SolitonError.runtime("the drafter took no rows")
        }
    }

    func propose(after token: Int32, at position: Int, count: Int) throws -> [Int32] { [] }
}

@Test func aSpeculativeStepAfterOneThatFailedIsRefusedUntilAReset() throws {
    // The drafter fails to take the rows a step's verify call put into the states: the position is past the step's
    // token, which the step made again would run a second time.
    let drafter = FailingDrafter()
    let speculation = try Speculation(session: try speculativeRuntime().0.session(), drafter: .custom(drafter))
    let prompt: [Int32] = [6, 5, 4], want = reference(prompt, 5)
    try speculation.prefill(Array(prompt.dropLast()))
    #expect(try speculation.step(4) == [want[0]])
    drafter.fails = true
    let first = try #require(failure { _ = try speculation.step(want[0]) })
    #expect(first.kind == .runtime)
    let retries: [() throws -> Void] = [{ _ = try speculation.step(want[0]) }, { try speculation.prefill([want[0]]) }]
    for again in retries {
        let refused = try #require(failure(again))
        #expect(refused.kind == .invalid && refused.message.contains("reset the session"), "\(refused.message)")
    }
    try speculation.reset()
    #expect(try speculation.generate(prompt, maxTokens: 5) == want)
}
