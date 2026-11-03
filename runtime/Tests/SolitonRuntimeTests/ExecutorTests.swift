import CoreML
import Foundation
@testable import SolitonRuntime
import Testing

// The step executor and the model host on fake functions (testing.md: fakes only below the C ABI); the real Core ML
// path runs in tests/runtime/test_binding.py on compiled bundles.

/// A fake function. With int32 ports it mixes, as the prototype's fake session: each output an integer mixed from the
/// function's index, its inputs in port order and its states, plus the output's port index, each state's next value
/// mixed from that. With fp16 ports it fills each output with its first input's first value plus one and counts its
/// calls in its states. It counts its binds and calls.
final class FakeFunction: LoadedFunction {
    let spec: FunctionSpec
    let index: Int
    var binds = 0
    var calls = 0
    var fails = false
    /// Its call sites hold only their inputs' Core ML arrays, as Core ML's do, not the tensors.
    var arraysOnly = false
    /// The KV caches each of its calls reports handing to the device, before it can fail.
    var handsOver = 0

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
        if let t = inputs[port] { return Int(t.ints()[0]) }
        return Int(arrays[port]!.withUnsafeBytes { $0.load(as: Int32.self) })
    }

    func run(state: FunctionState?) throws {
        handOvers = function.handsOver                       // as Core ML's call site: counted before the call can fail
        if function.fails {
            function.fails = false
            throw SolitonError.runtime("the call failed")
        }
        function.calls += 1
        let states = function.spec.states.map(\.name), fake = state as? FakeState
        if outputs.values.allSatisfy({ $0.dtype == .int32 }) {
            let ports = Set(inputs.keys).union(arrays.keys).sorted { Int($0.dropFirst())! < Int($1.dropFirst())! }
            var seed = mixed(function.index, ports.map(value))
            seed = mixed(seed, states.map { Int(fake?.values[$0] ?? 0) })
            for p in states { fake?.values[p] = Float(mixed(seed, [Int(fake?.values[p] ?? 0)])) }
            for (port, t) in outputs { t.ints()[0] = Int32(seed + Int(port.dropFirst())!) }
        } else {
            let first = inputs.keys.sorted().first.map { inputs[$0]!.float(at: 0) } ?? 0
            for t in outputs.values { for i in 0..<t.count { HostOps.store(t, i, first + 1) } }
            for p in states { fake?.values[p] = (fake?.values[p] ?? 0) + 1 }
        }
    }
}

final class FakeLoader: FunctionLoader {
    var loads: [String] = []
    var made: [(String, () -> FakeFunction?)] = []
    var onLoad: ((FunctionSpec) -> Void)?
    /// Functions whose first call fails.
    var failing: Set<String> = []
    var arraysOnly = false

    func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction {
        onLoad?(spec)
        loads.append(spec.key)
        let f = FakeFunction(spec)
        f.fails = failing.remove(spec.key) != nil
        f.arraysOnly = arraysOnly
        made.append((spec.key, { [weak f] in f }))
        return f
    }

    /// The functions made for `key` that are still alive.
    func alive(_ key: String) -> Int { made.filter { $0.0 == key && $0.1() != nil }.count }
}

// --------------------------------------------------------------------------------- random step programs

let stateBindings = [["s[0]"], ["s[1]"], [], ["s[0]"]]     // pkg.f0 and pkg.f3 share a state group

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
            var writes = outs
            if r.uniform() < 0.1 { writes.append("kv[\(r.int(0..<2))]") }      // some write a cache
            let f = r.int(0..<4)
            steps.append(step(i, op: "predict", function: "pkg.f\(f)",
                              named: reads.enumerated().map { ("i\($0)", $1) },
                              out: writes.enumerated().map { ("o\($0)", $1) }, states: stateBindings[f]))
        } else if kind < 0.6 {
            let rebind = r.uniform() < 0.5
            let inputs = ["kv[\(r.int(0..<2))]", r.choice(available)]
            let named = rebind || r.uniform() < 0.5
            steps.append(step(i, op: "host.kv_store", inputs: inputs, outputs: named ? [inputs[0]] : nil,
                              attrs: ["id": id, "rebind": .bool(rebind)]))
            outs = []
        } else if kind < 0.7 {
            steps.append(step(i, op: "host.sample", inputs: [r.choice(available)], outputs: [outs[0]]))
            outs = [outs[0]]
        } else {
            steps.append(step(i, op: "host.mix", inputs: reads, outputs: outs,
                              attrs: ["id": id, "n": .number("\(outs.count)")]))
        }
        for b in outs where !available.contains(b) { available.append(b) }
    }
    return steps
}

let persistentStates = ["kv[0]": 1, "kv[1]": 2, "s[0]": 3, "s[1]": 4]

/// The program as written, chunk by chunk: each chunk's bindings, those it writes that persist written there.
func inOrder(_ steps: [Step], _ chunks: [[String: Int]], _ persistent: inout [String: Int]) -> [[String: Int]] {
    var out: [[String: Int]] = [], draws = 0
    for inputs in chunks {
        var local = inputs
        func get(_ b: String) -> Int { local[b] ?? persistent[b]! }
        func set(_ b: String, _ v: Int) {
            if persistent[b] != nil { persistent[b] = v } else { local[b] = v }
        }
        for s in steps {
            let id = s.attrs["id"]?.int ?? 0
            switch s.op {
            case "predict":
                let f = Int(s.function!.filter(\.isNumber))!
                var seed = mixed(f, s.namedInputs.map { get($0.binding) })
                seed = mixed(seed, s.states.map { persistent[$0]! })
                for st in s.states { persistent[st] = mixed(seed, [persistent[st]!]) }
                for (k, p) in s.namedOutputs.enumerated() { set(p.binding, seed + k) }
            case "host.kv_store":
                let v = mixed(id, s.inputs.map(get))
                if s.attrs["rebind"]!.bool! {
                    set(s.outputs[0], v)
                } else {
                    persistent[s.inputs[0]] = v
                }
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

func mixingRuntime(_ program: [Step]) -> (Runtime, FakeLoader) {
    let int1 = TensorPort(name: "", shape: [1], dtype: "int32")
    var functions: [String: FunctionSpec] = [:]
    for k in 0..<4 {
        let states = stateBindings[k].map { _ in TensorPort(name: k == 1 ? "s1" : "s0", shape: [1], dtype: "int32") }
        functions["pkg.f\(k)"] = FunctionSpec(
            key: "pkg.f\(k)", package: "components/text/pkg.mlpackage", name: "f\(k)", displayName: nil,
            load: k % 2 == 1 ? .onDemand : .eager, inputs: [],
            outputs: (0..<3).map { TensorPort(name: "o\($0)", shape: int1.shape, dtype: "int32") }, states: states,
            plannedResidency: [:])
    }
    let states = [StateSpec(kind: "kv", layers: [0, 1], shapePerLayer: [1], dtype: "int32", names: ["kv"], buckets: [],
                            pattern: "readonly_io"),
                  StateSpec(kind: "conv", layers: [0, 1], shapePerLayer: [1], dtype: "int32", names: ["s"], buckets: [],
                            pattern: nil)]
    let bundle = BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "text", states: states,
                                functions: functions, programs: ["p": program])
    let loader = FakeLoader()
    let runtime = Runtime(bundle: bundle, loader: loader)
    var draws: [ObjectIdentifier: Int] = [:]
    runtime.hostOverride = { session, step, args in
        let values = args.map { Int($0.ints()[0]) }, id = step.attrs["id"]?.int ?? 0
        switch step.op {
        case "host.kv_store":
            let v = mixed(id, values)
            if step.attrs["rebind"]!.bool! { return [try int(v)] }
            args[0].ints()[0] = Int32(v)
            return [args[0]]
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

/// A session with the persistent values the oracle starts from: the KV caches on the host, the states in their groups.
func mixingSession(_ runtime: Runtime) throws -> Session {
    let session = try runtime.session()
    session.persistent["kv[0]"] = try int(1)
    session.persistent["kv[1]"] = try int(2)
    session.groups[.init(package: "pkg", bindings: ["s[0]"])] = .host(maker: "pkg.f0", values: ["s[0]": try int(3)])
    session.groups[.init(package: "pkg", bindings: ["s[1]"])] = .host(maker: "pkg.f1", values: ["s[1]": try int(4)])
    return session
}

/// Every persistent value the session holds: the KV caches, and the states wherever they are now.
func persistentValues(_ session: Session) throws -> [String: Int] {
    var out = ["kv[0]": Int(session.persistent["kv[0]"]!.ints()[0]), "kv[1]": Int(session.persistent["kv[1]"]!.ints()[0])]
    for (group, held) in session.groups {
        switch held {
        case .live(let maker, let state):
            for (port, b) in zip(session.bundle.functions[maker]!.states, group.bindings) {
                let t = try int(0)
                try state.read(port.name, into: t)
                out[b] = Int(t.ints()[0])
            }
        case .host(_, let values):
            for (b, t) in values { out[b] = Int(t.float(at: 0)) }
        }
    }
    return out
}

@Test func aStagedRunEndsAsTheProgramRunChunkByChunk() throws {
    var r = Stream(7), staged = 0
    for _ in 0..<1000 {
        let program = randomProgram(&r)
        let chunks = (0..<r.int(1..<5)).map { c in ["tokens": 100 + c, "position": 64 * c] }
        var reference = persistentStates
        let want = inOrder(program, chunks, &reference)
        for keep in [true, false] {
            let (runtime, loader) = mixingRuntime(program)
            var most = 0
            loader.onLoad = { [weak runtime] spec in
                guard let runtime else { return }
                let onDemand = runtime.host.loaded.keys.filter { runtime.bundle.functions[$0]?.load == .onDemand }.count
                most = max(most, onDemand + (spec.load == .onDemand ? 1 : 0))
            }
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
            #expect(most <= 1, "\(program.map(\.op))")
            if keep { staged += session.staged["p"]!.count > 1 ? 1 : 0 }
        }
    }
    #expect(staged > 200, "\(staged) of 1000 programs ran in more than one stage")
}

@Test func aFailedRunLeavesNoOnDemandFunctionBesideTheNext() throws {
    // A run that fails in its second function's stage leaves that function loaded; the next run releases it before it
    // loads its first, so no two on-demand functions are loaded at once.
    let program = [step(0, op: "predict", function: "pkg.f1", named: [("i0", "tokens")], out: [("o0", "h")]),
                   step(1, op: "predict", function: "pkg.f3", named: [("i0", "h")], out: [("o0", "h2")])]
    let (runtime, loader) = mixingRuntime(program)
    let session = try mixingSession(runtime)
    let chunks = try (0..<2).map { ["tokens": try int($0)] }
    loader.failing = ["pkg.f3"]
    #expect(throws: SolitonError.self) { _ = try session.run("p", chunks, keep: false) }
    #expect(loader.loads == ["pkg.f1", "pkg.f3"] && runtime.loaded == ["pkg.f3"])    // loaded, then its call failed
    var most = 0
    loader.onLoad = { [weak runtime] spec in
        guard let runtime else { return }
        let onDemand = runtime.host.loaded.keys.filter { runtime.bundle.functions[$0]?.load == .onDemand }.count
        most = max(most, onDemand + (spec.load == .onDemand ? 1 : 0))
    }
    _ = try session.run("p", chunks, keep: false)
    #expect(most == 1 && runtime.loaded.isEmpty)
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

@Test func aSessionHoldsOneEntryPointsFunctionsAtATimeAndReleasesTheirModels() throws {
    let scratch = try Scratch()
    let loader = FakeLoader()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: loader)
    let session = try runtime.session()
    var held: [Set<String>] = []
    loader.onLoad = { [weak runtime] _ in held.append(runtime?.loaded ?? []) }
    #expect(runtime.loaded.isEmpty)                          // nothing loads before a program runs
    try session.prefill(Array(1...9))                        // three chunks
    #expect(loader.loads == ["sb00.prefill_t16", "sb01.prefill_t16"])     // each once, however many chunks
    #expect(held.allSatisfy { $0.isEmpty } && runtime.loaded.isEmpty)
    for t in [3, 4, 5] as [Int32] { try session.decode(t) }
    let decode: Set = ["sb00.decode_t16", "sb01.decode_t16", "head_00.head"]
    #expect(runtime.loaded == decode && Set(loader.loads.dropFirst(2)) == decode && loader.loads.count == 5)
    try session.prefill([7])
    #expect(runtime.loaded.isEmpty)
    for key in decode { #expect(loader.alive(key) == 0, "\(key)'s model outlived its release") }
    try session.prepare()
    #expect(runtime.loaded == decode)
    #expect(session.position == 13 && session.stats.decodeSteps == 3 && session.stats.prefillTokens == 10)
}

@Test func statesCarryFromPrefillIntoDecodeAndDecodeReusesItsCallSites() throws {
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

@Test func theKVCapacityBoundsASessionBeforeAnyCall() throws {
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

@Test func aStateGroupBoundAgainDifferentlyIsRefused() throws {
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

@Test func aPrefillByDecodeStepsCountsItsTokensAsPrefilledAndGivesNoLogits() throws {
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

@Test func generationStopsAtAStopToken() throws {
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
