import CoreML
import CSoliton
import Foundation
@testable import SolitonRuntime
import Testing

// The speculative driver (ADR-042, ADR-048) on fake functions. The target is a recurrence whose greedy token after
// each row is an exact function of every token before it, kept in a state that only rows reaching it change, as a
// DeltaNet state is; so a rollback that left a rejected row in the states, or replayed the wrong rows, would change
// the stream. The drafter component is "perfect": from the target's hidden row at q (its state there) and the token
// at q + 1 it computes the target's own next token, so it drafts right only when the runtime hands it the right
// hidden rows, tokens and positions. The real Core ML path runs in tests/runtime/test_binding.py.

let vocab = 40

/// The recurrence: the state after `token`, starting from `s` (small enough to be exact in fp16).
func mix(_ s: Int, _ token: Int32) -> Int { (s * 31 + Int(token) + 1) % 2039 }

/// Plain greedy decoding of the recurrence: the `n` tokens after `prompt`.
func reference(_ prompt: [Int32], _ n: Int) -> [Int32] {
    var s = 0
    for t in prompt { s = mix(s, t) }
    var out: [Int32] = []
    while out.count < n {
        let next = Int32(s % vocab)
        out.append(next)
        s = mix(s, next)
    }
    return out
}

/// A fake function that computes each live row (below `lengths`, or every row) with `body`, and records the inputs
/// of every call.
final class RowFunction: LoadedFunction {
    typealias Body = (_ inputs: [String: Tensor], _ state: FakeState?, _ outputs: [String: Tensor], _ rows: Int) throws
        -> Void
    let spec: FunctionSpec
    let body: Body
    var calls: [[String: [Float]]] = []

    init(_ spec: FunctionSpec, _ body: @escaping Body) {
        self.spec = spec
        self.body = body
    }

    var outputs: [String: (DType, [Int])] {
        Dictionary(uniqueKeysWithValues: spec.outputs.map { ($0.name, ((try? DType(manifest: $0.dtype)) ?? .float16, $0.shape)) })
    }

    func makeState() throws -> FunctionState { FakeState() }

    func bind(inputs: [String: Tensor], outputs: [String: Tensor]) throws -> CallSite {
        for port in spec.inputs where inputs[port.name] == nil { throw SolitonError.runtime("\(port.name) is not bound") }
        return RowSite(self, inputs, outputs)
    }
}

final class RowSite: CallSite {
    let function: RowFunction
    let inputs: [String: Tensor]
    let outputs: [String: Tensor]

    init(_ function: RowFunction, _ inputs: [String: Tensor], _ outputs: [String: Tensor]) {
        self.function = function
        self.inputs = inputs
        self.outputs = outputs
    }

    func run(state: FunctionState?) throws {
        function.calls.append(inputs.mapValues { t in (0..<t.count).map { t.float(at: $0) } })
        let rows = inputs["lengths"].map { Int($0.ints()[0]) } ?? inputs["tokens"]!.count
        try function.body(inputs, state as? FakeState, outputs, rows)
    }
}

/// Loads RowFunctions from a table of bodies, recording each load.
final class RowLoader: FunctionLoader, @unchecked Sendable {
    private let lock = NSLock()
    let bodies: [String: RowFunction.Body]
    private var made: [String: RowFunction] = [:]
    private var log: [String] = []

    init(_ bodies: [String: RowFunction.Body]) { self.bodies = bodies }

    var loads: [String] { lock.withLock { log } }

    /// The function last made for `key`.
    func function(_ key: String) -> RowFunction? { lock.withLock { made[key] } }

    func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction {
        let f = RowFunction(spec, bodies[spec.key]!)
        lock.withLock {
            log.append(spec.key)
            made[spec.key] = f
        }
        return f
    }
}

/// The target's rows: the recurrence from the state, each row's greedy token, one-hot logits, and its hidden row (its
/// state, then its position); the state left at the last live row. A second state counts the tokens the states hold,
/// and every call must start at that position: a call at the wrong position, or on states a rollback left wrong,
/// fails here.
func targetBody(capacity: Int) -> RowFunction.Body {
    { inputs, state, outputs, rows in
        let tokens = inputs["tokens"]!, at = Int(inputs["position"]!.ints()[0])
        #expect(at + rows <= capacity, "a call past the KV capacity")
        var s = Int(state!.values["s"] ?? 0), n = Int(state!.values["n"] ?? 0)
        #expect(at == n, "a call at position \(at) on states that hold \(n) tokens")
        let width = tokens.count
        for i in 0..<rows {
            s = mix(s, tokens.ints()[i])
            outputs["next"]?.ints()[i] = Int32(s % vocab)
            if let l = outputs["logits"] { for v in 0..<vocab { l.floats()[i * vocab + v] = v == s % vocab ? 1 : 0 } }
            if let h = outputs["hidden_out"] {
                HostOps.store(h, i, Float(s))
                HostOps.store(h, width + i, Float(at + i))
            }
        }
        state!.values["s"] = Float(s)
        state!.values["n"] = Float(n + rows)
    }
}

/// The perfect drafter's rows: from the hidden row (a state) and the token, the target's next state and token, with its
/// own position in its hidden row. Each row checks the position its hidden row is at: a pair (extend, prefill) at
/// drafter position q takes the target's row at q, a draft step at q its own row at q − 1. With `wrongDrafts`, draft
/// steps predict another token than the target's, so that steps reject drafts and roll back.
func drafterBody(wrongDrafts: Bool = false) -> RowFunction.Body { { inputs, _, outputs, rows in
    let tokens = inputs["tokens"]!, h = inputs["hidden"]!, width = tokens.count
    let at = Int(inputs["position"]!.ints()[0]), draft = inputs["lengths"] == nil
    for i in 0..<rows {
        let source = Int(h.float(at: width + i))
        #expect(source == (draft ? at - 1 : at + i), "the drafter's row at \(at + i) read the hidden row at \(source)")
        let s = mix(Int(h.float(at: i)), tokens.ints()[i])
        let next = draft && wrongDrafts ? (s + 1) % vocab : s % vocab
        outputs["next"]?.ints()[i] = Int32(next)
        if let l = outputs["logits"] { for v in 0..<vocab { l.floats()[i * vocab + v] = v == next ? 1 : 0 } }
        if let o = outputs["hidden_out"] {
            HostOps.store(o, i, Float(s))
            HostOps.store(o, width + i, Float(at + i))
        }
    }
} }

func spec(_ key: String, load: FunctionSpec.Load = .eager, rows: Int, state: Bool, inputs: [String],
          head: Bool = true) -> FunctionSpec {
    let (package, name) = (String(key.split(separator: ".")[0]), String(key.split(separator: ".")[1]))
    var ins = [TensorPort(name: "tokens", shape: [rows], dtype: "int32")]
    for i in inputs {
        switch i {
        case "lengths": ins.append(TensorPort(name: "lengths", shape: [1], dtype: "int32"))
        case "position": ins.append(TensorPort(name: "position", shape: [], dtype: "int32"))
        default: ins.append(TensorPort(name: "hidden", shape: [1, 2, 1, rows], dtype: "fp16"))
        }
    }
    var outs = [TensorPort(name: "hidden_out", shape: [1, 2, 1, rows], dtype: "fp16")]
    if head {
        outs += [TensorPort(name: "next", shape: [rows], dtype: "int32"),
                 TensorPort(name: "logits", shape: [rows, vocab], dtype: "fp32")]
    }
    return FunctionSpec(key: key, package: "components/x/\(package).mlpackage", name: name, displayName: nil, load: load,
                        inputs: ins, outputs: outs,
                        states: state ? ["s", "n"].map { TensorPort(name: $0, shape: [1], dtype: "fp32") } : [],
                        plannedResidency: [:])
}

func program(_ function: String, rows: Int, inputs: [(String, String)], states: [String] = [], head: Bool = true)
    -> [Step] {
    var out = [("hidden_out", "h_out")]
    if head { out += [("next", "next_token"), ("logits", "logits")] }
    return [step(0, op: "predict", function: function, named: inputs, out: out, states: states,
                 attrs: ["shape": .array([.number("1"), .number("2"), .number("1"), .number("\(rows)")])])]
}

/// A fake bundle at KV capacity `capacity`: the target's verify (8 rows), prefill (4 rows, on demand) and decode
/// programs, and the drafter's extend (8), draft (1) and, with `drafterPrefill`, prefill (4) programs.
func speculativeRuntime(capacity: Int = 64, prefill: Bool = true, drafterPrefill: Bool = true,
                        residency: SpeculativeResidency = .verify, wrongDrafts: Bool = false) -> (Runtime, RowLoader) {
    let t = "_t\(capacity)"
    let kv = StateSpec(kind: "kv", layers: [0], shapePerLayer: [1, nil], dtype: "fp16", names: ["kv"],
                       buckets: [capacity], pattern: "readonly_io")
    let recurrent = StateSpec(kind: "recurrent", layers: [0], shapePerLayer: [1], dtype: "fp32", names: ["s"],
                              buckets: [], pattern: nil)
    let count = StateSpec(kind: "conv", layers: [0], shapePerLayer: [1], dtype: "fp32", names: ["n"], buckets: [],
                          pattern: nil)
    let rows = ["verify": 8, "prefill": 4, "decode": 1]
    var functions: [String: FunctionSpec] = [:], programs: [String: [Step]] = [:], bodies: [String: RowFunction.Body] = [:]
    for (entry, s) in rows where entry != "prefill" || prefill {
        let key = "sb00.\(entry)\(t)"
        let inputs = entry == "decode" ? ["position"] : ["lengths", "position"]
        functions[key] = spec(key, load: entry == "prefill" ? .onDemand : .eager, rows: s, state: true, inputs: inputs,
                              head: entry != "prefill")
        programs["\(entry)\(t)"] = program(key, rows: s, inputs: inputs.map { ($0, $0) } + [("tokens", "tokens")],
                                           states: ["s[0]", "n[0]"], head: entry != "prefill")
        bodies[key] = targetBody(capacity: capacity)
    }
    var draftFunctions: [String: FunctionSpec] = [:], draftPrograms: [String: [Step]] = [:]
    for (entry, s) in ["extend": 8, "draft": 1, "prefill": 4] where entry != "prefill" || drafterPrefill {
        let key = "mtp_sb00.\(entry)\(t)"
        let inputs = entry == "draft" ? ["position", "hidden"] : ["lengths", "position", "hidden"]
        draftFunctions[key] = spec(key, load: entry == "prefill" ? .onDemand : .eager, rows: s, state: false,
                                   inputs: inputs, head: entry != "prefill")
        draftPrograms["\(entry)\(t)"] = program(key, rows: s, inputs: inputs.map { ($0, $0 == "hidden" ? "h" : $0) }
                                                + [("tokens", "tokens")], head: entry != "prefill")
        bodies[key] = drafterBody(wrongDrafts: wrongDrafts)
    }
    let url = URL(fileURLWithPath: "/nonexistent")
    let target = BundleManifest(url: url, component: "text", states: [kv, recurrent, count], functions: functions,
                                programs: programs, drafter: "mtp")
    let loader = RowLoader(bodies)
    let runtime = Runtime(bundle: target, loader: loader, residency: residency)
    runtime.drafterManifest = BundleManifest(url: url, component: "mtp", states: [kv], functions: draftFunctions,
                                             programs: draftPrograms, kind: "draft")
    return (runtime, loader)
}

/// A fake bundle at KV capacity `capacity` whose drafter reads the target's KV cache and holds none: a target with a KV
/// cache and no other state, whose column q holds the recurrence's state after the token at q, so that a call that
/// read a rejected row's column, or that began past the last row, would change the stream; and a drafter whose programs,
/// at the position of the target's last row, check that the cache's column there and the hidden row handed over are both
/// that row's, then compute the target's next state and token, or, with `wrongDrafts`, another token from the second
/// draft on.
func cacheDraftingRuntime(capacity: Int = 64, wrongDrafts: Bool = false, owner: String = "text") -> (Runtime, RowLoader) {
    let t = "_t\(capacity)", kvPort = TensorPort(name: "kv", shape: [1, capacity], dtype: "fp16")
    var kv = StateSpec(kind: "kv", layers: [0], shapePerLayer: [1, nil], dtype: "fp16", names: ["kv"],
                       buckets: [capacity], pattern: "readonly_io")
    var functions: [String: FunctionSpec] = [:], programs: [String: [Step]] = [:], bodies: [String: RowFunction.Body] = [:]
    func add(_ key: String, _ entry: String, rows: Int, _ inputs: [String], _ body: @escaping RowFunction.Body, new: Bool)
        -> (FunctionSpec, [Step]) {
        let plain = spec(key, load: .eager, rows: rows, state: false, inputs: inputs)
        let f = FunctionSpec(key: key, package: plain.package, name: plain.name, displayName: nil, load: .eager,
                             inputs: plain.inputs + [kvPort],
                             outputs: plain.outputs + (new ? [TensorPort(name: "new", shape: [1, rows], dtype: "fp16")] : []),
                             states: [], plannedResidency: [:])
        let named = inputs.map { ($0, $0 == "hidden" ? "h" : $0) } + [("tokens", "tokens"), ("kv", "kv[0]")]
        let out = [("hidden_out", "h_out"), ("next", "next_token"), ("logits", "logits")] + (new ? [("new", "new")] : [])
        var steps = [step(0, op: "predict", function: key, named: named, out: out, states: [],
                          attrs: ["shape": .array([.number("1"), .number("2"), .number("1"), .number("\(rows)")])])]
        if new {
            steps.append(Step(index: 1, op: "host.kv_store", function: nil, namedInputs: [], namedOutputs: [],
                              inputs: ["kv[0]", "new", "position"] + (inputs.contains("lengths") ? ["lengths"] : []),
                              outputs: [], namesOutputs: false, states: [], attrs: [:], pattern: "readonly_io",
                              repeatCount: 1))
        }
        bodies[key] = body
        return (f, steps)
    }
    for (entry, s) in ["verify": 8, "prefill": 4, "decode": 1] {
        let inputs = entry == "decode" ? ["position"] : ["lengths", "position"]
        (functions["sb00.\(entry)\(t)"], programs["\(entry)\(t)"]) = add("sb00.\(entry)\(t)", entry, rows: s, inputs, {
            inputs, _, outputs, rows in
            let at = Int(inputs["position"]!.ints()[0]), tokens = inputs["tokens"]!, width = tokens.count
            var s = at == 0 ? 0 : Int(inputs["kv"]!.float(at: at - 1))
            for i in 0..<rows {
                s = mix(s, tokens.ints()[i])
                outputs["next"]!.ints()[i] = Int32(s % vocab)
                for v in 0..<vocab { outputs["logits"]!.floats()[i * vocab + v] = v == s % vocab ? 1 : 0 }
                HostOps.store(outputs["new"]!, i, Float(s))
                HostOps.store(outputs["hidden_out"]!, i, Float(s))
                HostOps.store(outputs["hidden_out"]!, width + i, Float(at + i))
            }
        }, new: true)
    }
    var draftFunctions: [String: FunctionSpec] = [:], draftPrograms: [String: [Step]] = [:]
    for entry in ["extend", "draft"] {
        let key = "drafter_sb00.\(entry)\(t)"
        (draftFunctions[key], draftPrograms["\(entry)\(t)"]) = add(key, entry, rows: 1, ["position", "hidden"], {
            inputs, _, outputs, _ in
            let at = Int(inputs["position"]!.ints()[0]), h = inputs["hidden"]!, s = Int(h.float(at: 0))
            if entry == "extend" {
                #expect(Int(h.float(at: 1)) == at && Int(inputs["kv"]!.float(at: at)) == s, "not the row at \(at)")
            } else {
                #expect(Int(h.float(at: 1)) < 0, "a draft from a row that is not the drafter's")
            }
            let next = mix(s, inputs["tokens"]!.ints()[0]), token = next % vocab
            outputs["next"]!.ints()[0] = Int32(entry == "draft" && wrongDrafts ? (token + 1) % vocab : token)
            HostOps.store(outputs["hidden_out"]!, 0, Float(next))
            HostOps.store(outputs["hidden_out"]!, 1, Float(-1))
        }, new: false)
    }
    let url = URL(fileURLWithPath: "/nonexistent"), loader = RowLoader(bodies)
    let runtime = Runtime(bundle: BundleManifest(url: url, component: "text", states: [kv], functions: functions,
                                                 programs: programs, drafter: "drafter"), loader: loader)
    kv.owner = owner
    runtime.drafterManifest = BundleManifest(url: url, component: "drafter", states: [kv], functions: draftFunctions,
                                             programs: draftPrograms, kind: "draft")
    return (runtime, loader)
}

/// A caller's drafter for the tests: the reference's continuation, right with probability `right` for each draft.
struct ScriptedDrafts {
    var stream: Stream
    let right: Double

    mutating func drafts(_ prompt: [Int32], emitted: [Int32], depth: Int) -> [Int32] {
        let want = reference(prompt, emitted.count + depth)
        return (0..<depth).map { j in
            let t = want[emitted.count + j]
            return stream.uniform() < right ? t : Int32((Int(t) + 1 + stream.int(0..<(vocab - 1))) % vocab)
        }
    }
}

/// `prompt` prefilled but its last token and `n` tokens generated by `speculation`, the caller's drafts from
/// `drafts` (nil: the bundle's drafter), no step emitting past them, checking the rollback's invariants after each
/// step and that the bundle's drafter drafts nothing beside the prompt's last token (ADR-047).
func speculate(_ speculation: Speculation, _ prompt: [Int32], _ n: Int, _ drafts: ((_ emitted: [Int32]) -> [Int32])?)
    throws -> [Int32] {
    let base = speculation.session.position
    try speculation.prefill(Array(prompt.dropLast()))
    var token = prompt.last!, out: [Int32] = []
    while out.count < n {
        let drafted = speculation.session.stats.draftedTokens
        let emitted = try speculation.step(token, drafts: drafts?(out), limit: n - out.count)
        if out.isEmpty && drafts == nil {
            #expect(emitted.count == 1 && speculation.session.stats.draftedTokens == drafted)
        }
        #expect(!emitted.isEmpty && emitted.count <= min(speculation.depth + 1, n - out.count))
        #expect(speculation.replay.count <= 7)
        #expect(speculation.session.position == base + prompt.count - 1 + out.count + emitted.count)
        out += emitted
        token = emitted.last!
    }
    return Array(out.prefix(n))
}

@Test(arguments: [0.0, 0.5, 0.8, 1.0])
func theStreamIsPlainGreedyDecodingWhateverTheCallersDraftsAre(_ right: Double) throws {
    // Under every depth and any mix of right and wrong drafts the stream is the target's own greedy stream: a
    // rejected row never stays in the states, and every replayed row is one the stream accepted.
    var r = Stream(UInt64(right * 100) + 1)
    for _ in 0..<60 {
        let (runtime, _) = speculativeRuntime(prefill: r.uniform() < 0.7)
        let depth = r.int(1..<8)
        let speculation = try Speculation(session: try runtime.session(), drafter: .caller, depth: depth)
        let prompt = (0..<r.int(1..<20)).map { _ in Int32(r.int(0..<vocab)) }
        let n = r.int(1..<30)
        var drafter = ScriptedDrafts(stream: Stream(UInt64(r.int(0..<1000))), right: right)
        let got = try speculate(speculation, prompt, n) { drafter.drafts(prompt, emitted: $0, depth: depth) }
        #expect(got == reference(prompt, n), "depth \(depth), prompt \(prompt)")
        let st = speculation.session.stats
        if right == 1 { #expect(st.acceptedTokens == st.draftedTokens && st.restores == 0) }
        if right == 0 { #expect(st.acceptedTokens == 0) }
        #expect(st.emittedTokens == st.acceptedTokens + st.speculativeSteps)
    }
}

@Test func aDrafterThatAlwaysMissesReplaysUpToSevenRowsThenStepsClean() throws {
    // Each step emits one token, the prompt's last token's too: the rows to replay grow by one a step until they fill
    // the verify call beside the token (no draft fits), and that step leaves the states clean.
    let (runtime, _) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .caller, depth: 3)
    let prompt: [Int32] = [3, 1, 4, 1, 5]
    try speculation.prefill(Array(prompt.dropLast()))
    var token = prompt.last!, out: [Int32] = [], replays: [Int] = []
    for _ in 0..<12 {
        let want = reference(prompt, out.count + 3)
        let drafts = (0..<3).map { Int32((Int(want[out.count + $0]) + 1) % vocab) }
        let emitted = try speculation.step(token, drafts: drafts)
        #expect(emitted.count == 1)
        replays.append(speculation.replay.count)
        out += emitted
        token = emitted.last!
    }
    #expect(out == reference(prompt, 12))
    #expect(replays == [1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4], "\(replays)")
    let st = speculation.session.stats
    #expect(st.acceptedTokens == 0 && st.snapshots == 2 && st.restores == 10 && st.replayedRows == 28 + 6)
}

@Test(arguments: [true, false])
func theBundlesDrafterIsHandedEachRowsHiddenRowAndTheTokenAfterIt(_ drafterPrefill: Bool) throws {
    // The perfect drafter drafts right only when each pair it runs is the target's hidden row at q and the token at
    // q + 1, at drafter position q: every draft is then accepted, from a prompt's rows (through its prefill program
    // or extend calls) and from each step's.
    for (length, n) in [(1, 9), (2, 7), (9, 30), (23, 25)] {
        let (runtime, loader) = speculativeRuntime(drafterPrefill: drafterPrefill)
        let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
        let prompt = (0..<length).map { Int32(($0 * 7 + 3) % vocab) }
        #expect(try speculate(speculation, prompt, n, nil) == reference(prompt, n))
        let st = speculation.session.stats
        #expect(st.draftedTokens > 0 && st.acceptedTokens == st.draftedTokens, "\(st)")
        #expect(st.restores == 0 && st.replayedRows == 0)
        if drafterPrefill && length >= 10, let calls = loader.function("mtp_sb00.prefill_t64")?.calls {
            // the prompt's complete pairs, 4 a call from position 0: hidden row q (its state) and token q + 1
            var s = 0, states: [Int] = []
            for t in prompt { s = mix(s, t); states.append(s) }
            let pairs = calls.flatMap { c in (0..<Int(c["lengths"]![0])).map { (Int(c["hidden"]![$0]), Int32(c["tokens"]![$0])) } }
            #expect(pairs.map(\.0) == Array(states.prefix(pairs.count)))
            #expect(pairs.map(\.1) == Array(prompt[1...pairs.count]))
        }
    }
}

@Test(arguments: [true, false])
func aDrafterThatReadsTheTargetsCachesDraftsFromItsLastRow(_ wrongDrafts: Bool) throws {
    // Four drafts a step unless the caller says, each call at the position of the target's last row; no prompt row's
    // hidden row is computed for it, and nothing is put back or replayed after a rejected draft, as the KV caches are
    // all the state there is.
    for (length, n) in [(1, 9), (2, 7), (9, 30), (23, 40)] {
        let (runtime, loader) = cacheDraftingRuntime(wrongDrafts: wrongDrafts)
        let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
        #expect(speculation.depth == 4 && speculation.drafter is CacheDrafter)
        for round in 0..<2 {                             // the caches are the target's to clear at a reset
            let prompt = (0..<length).map { Int32(($0 * 7 + 3 + round) % vocab) }
            #expect(try speculate(speculation, prompt, n, nil) == reference(prompt, n))
            let st = speculation.session.stats
            #expect(st.draftedTokens > 0 && st.snapshots == 0 && st.restores == 0 && st.replayedRows == 0)
            #expect(wrongDrafts ? st.acceptedTokens < st.draftedTokens : st.acceptedTokens == st.draftedTokens)
            try speculation.reset()
        }
        let calls = try #require(loader.function("drafter_sb00.extend_t64")).calls
        #expect(!calls.isEmpty && Set(calls.map { $0["kv"]!.count }) == [64])
    }
}

@Test func aDrafterThatReadsAnothersCachesRunsBesideASessionOfTheirOwner() throws {
    let (runtime, _) = cacheDraftingRuntime()
    #expect(throws: SolitonError.self) { try runtime.drafter().session() }
    let target = try runtime.session(), beside = try runtime.drafter().session(capacity: 64, lender: target)
    #expect(try beside.value("kv[0]", [:]) === target.value("kv[0]", [:]) && beside.persistent.isEmpty)
    #expect(throws: SolitonError.self) {
        try Speculation(session: cacheDraftingRuntime(owner: "audio").0.session(), drafter: .bundle)
    }
}

@Test func theBundlesDrafterDraftsNothingBesideAPromptsLastTokenAndTheNextStepDraftsFromItsRow() throws {
    // ADR-047: with the bundle's drafter a prompt's last token goes through verify with one live row, no draft beside it;
    // the next step's extend takes the prompt's pairs and the pair of the last token's row and the token after it.
    let (runtime, loader) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle, depth: 3)
    let prompt: [Int32] = [5, 9, 2, 7]
    try speculation.prefill(Array(prompt.dropLast()))
    let first = try speculation.step(prompt.last!, limit: 8)
    #expect(first == reference(prompt, 1))
    let verify = loader.function("sb00.verify_t64")!.calls.last!
    #expect(verify["lengths"] == [1] && verify["position"] == [3])
    #expect(loader.function("mtp_sb00.extend_t64") == nil && speculation.session.stats.draftedTokens == 0)
    let second = try speculation.step(first[0])
    #expect(second == Array(reference(prompt, 5)[1...]))       // three drafts accepted, and the token after them
    let extend = loader.function("mtp_sb00.extend_t64")!.calls.last!
    #expect(extend["lengths"] == [4] && extend["position"] == [0])
    #expect(Array(extend["tokens"]![0..<4]) == [9, 2, 7, Float(first[0])])
}

@Test func aPromptOfOneTokenNeedsNoPrefillAndTheNextStepDraftsFromItsRow() throws {
    // A session's first step with no prefill: the token alone through verify; the drafter, which has no pair before
    // it, drafts the next step from the pair of that row and the token after it alone.
    let (runtime, loader) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
    let first = try speculation.step(11)
    #expect(first == reference([11], 1))
    #expect(speculation.session.stats.draftedTokens == 0)
    let second = try speculation.step(first[0])
    #expect(second == Array(reference([11], 5)[1...]))
    let extend = loader.function("mtp_sb00.extend_t64")!.calls.last!
    #expect(extend["lengths"] == [1] && extend["position"] == [0] && extend["tokens"]![0] == Float(first[0]))
}

@Test func theCallersDraftsAreVerifiedBesideAPromptsLastTokenWhateverBeganThePrompt() throws {
    // Every prompt's first step verifies the caller's drafts in the last token's own call: after a prefill, after an
    // empty prefill in a later turn, and after a reset with no prefill (a prompt of one token). A draft it rejects is
    // rolled back to the prompt's end, and with none given the token goes alone.
    let (runtime, loader) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .caller, depth: 3)
    func twoSteps(_ context: [Int32], at position: Int) throws -> [Int32] {
        let want = reference(context, 7), before = speculation.session.stats
        let wrong = Int32((Int(want[1]) + 1) % vocab)
        #expect(try speculation.step(context.last!, drafts: [want[0], wrong, want[2]]) == Array(want[0..<2]))
        let verify = loader.function("sb00.verify_t64")!.calls.last!
        #expect(verify["lengths"] == [4] && verify["position"] == [Float(position)])
        #expect(speculation.replay == [context.last!, want[0]] && speculation.session.position == position + 2)
        #expect(try speculation.step(want[1], drafts: Array(want[2..<5])) == Array(want[2..<6]))
        let after = speculation.session.stats
        #expect(after.draftedTokens == before.draftedTokens + 6 && after.acceptedTokens == before.acceptedTokens + 4)
        #expect(after.restores == before.restores + 1 && after.replayedRows == before.replayedRows + 2)
        return Array(want[0..<6])
    }
    let prompt: [Int32] = [3, 1, 4]
    try speculation.prefill(Array(prompt.dropLast()))
    let conversation = prompt + (try twoSteps(prompt, at: 2))
    try speculation.prefill([])                           // a turn of one token: the last one emitted
    _ = try twoSteps(conversation, at: 8)
    try speculation.reset()
    _ = try twoSteps([11], at: 0)
    try speculation.reset()
    #expect(try speculation.step(11) == reference([11], 1))
    #expect(loader.function("sb00.verify_t64")!.calls.last!["lengths"] == [1])
}

@Test func withDecodeResidentTheCallersDraftsTakeAPromptsLastTokenThroughVerify() throws {
    // Decode takes the last token only when the step has no draft to verify: none given, or none its limit or the KV
    // capacity allows. A stop token among the drafts ends the first step as it ends any other.
    let prompt: [Int32] = [5, 9, 2, 7], want = reference(prompt, 5)
    func first(_ drafts: [Int32]?, limit: Int = .max, stop: Set<Int32> = []) throws -> (out: [Int32], decodes: Int, verifies: Int) {
        let (runtime, loader) = speculativeRuntime(residency: .verifyAndDecode)
        let speculation = try Speculation(session: try runtime.session(), drafter: .caller, depth: 3)
        speculation.stop = stop
        try speculation.prefill(Array(prompt.dropLast()))
        let out = try speculation.step(prompt.last!, drafts: drafts, limit: limit)
        #expect(speculation.session.position == prompt.count - 1 + out.count)
        return (out, loader.function("sb00.decode_t64")?.calls.count ?? 0, loader.function("sb00.verify_t64")?.calls.count ?? 0)
    }
    for (drafts, limit) in [(nil, Int.max), ([], Int.max), (Array(want[0..<3]), 1)] as [([Int32]?, Int)] {
        let r = try first(drafts, limit: limit)
        #expect(r.out == [want[0]] && r.decodes == 1 && r.verifies == 0, "\(r)")
    }
    let beside = try first(Array(want[0..<3]))
    #expect(beside.out == Array(want[0..<4]) && beside.decodes == 0 && beside.verifies == 1, "\(beside)")
    let stopped = try first(Array(want[0..<3]), stop: [want[0]])
    #expect(stopped.out == [want[0]] && stopped.decodes == 0 && stopped.verifies == 1, "\(stopped)")
}

@Test func nearTheKVCapacityAStepVerifiesOnlyTheDraftsThatFit() throws {
    // At capacity 64 a prompt of 50 tokens leaves room for 15 tokens, as plain decoding: no call writes past the
    // capacity (the fake target checks), and the step after them is refused before any call.
    let (runtime, loader) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle, depth: 7)
    let prompt = (0..<50).map { Int32(($0 * 3 + 1) % vocab) }
    #expect(try speculate(speculation, prompt, 15, nil) == reference(prompt, 15))
    #expect(speculation.session.position == 64)
    let calls = loader.function("sb00.verify_t64")!.calls.count
    #expect(throws: SolitonError.self) { _ = try speculation.step(1) }
    #expect(loader.function("sb00.verify_t64")!.calls.count == calls)
}

@Test func aPrefillAfterStepsReplaysTheRowsFirst() throws {
    // A second turn: the rows a step left to replay go into the states by a call of their own before the prefill,
    // so the stream continues as plain decoding of the whole conversation.
    let (runtime, _) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .caller, depth: 3)
    let turn1: [Int32] = [1, 2, 3]
    let want = reference(turn1, 4)
    try speculation.prefill(Array(turn1.dropLast()))
    let first = try speculation.step(3)
    let out = first + (try speculation.step(want[0], drafts: [want[1], Int32((Int(want[2]) + 1) % vocab), 0]))
    #expect(out == Array(want[0..<3]) && speculation.replay == [want[0], want[1]] && speculation.session.position == 5)
    let turn2: [Int32] = [9, 8, 7]
    let next = try speculate(speculation, [out.last!] + turn2, 6) { _ in [] }
    #expect(next == reference(turn1 + out + turn2, 6))
    #expect(speculation.replay.isEmpty && speculation.session.stats.restores == 1)
}

@Test func aResetSessionRepeatsItsStream() throws {
    let (runtime, _) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
    let prompt: [Int32] = [4, 4, 2, 9, 1, 30, 7, 7, 3, 12, 5]
    let first = try speculate(speculation, prompt, 20, nil)
    try speculation.reset()
    #expect(speculation.session.position == 0 && speculation.replay.isEmpty)
    #expect(try speculate(speculation, prompt, 20, nil) == first)
}

@Test func theResidentSetStaysLoadedBetweenStepsAndAPrefillReleasesIt() throws {
    let (runtime, loader) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
    let drafter = try runtime.drafter()
    try speculation.prepare()
    #expect(runtime.loaded == ["sb00.verify_t64", "mtp_sb00.extend_t64", "mtp_sb00.draft_t64"])
    #expect(drafter.loaded == ["mtp_sb00.extend_t64", "mtp_sb00.draft_t64"])
    let prompt = (0..<12).map { Int32($0 + 1) }
    _ = try speculate(speculation, prompt, 10, nil)
    #expect(runtime.loaded == ["sb00.verify_t64", "mtp_sb00.extend_t64", "mtp_sb00.draft_t64"])
    #expect(drafter.loaded == ["mtp_sb00.extend_t64", "mtp_sb00.draft_t64"])
    #expect(loader.loads.filter { $0 == "sb00.verify_t64" }.count == 2)            // prepared, then after the prefill
    #expect(loader.loads.filter { $0 == "sb00.prefill_t64" }.count == 1)           // on demand, once a prompt
    #expect(loader.loads.filter { $0 == "mtp_sb00.extend_t64" }.count == 2)
}

@Test func withTheDecodeProgramResidentAPromptsLastTokenGoesThroughDecode() throws {
    let (runtime, loader) = speculativeRuntime(residency: .verifyAndDecode)
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
    let prompt: [Int32] = [8, 6, 4, 2, 13]
    try speculation.prefill(Array(prompt.dropLast()))
    #expect(try speculation.step(prompt.last!) == reference(prompt, 1))
    #expect(loader.function("sb00.decode_t64")!.calls.count == 1 && loader.function("sb00.verify_t64") == nil)
    var out = reference(prompt, 1)
    while out.count < 12 { out += try speculation.step(out.last!) }
    #expect(Array(out.prefix(12)) == reference(prompt, 12))
    #expect(loader.function("sb00.decode_t64")!.calls.count == 1)
    #expect(runtime.loaded == ["sb00.verify_t64", "sb00.decode_t64", "mtp_sb00.extend_t64", "mtp_sb00.draft_t64"])
    #expect(speculation.session.stats.acceptedTokens == speculation.session.stats.draftedTokens)
}

@Test func aSpeculativeSessionIsRefusedWhatItCannotRun() throws {
    let (runtime, _) = speculativeRuntime()
    #expect(throws: SolitonError.invalid("the speculative driver runs greedy sessions only (ADR-042); a sampling "
                                         + "session decodes with the autoregressive driver")) {
        _ = try Speculation(session: try runtime.session(sampling: SamplingParams(temperature: 0.7)),
                            drafter: .caller)
    }
    #expect(throws: SolitonError.self) {
        _ = try Speculation(session: try runtime.session(prefill: .decodeSteps), drafter: .caller)
    }
    for depth in [-1, 8] {
        #expect(throws: SolitonError.self) { _ = try Speculation(session: try runtime.session(), drafter: .caller,
                                                                 depth: depth) }
    }
    #expect(try Speculation(session: try runtime.session(), drafter: .caller).depth == 3)
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
    #expect(throws: SolitonError.self) { _ = try speculation.step(1, drafts: [2]) }      // the bundle's drafter drafts
    let bare = BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "text",
                              states: runtime.bundle.states, functions: runtime.bundle.functions,
                              programs: runtime.bundle.programs.filter { !$0.key.hasPrefix("verify") })
    #expect(throws: SolitonError.self) {
        _ = try Speculation(session: try Runtime(bundle: bare, loader: FakeLoader()).session(), drafter: .caller)
    }
    let undrafted = BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "text",
                                   states: runtime.bundle.states, functions: runtime.bundle.functions,
                                   programs: runtime.bundle.programs)
    #expect(throws: SolitonError.invalid("component text has no drafter: no speculative pipeline of the bundle names "
                                         + "one")) {
        _ = try Speculation(session: try Runtime(bundle: undrafted, loader: FakeLoader()).session(), drafter: .bundle)
    }
    let (colliding, _) = speculativeRuntime()             // a drafter whose function keys are the target's
    colliding.drafterManifest = BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "mtp",
                                               states: runtime.bundle.states, functions: runtime.bundle.functions,
                                               programs: [:], kind: "draft")
    #expect(throws: SolitonError.self) { _ = try Speculation(session: try colliding.session(), drafter: .bundle) }
}

@Test(arguments: [(true, true), (true, false), (false, true), (false, false)])
func theBundlesDrafterIsHandedTheRightRowsThroughRollbacks(_ prefill: Bool, _ drafterPrefill: Bool) throws {
    // Its draft steps predict wrongly, so steps accept the first draft and reject the next: every later step replays
    // rows, and the drafter is handed the rows a step accepted after them, which the fake checks by position. Over
    // multi-turn conversations and every depth the stream is the target's own.
    for depth in 1...7 {
        let (runtime, _) = speculativeRuntime(prefill: prefill, drafterPrefill: drafterPrefill, wrongDrafts: true)
        let speculation = try Speculation(session: try runtime.session(), drafter: .bundle, depth: depth)
        var conversation: [Int32] = [], position = 0
        for (turn, length) in [(0, 12), (1, 3), (2, 1)] {
            let prompt = (0..<length).map { Int32((turn * 13 + $0 * 7 + 1) % vocab) }
            let out = try speculate(speculation, (conversation.last.map { [$0] } ?? []) + prompt, 9, nil)
            conversation += prompt + out
            #expect(Array(conversation.suffix(out.count)) == out)
            #expect(out == reference(Array(conversation.dropLast(out.count)), out.count), "depth \(depth)")
            position = speculation.session.position
        }
        let st = speculation.session.stats
        #expect(position > 0 && st.acceptedTokens > 0 && (depth == 1 || st.restores > 0), "\(st)")
    }
}

@Test func aSessionThatDoesNotSpeculateReleasesTheDraftersFunctions() throws {
    // A run, or soliton_prepare, of an autoregressive session on the same bundle releases the drafter's functions, as
    // it releases the verify set; the speculative session loads both again at its next step.
    let (runtime, _) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle)
    _ = try speculate(speculation, [1, 2, 3, 4, 5], 6, nil)
    #expect(runtime.loaded == ["sb00.verify_t64", "mtp_sb00.extend_t64", "mtp_sb00.draft_t64"])
    let plain = try runtime.session()
    try plain.prepare()
    #expect(runtime.loaded == ["sb00.decode_t64"])
    _ = try speculation.step(9)
    #expect(runtime.loaded == ["sb00.verify_t64", "mtp_sb00.extend_t64", "mtp_sb00.draft_t64"])
    _ = try plain.decode(3)
    #expect(runtime.loaded == ["sb00.decode_t64"] && runtime.resident == ["sb00.decode_t64"])
}

@Test func aStepEmitsNoMoreThanItsLimitAndAPrefillRefusedChangesNothing() throws {
    let (runtime, _) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .caller, depth: 3)
    let prompt: [Int32] = [6, 5, 4]
    let want = reference(prompt, 6)
    try speculation.prefill(Array(prompt.dropLast()))
    #expect(try speculation.step(4, drafts: Array(want[0..<3]), limit: 1) == [want[0]])    // no draft fits: alone
    #expect(try speculation.step(want[0], drafts: Array(want[1..<4]), limit: 2) == Array(want[1..<3]))
    #expect(speculation.session.stats.draftedTokens == 1)
    #expect(throws: SolitonError.self) { _ = try speculation.step(want[2], drafts: [want[3]], limit: 0) }
    #expect(try speculation.step(want[2], drafts: [want[3], 0]) == [want[3], want[4]])   // the second draft rejected
    let stats = speculation.session.stats, replay = speculation.replay, position = speculation.session.position
    #expect(!replay.isEmpty && position == 7)
    #expect(throws: SolitonError.capacity("the KV cache holds 64 positions; 60 more at position 7 would overflow it")) {
        try speculation.prefill([Int32](repeating: 1, count: 60))
    }
    #expect(speculation.replay == replay && speculation.session.position == position)
    #expect(speculation.session.stats == stats)                             // nothing replayed, restored or run
    let more = reference(prompt, 9)                                       // and the next step drafts as before
    #expect(try speculation.step(want[4], drafts: [more[5], more[6], Int32((Int(more[7]) + 1) % vocab)])
            == Array(more[5...7]))
    #expect(speculation.session.stats.draftedTokens == stats.draftedTokens + 3)
    #expect(try speculation.generate([more[7], 7, 8], maxTokens: 5) == reference(prompt + Array(more[0..<8]) + [7, 8], 5))
}

@Test func aSnapshotPutsBackTheStatesButNotTheKVCaches() throws {
    // States live in an MLState, held on the host after a release, or not made yet: each goes back as it was, and a
    // group made after the snapshot starts from zero again. The KV caches are left as they are.
    let (runtime, _) = speculativeRuntime()
    let session = try runtime.session()
    let live = Session.Group(package: "sb00", bindings: ["s[0]"])
    let state = FakeState()
    state.values["s"] = 5
    session.groups[live] = .live(maker: "sb00.verify_t64", state: state)
    let kv = try session.value("kv[0]", [:])
    kv.halves()[0] = 3
    let snapshot = StateSnapshot()
    session.position = 9
    try session.snapshot(into: snapshot)
    #expect(snapshot.position == 9 && snapshot.values.keys.sorted() == ["s[0]"])
    state.values["s"] = 6
    kv.halves()[0] = 4
    session.position = 12
    try session.restore(snapshot)
    #expect(state.values["s"] == 5 && kv.halves()[0] == 4 && session.position == 9)
    session.groups[live] = .host(maker: "sb00.verify_t64", values: ["s[0]": try Tensor(.float32, [1])])
    try session.restore(snapshot)
    guard case .host(_, let values)? = session.groups[live] else { Issue.record("not held on the host"); return }
    #expect(values["s[0]"]!.floats()[0] == 5)
    try session.snapshot(into: StateSnapshot())
    let empty = StateSnapshot()
    session.groups = [:]
    try session.snapshot(into: empty)
    session.groups[live] = .live(maker: "sb00.verify_t64", state: state)
    try session.restore(empty)
    #expect(session.groups[live] == nil)
    // a state a function takes as an input, held on the host: put back; one made after the snapshot, zeroed
    let held = try runtime.session()
    let n = try held.value("n[0]", [:])
    n.floats()[0] = 7
    let taken = StateSnapshot()
    try held.snapshot(into: taken)
    n.floats()[0] = 9
    try held.restore(taken)
    #expect(n.floats()[0] == 7 && taken.values.keys.sorted() == ["n[0]"])
    let later = try runtime.session()
    try later.snapshot(into: taken)
    let made = try later.value("n[0]", [:])
    made.floats()[0] = 4
    try later.restore(taken)
    #expect(made.floats()[0] == 0)
}

@Test func runsOfAPaddedLayoutCopyAsWalkingItDoes() throws {
    // A layout whose rows are padded copies by one memcpy a row, a contiguous one by one, and the rest by `walk`.
    let contiguous = StridedCopy.runs([2, 3], [3, 1])!
    #expect(contiguous.count == 1 && contiguous[0] == (0, 0, 6))
    let padded = StridedCopy.runs([2, 2, 3], [16, 4, 1])!
    #expect(padded.map(\.0) == [0, 3, 6, 9] && padded.map(\.1) == [0, 4, 16, 20] && padded.allSatisfy { $0.2 == 3 })
    #expect(StridedCopy.runs([2, 3], [1, 2]) == nil)
    let array = try MLMultiArray(shape: [2, 3], dataType: .float16, strides: [8, 1])
    let t = try Tensor(.float16, [2, 3])
    for i in 0..<6 { t.halves()[i] = Float16(i + 1) }
    try StridedCopy.copy(t, into: array)
    let back = try Tensor(.float16, [2, 3])
    try StridedCopy.copy(array, into: back)
    #expect(Array(back.halves()) == Array(t.halves()))
}

/// A prompt and a stop token that plain decoding emits third after it and nowhere else in its first five tokens: the
/// step after the prompt's last token's takes it as its second draft, with a right draft after it.
func stopCase() -> (prompt: [Int32], stop: Int32, want: [Int32]) {
    for last in Int32(0)..<Int32(vocab) {
        let prompt: [Int32] = [5, 9, 2, last]
        let want = reference(prompt, 8)
        if !want[0..<2].contains(want[2]) && !want[3...4].contains(want[2]) { return (prompt, want[2], want) }
    }
    fatalError("no prompt whose third token is a stop token inside a step")
}

@Test func aStopTokenEndsItsStepAndTheStatesHoldNothingPastIt() throws {
    // A turn stops at a token its step accepted as a draft, with right drafts after it. The states must then hold
    // what plain decode's hold, the tokens before the stop token, so that the next turn is plain decode of the
    // conversation: the drafts after the stop token are rolled back as rejected ones are.
    let (prompt, stop, want) = stopCase()
    let turn: [Int32] = [9, 8, 7]
    let plain = try speculativeRuntime().0.session()
    let first = try plain.generate(prompt, maxTokens: 8, stop: [stop]).0
    let position = plain.position
    let second = try plain.generate([stop] + turn, maxTokens: 6).0
    #expect(first == Array(want[0...2]) && position == prompt.count + 2)
    #expect(second == reference(prompt + first + turn, 6))

    let (runtime, _) = speculativeRuntime()
    let speculation = try Speculation(session: try runtime.session(), drafter: .bundle, depth: 3)
    #expect(try speculation.generate(prompt, maxTokens: 8, stop: [stop]) == first)
    #expect(speculation.session.position == position && speculation.stop.isEmpty)
    #expect(speculation.session.stats.draftedTokens == 3 && speculation.session.stats.acceptedTokens == 1)
    #expect(try speculation.generate([stop] + turn, maxTokens: 6) == second)

    // the same by steps, with the caller's drafts and the driver's own stop tokens
    let caller = try Speculation(session: try speculativeRuntime().0.session(), drafter: .caller, depth: 3)
    caller.stop = [stop]
    try caller.prefill(Array(prompt.dropLast()))
    #expect(try caller.step(prompt.last!) == [want[0]])
    #expect(try caller.step(want[0], drafts: Array(want[1...3])) == Array(want[1...2]))
    #expect(caller.session.position == position && caller.replay == [want[0], want[1]])
    caller.stop = []                                           // and without them a step emits every draft it accepts
    #expect(try caller.step(stop, drafts: Array(want[3...5])) == Array(want[3...6]))
    #expect(caller.session.stats.restores == 1 && caller.session.stats.replayedRows == 2)
}

// ------------------------------------------------------------------------------------------- the C ABI (ABI 2)

func abiSession(_ runtime: Runtime, driver: UInt32, drafter: UInt32 = 0, depth: UInt32 = 0)
    -> (soliton_status, OpaquePointer?, OpaquePointer) {
    let b = OpaquePointer(Unmanaged.passRetained(BundleHandle(runtime)).toOpaque())
    var opts = soliton_session_opts()
    opts.size = UInt32(MemoryLayout<soliton_session_opts>.size)
    opts.driver = driver
    opts.drafter = drafter
    opts.depth = depth
    var s: OpaquePointer?
    let status = soliton_session_create(b, &opts, &s)
    return (status, s, b)
}

@Test func theCABIStepsASpeculativeSessionBySolitonSpeculate() throws {
    let (runtime, _) = speculativeRuntime()
    let (status, s, b) = abiSession(runtime, driver: SOLITON_DRIVER_SPECULATIVE.rawValue,
                                    drafter: SOLITON_DRAFTER_CALLER.rawValue, depth: 3)
    defer {
        soliton_session_destroy(s)
        soliton_bundle_close(b)
    }
    try #require(status == SOLITON_OK, "\(lastError())")
    let prompt: [Int32] = [2, 4, 6, 8]
    #expect(soliton_prefill(s, prompt, 3) == SOLITON_OK)
    var out = [Int32](repeating: -1, count: 4), n = 0
    var logits: UnsafePointer<Float>?, count = 0, token: Int32 = 0
    #expect(soliton_logits(s, &logits, &count) == SOLITON_E_INVALID && lastError().contains("no speculative step"))
    #expect(soliton_decode(s, 8) == SOLITON_E_INVALID && lastError().contains("steps by soliton_speculate"))
    let want = reference(prompt, 6)
    #expect(soliton_speculate(s, 8, [7], 1, &out, 0, &n) == SOLITON_E_INVALID && lastError().contains("room for 0"))
    #expect(soliton_speculate(s, 8, [7], 1, nil, 4, &n) == SOLITON_E_INVALID)
    #expect(soliton_speculate(s, 8, nil, 2, &out, 4, &n) == SOLITON_E_INVALID && lastError().contains("no drafts"))
    #expect(soliton_speculate(s, 8, [want[0]], 1, &out, 1, &n) == SOLITON_OK && n == 1 && out[0] == want[0])  // alone
    let drafts: [Int32] = [want[1], want[2], Int32((Int(want[3]) + 1) % vocab)]
    #expect(soliton_speculate(s, want[0], drafts, 3, &out, 4, &n) == SOLITON_OK, "\(lastError())")
    #expect(n == 3 && Array(out[0..<3]) == Array(want[1..<4]))
    #expect(soliton_logits(s, &logits, &count) == SOLITON_OK && count == 3 * vocab)
    let rows = UnsafeBufferPointer(start: logits, count: count)
    #expect((0..<3).allSatisfy { r in rows[r * vocab + Int(want[1 + r])] == 1 })
    #expect(soliton_sample(s, nil, &token) == SOLITON_OK && token == want[3])
    var greedy = soliton_sampling()                            // a draw with parameters: from the last emitted row
    greedy.size = UInt32(MemoryLayout<soliton_sampling>.size)
    token = -1
    #expect(soliton_sample(s, &greedy, &token) == SOLITON_OK && token == want[3])
    var stats = soliton_step_stats()
    stats.size = UInt32(MemoryLayout<soliton_step_stats>.size)
    #expect(soliton_stats(s, &stats) == SOLITON_OK)
    #expect(stats.speculative_steps == 2 && stats.drafted_tokens == 3 && stats.accepted_tokens == 2)
    #expect(stats.emitted_tokens == 4 && stats.snapshots == 1 && stats.position == 7)
    #expect(soliton_speculate(s, want[3], [want[4]], 1, &out, 4, &n) == SOLITON_OK && n == 2)
    #expect(Array(out[0..<2]) == Array(want[4..<6]))
    #expect(soliton_logits(s, &logits, &count) == SOLITON_OK && count == 2 * vocab)    // the rows after the replayed ones
    let replayed = UnsafeBufferPointer(start: logits, count: count)
    #expect((0..<2).allSatisfy { r in replayed[r * vocab + Int(want[4 + r])] == 1 })
    #expect(soliton_stats(s, &stats) == SOLITON_OK && stats.restores == 1 && stats.replayed_rows == 3)
    #expect(soliton_reset(s) == SOLITON_OK && soliton_stats(s, &stats) == SOLITON_OK && stats.position == 0)
}

@Test func theCABIAsksForADriverByNameAndRefusesWhatItCannotRun() throws {
    let (runtime, _) = speculativeRuntime()
    var (status, s, b) = abiSession(runtime, driver: SOLITON_DRIVER_AUTOREGRESSIVE.rawValue)
    #expect(status == SOLITON_OK)
    var out = [Int32](repeating: 0, count: 8), n = 0
    #expect(soliton_speculate(s, 1, nil, 0, &out, 8, &n) == SOLITON_E_INVALID)
    #expect(lastError().contains("the session's driver is autoregressive"))
    soliton_session_destroy(s)
    soliton_bundle_close(b)
    for (driver, drafter, depth, message) in [(UInt32(7), UInt32(0), UInt32(0), "driver 7"), (1, 7, 0, "drafter 7"),
                                              (1, 1, 8, "a depth of 8")] {
        (status, s, b) = abiSession(runtime, driver: driver, drafter: drafter, depth: depth)
        #expect(status == SOLITON_E_INVALID && s == nil && lastError().contains(message), "\(lastError())")
        soliton_bundle_close(b)
    }
    (status, s, b) = abiSession(runtime, driver: SOLITON_DRIVER_SPECULATIVE.rawValue)       // the bundle's drafter
    #expect(status == SOLITON_OK, "\(lastError())")
    #expect(soliton_prepare(s) == SOLITON_OK && soliton_prefill(s, [1, 2, 3], 3) == SOLITON_OK)
    #expect(soliton_speculate(s, 4, [5], 1, &out, 8, &n) == SOLITON_E_INVALID)
    #expect(soliton_speculate(s, 4, nil, 0, &out, 8, &n) == SOLITON_OK && Array(out[0..<n]) == reference([1, 2, 3, 4], n))
    soliton_session_destroy(s)
    soliton_bundle_close(b)
    var older = soliton_session_opts()                       // an ABI 1 caller's struct: sizeof 24, garbage in its padding
    #expect(MemoryLayout<soliton_session_opts>.offset(of: \.driver) == 24)
    older.size = 24
    older.reserved = 0xDEAD_BEEF
    older.driver = 9
    let handle = OpaquePointer(Unmanaged.passRetained(BundleHandle(runtime)).toOpaque())
    var session: OpaquePointer?
    #expect(soliton_session_create(handle, &older, &session) == SOLITON_OK)
    #expect(Unmanaged<SessionHandle>.fromOpaque(UnsafeRawPointer(session!)).takeUnretainedValue().speculation == nil)
    soliton_session_destroy(session)
    soliton_bundle_close(handle)
}

@Test func theCABIEndsASpeculativeStepAtTheSessionsStopTokens() throws {
    let (prompt, stop, want) = stopCase()
    let (runtime, _) = speculativeRuntime()
    var (status, s, b) = abiSession(runtime, driver: SOLITON_DRIVER_AUTOREGRESSIVE.rawValue)
    #expect(status == SOLITON_OK)
    #expect(soliton_stop_tokens(s, [stop], 1) == SOLITON_E_INVALID)
    #expect(lastError().contains("the session's driver is autoregressive"))
    soliton_session_destroy(s)
    soliton_bundle_close(b)
    (status, s, b) = abiSession(runtime, driver: SOLITON_DRIVER_SPECULATIVE.rawValue,
                                drafter: SOLITON_DRAFTER_CALLER.rawValue, depth: 3)
    defer {
        soliton_session_destroy(s)
        soliton_bundle_close(b)
    }
    try #require(status == SOLITON_OK, "\(lastError())")
    var out = [Int32](repeating: -1, count: 8), n = 0
    var stats = soliton_step_stats()
    stats.size = UInt32(MemoryLayout<soliton_step_stats>.size)
    #expect(soliton_stop_tokens(s, nil, 1) == SOLITON_E_INVALID && lastError().contains("no tokens"))
    #expect(soliton_stop_tokens(s, [stop, 77], 2) == SOLITON_OK, "\(lastError())")
    for turn in 0..<2 {                                        // a reset keeps the stop tokens
        #expect(soliton_prefill(s, prompt, prompt.count - 1) == SOLITON_OK)
        #expect(soliton_speculate(s, prompt.last!, nil, 0, &out, 8, &n) == SOLITON_OK && n == 1 && out[0] == want[0])
        #expect(soliton_speculate(s, want[0], Array(want[1...3]), 3, &out, 8, &n) == SOLITON_OK, "\(lastError())")
        #expect(n == 2 && Array(out[0..<2]) == Array(want[1...2]))
        #expect(soliton_stats(s, &stats) == SOLITON_OK)
        #expect(Int(stats.position) == prompt.count + 2 && stats.drafted_tokens == 3 && stats.accepted_tokens == 1)
        if turn == 0 { #expect(soliton_reset(s) == SOLITON_OK) }
    }
    #expect(soliton_stop_tokens(s, nil, 0) == SOLITON_OK)       // none: the next step emits every draft it accepts
    #expect(soliton_speculate(s, stop, Array(want[3...5]), 3, &out, 8, &n) == SOLITON_OK, "\(lastError())")
    #expect(n == 4 && Array(out[0..<4]) == Array(want[3...6]))
    #expect(soliton_stats(s, &stats) == SOLITON_OK && stats.restores == 1 && stats.replayed_rows == 2)
}

@Test(.opensABundle) func theOpenOptionsSetTheResidentSet() throws {
    let scratch = try Scratch()
    let url = try syntheticBundle(scratch)
    func residency(_ value: UInt32, size: Int = MemoryLayout<soliton_open_opts>.size) throws -> SpeculativeResidency? {
        var opts = soliton_open_opts()
        opts.size = UInt32(size)
        opts.compute_units = 1
        opts.resident = value
        opts.reserved = 0xDEAD_BEEF
        let (status, handle) = open(url, opts)
        guard status == SOLITON_OK else { return nil }
        defer { soliton_bundle_close(handle) }
        return Unmanaged<BundleHandle>.fromOpaque(UnsafeRawPointer(handle!)).takeUnretainedValue().runtime.residency
    }
    #expect(try residency(SOLITON_RESIDENT_VERIFY.rawValue) == .verify)
    #expect(try residency(SOLITON_RESIDENT_VERIFY_DECODE.rawValue) == .verifyAndDecode)
    #expect(try residency(SOLITON_RESIDENT_ALL.rawValue) == .all)
    #expect(try residency(7) == nil && lastError().contains("resident set 7"))
    #expect(MemoryLayout<soliton_open_opts>.offset(of: \.resident) == 40)
    #expect(try residency(7, size: 40) == .verify)            // ABI 1's sizeof: garbage in its padding is never read
}
