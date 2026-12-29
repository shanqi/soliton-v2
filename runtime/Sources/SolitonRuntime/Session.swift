import Foundation
import os

/// A bundle's component opened for running (11-runtime.md): its manifest, its embedding tables, and the model host
/// that loads its functions. Sessions on one runtime run their step programs one at a time.
public final class Runtime {
    public let bundle: BundleManifest
    let host: ModelHost
    let table: EmbeddingTable?
    /// The tables its lookups name, by the path they name.
    let tables: [String: EmbeddingTable]
    /// Shared with the runtime of the drafter component opened beside it, so that the step programs of one bundle's
    /// sessions run one at a time.
    let lock: NSRecursiveLock
    let signposter = OSSignposter(subsystem: "soliton.runtime", category: .pointsOfInterest)
    /// The step executor's tests replace host ops with their own here (a nil result runs the runtime's op).
    var hostOverride: ((Session, Step, [Tensor]) throws -> [Tensor]?)?
    public let kvBuffers: KVBuffers
    /// The functions a speculative session holds between its steps: a load-time choice (ADR-048), step 2.9's set by
    /// default (ADR-047).
    public let residency: SpeculativeResidency
    /// What the runtime's sessions have measured of the two ways to prefill a prompt, by decode program (a KV
    /// capacity's).
    var costs: [String: PrefillCosts] = [:]
    /// The drafter component's manifest given directly (the step executor's tests), and its runtime once opened.
    var drafterManifest: BundleManifest?
    private var drafterRuntime: Runtime?
    private var encoder: PictureEncoder?
    /// Guards `encoder` alone: a session holds `lock` for the length of its calls, which a picture may overlap.
    private let encoderLock = NSLock()

    /// Opens the bundle at `url` for `component`, its functions loaded as `loading` says; `loader` replaces Core ML
    /// (the step executor's tests).
    public init(url: URL, units: ComputeUnits = .cpuAndNeuralEngine, component: String = "text",
                checkHash: Bool = false, kvBuffers: KVBuffers = .surface, loading: LoadPolicy = .ahead,
                residency: SpeculativeResidency = .verify, loader: FunctionLoader? = nil) throws {
        bundle = try BundleManifest(url: url, component: component, checkHash: checkHash)
        guard bundle.kind != "encoder" else {
            throw SolitonError.invalid("component \(component) of \(url.path) is an encoder, which has no sessions: open "
                                       + "the component that takes its rows")
        }
        let embedding = try EmbeddingTable(directory: bundle.embedding), directory = bundle.embedding.standardizedFileURL
        table = embedding
        tables = try bundle.tables.mapValues {
            $0.standardizedFileURL == directory ? embedding : try EmbeddingTable(directory: $0)
        }
        host = ModelHost(bundle: bundle, loader: loader ?? CoreMLLoader(units: units), policy: loading)
        lock = NSRecursiveLock()
        self.kvBuffers = kvBuffers
        self.residency = residency
    }

    /// A runtime on a manifest already read, without an embedding table (the step executor's tests).
    init(bundle: BundleManifest, loader: FunctionLoader, kvBuffers: KVBuffers = .surface, loading: LoadPolicy = .ahead,
         residency: SpeculativeResidency = .verify) {
        self.bundle = bundle
        table = nil
        tables = [:]
        host = ModelHost(bundle: bundle, loader: loader, policy: loading)
        lock = NSRecursiveLock()
        self.kvBuffers = kvBuffers
        self.residency = residency
    }

    /// The runtime of another component of the same bundle (a drafter): its own functions and model host, this
    /// runtime's loader, policies, lock and host-op overrides, and its embedding table where both read the same one.
    private init(beside target: Runtime, bundle: BundleManifest, table: EmbeddingTable?) throws {
        self.bundle = bundle
        self.table = table
        tables = try bundle.tables.mapValues { directory in
            let same = target.bundle.tables.first { $0.value.standardizedFileURL == directory.standardizedFileURL }
            return try same.flatMap { target.tables[$0.key] } ?? EmbeddingTable(directory: directory)
        }
        host = ModelHost(bundle: bundle, loader: target.host.loader, policy: target.host.policy)
        lock = target.lock
        kvBuffers = target.kvBuffers
        residency = target.residency
        hostOverride = target.hostOverride
    }

    /// The runtime of the drafter component the bundle's `speculative` pipeline names for this component, opened on
    /// first use.
    func drafter() throws -> Runtime {
        lock.lock()
        defer { lock.unlock() }
        if let drafterRuntime { return drafterRuntime }
        let manifest: BundleManifest
        if let drafterManifest {
            manifest = drafterManifest
        } else {
            guard let name = bundle.drafter else {
                throw SolitonError.invalid("component \(bundle.component) has no drafter: no speculative pipeline of "
                                           + "the bundle names one")
            }
            manifest = try BundleManifest(url: bundle.url, component: name)
        }
        guard manifest.kind == "draft" else {
            throw SolitonError.format("component \(manifest.component), the drafter a speculative pipeline names, is of "
                                      + "kind \(manifest.kind), not draft")
        }
        let shared = Set(manifest.functions.keys).intersection(bundle.functions.keys)
        guard shared.isEmpty else {             // residency across the two components relies on keys of their own
            throw SolitonError.format("components \(bundle.component) and \(manifest.component) both have functions "
                                      + "\(shared.sorted().prefix(4).joined(separator: ", ")): a drafter's packages carry "
                                      + "its name")
        }
        let sameTable = manifest.embedding.standardizedFileURL == bundle.embedding.standardizedFileURL
        let runtime = try Runtime(beside: self, bundle: manifest,
                                  table: sameTable || table == nil ? table
                                      : EmbeddingTable(directory: manifest.embedding))
        drafterRuntime = runtime
        return runtime
    }

    /// The bundle's picture encoder, opened on first use: its first component of kind `encoder` whose programs begin
    /// with a picture. It loads its functions with this runtime's loader and keeps them apart from the sessions'.
    public func pictures() throws -> PictureEncoder {
        encoderLock.lock()
        defer { encoderLock.unlock() }
        if let encoder { return encoder }
        guard let name = bundle.manifest["components"]?.array?.first(where: PictureEncoder.encodes)?["name"]?.string else {
            throw SolitonError.invalid("\(bundle.url.path) has no picture encoder")
        }
        let opened = try PictureEncoder(bundle: BundleManifest(url: bundle.url, component: name), loader: host.loader)
        encoder = opened
        return opened
    }

    /// How the runtime loads functions.
    public var loading: LoadPolicy { host.policy }

    /// The functions loaded now (not those still loading): this component's and its drafter's, when opened.
    public var loaded: Set<String> {
        lock.lock()
        defer { lock.unlock() }
        return Set(host.loaded.keys).union(drafterRuntime?.loaded ?? [])
    }

    /// The functions loaded or loading now: this component's and its drafter's, when opened.
    public var resident: Set<String> {
        lock.lock()
        defer { lock.unlock() }
        return host.resident.union(drafterRuntime?.resident ?? [])
    }

    /// Release every function but `keep`, of this component and of its drafter, when opened (function keys are unique
    /// across a bundle's components: another component's packages carry its name). A run of this component's programs
    /// holds what it calls and what its session holds, so a session that does not speculate never leaves a drafter's
    /// functions loaded beside its own (ADR-035). It releases nothing on a runtime that holds `all` it loads.
    func hold(_ keep: Set<String>) throws {
        guard residency != .all else { return }
        try host.hold(keep)
        try drafterRuntime?.host.hold(keep)
    }

    /// A new session at KV capacity `capacity` (the largest bucket by default), prefilling as `prefill` says.
    public func session(capacity: Int? = nil, sampling: SamplingParams = .greedy, prefill: PrefillRoute = .program)
        throws -> Session {
        try session(capacity: capacity, sampling: sampling, prefill: prefill, lender: nil)
    }

    /// A new session that reads the KV caches another component holds in `lender`, a session of that component.
    func session(capacity: Int?, sampling: SamplingParams = .greedy, prefill: PrefillRoute = .program, lender: Session?)
        throws -> Session {
        lock.lock()
        defer { lock.unlock() }
        let session = try Session(runtime: self, capacity: capacity, sampler: Sampler(sampling), route: prefill,
                                  lender: lender)
        host.register(session)
        return session
    }
}

/// How a session prefills a prompt (ADR-041). Both ways leave the states as the bundle's programs compute them, by
/// different functions: their logits after the prompt differ by the two programs' rounding.
public enum PrefillRoute: Sendable, Equatable {
    /// By the bundle's prefill program, stage by stage (by decode steps where the bundle has none): the default, whose
    /// results depend only on the session's own calls.
    case program
    /// By decode steps when the decode program's functions are loaded and the runtime's measured costs reach the first
    /// token sooner that way (`PrefillCosts`), else by the prefill program. Short prompts reach their first token
    /// sooner, but the route, and so the logits, then depend on what the runtime measured before.
    case auto
    /// By decode steps, one per token, the decode program's functions loaded.
    case decodeSteps
}

/// The costs a runtime's sessions have measured, from which `PrefillRoute.auto` chooses how to prefill. The step is
/// the median of the latest few decode steps that loaded nothing; the staged cost, the least measured of a one-chunk
/// prefill by the prefill program together with the decode step after it (which loads the decode program's functions
/// again), so that a first, cold sample gives way to warmer ones. Prefilled by decode steps, a prompt of n tokens
/// reaches its first token after n + 1 steps; by the prefill program, after the staged cost.
struct PrefillCosts {
    /// The steps the median takes, and the staged samples a threshold needs.
    static let steps = 9, stagedSamples = 2
    private(set) var recentSteps: [UInt64] = []
    private(set) var staged: UInt64?
    private(set) var stagedCount = 0

    init(steps: [UInt64] = [], staged: [UInt64] = []) {
        for s in steps { record(step: s) }
        for s in staged { record(staged: s) }
    }

    mutating func record(step nanos: UInt64) {
        recentSteps.append(nanos)
        if recentSteps.count > Self.steps { recentSteps.removeFirst(recentSteps.count - Self.steps) }
    }

    mutating func record(staged nanos: UInt64) {
        staged = min(staged ?? nanos, nanos)
        stagedCount += 1
    }

    /// The median of the latest steps (the upper one of an even count).
    var step: UInt64? { recentSteps.isEmpty ? nil : recentSteps.sorted()[recentSteps.count / 2] }

    /// The most tokens decode steps prefill sooner than the prefill program: the largest n with (n + 1) steps under
    /// the staged cost; nil until a step and two staged samples are measured.
    var threshold: Int? {
        guard let step, let staged, stagedCount >= Self.stagedSamples, step > 0, staged > 0 else { return nil }
        return Int((staged - 1) / step) - 1
    }
}

/// Diagnostics a session keeps (`soliton_stats`); the harness takes headline timings with its own driver.
public struct SessionStats: Sendable, Equatable {
    public var decodeSteps = 0
    public var prefillTokens = 0
    public var predictions = 0
    public var loads = 0
    public var loadNanos: UInt64 = 0
    /// The time the session's runs waited for loads: all of a load the run made itself, and for a load ahead, what
    /// was left of it when the run came to call its function (with the hand-over from its thread).
    public var loadWaitNanos: UInt64 = 0
    public var lastDecodeNanos: UInt64 = 0
    public var lastDecodePredictNanos: UInt64 = 0
    public var lastPrefillNanos: UInt64 = 0
    /// KV caches handed to Core ML without a copy, summed over calls.
    public var kvHandOvers = 0
    /// The prefilled tokens that went through decode steps rather than the prefill program.
    public var prefillDecodeTokens = 0
    /// A speculative session's steps, the drafts they verified and accepted, the tokens they emitted; the snapshots
    /// taken and put back, and the rows replayed (rollback (iii)); the last step's time and the drafter's in all.
    public var speculativeSteps = 0
    public var draftedTokens = 0
    public var acceptedTokens = 0
    public var emittedTokens = 0
    public var snapshots = 0
    public var restores = 0
    public var replayedRows = 0
    public var lastSpeculateNanos: UInt64 = 0
    public var draftNanos: UInt64 = 0
}

/// One conversation's state on a runtime (11-runtime.md's Session and StateManager, with the StepExecutor):
/// - The KV caches, and the conv and recurrent states a function takes as inputs, are host tensors that live across
///   steps, and Core ML reads them where they are. A KV store writes each step's new columns into a cache in place. A
///   state that a function also returns has two tensors: the call reads one and writes the next value to the other,
///   and the two change places, so no state is copied.
/// - In a bundle whose functions hold their conv and recurrent states as Core ML states (those written before states
///   were inputs), they live in MLStates, one for each set of states a package's functions name, made by the first
///   function to use them. Before a function is released its MLStates are read out to host tensors, and
///   the next function to use those states writes them into an MLState of its own (ADR-035).
/// - A step program runs in its stages (ADR-038): a prefill runs each stage over all of a prompt's chunks, so each
///   prefill function loads once per prompt. It runs only the steps its states need (`Stages.needed`), as no step
///   reads a prefill's hidden rows. A session prefills a prompt and then decodes, never interleaving the two.
/// - A run loads the functions it calls ahead of its calls, on background threads, as the runtime's `LoadPolicy`
///   allows (ADR-041): the next prefill function loads while the last one runs its chunks.
/// - A session on the `auto` route prefills a short prompt by decode steps instead, the decode program's functions
///   staying loaded, when the runtime's measured costs reach the first token sooner that way (`PrefillRoute`,
///   ADR-041).
/// - Every tensor a step writes is kept and reused by the next run of its program, and each `predict` step's call
///   site (its inputs and output backings bound) is built once, so a decode step allocates no tensor and binds no
///   call.
/// - A position never passes the KV capacity: a step that would is refused before it runs.
/// - KV caches that another component holds (`StateSpec.owner`, a drafter's) are the buffers of its `lender`, a session
///   of that component, whose steps alone write them.
public final class Session {
    let runtime: Runtime
    public let capacity: Int?
    public let route: PrefillRoute
    /// The session whose KV caches this one's component reads, when another component holds them.
    let lender: Session?
    /// The tokens in the session's states. A speculative driver sets it back to a snapshot's position for a step
    /// that replays rows, and past the rows it accepts after.
    public internal(set) var position = 0
    public internal(set) var stats = SessionStats()
    let sampler: Sampler
    /// Functions every run keeps resident beside the eager ones of its own program: a speculative driver's resident
    /// set (ADR-047), so that its verify and drafter programs do not release one another's functions.
    var holding: Set<String> = []
    /// The last prefill's time, when it was one chunk by the prefill program and no decode step has followed it yet.
    var stagedPrefill: UInt64?
    /// Persistent bindings held on the host (KV caches), by binding.
    var persistent: [String: Tensor] = [:]
    let persistentNames: Set<String>
    /// The other tensor of each state a function returns, by binding: the next call writes to it, and `assign` then
    /// exchanges it with the state's own.
    var spares: [String: Tensor] = [:]
    var groups: [Group: Held] = [:]
    var staged: [String: [[Int]]] = [:]
    /// How a program goes on from a prefill's last row, by the two programs (nil where it cannot).
    var continuations: [String: Continuation?] = [:]
    /// Each program's kept bindings (its single chunk's) and call sites, reused from run to run.
    var frames: [String: [String: Tensor]] = [:]
    /// A step whose function returns states has two, one for each of the two sets of tensors its calls alternate on.
    var sites: [SiteKey: [Site]] = [:]
    /// The last decode step's logits (V,) and sampled token. The logits are merged from their shards when first asked
    /// for (`unmerged`).
    public var logits: Tensor? {
        if let decoded { merge(decoded) }
        return decoded
    }
    private var decoded: Tensor?
    /// Logits a run left in their shards, as a greedy sampler picks its tokens there: a tensor not yet written, and the
    /// shards `merge` writes it from, which hold until their program's next run.
    private var unmerged: [(logits: Tensor, shards: [Tensor])] = []
    /// The merges of a program that a greedy session leaves undone: steps whose logits only `host.sample` reads.
    private var deferrable: [String: Set<Int>] = [:]
    public private(set) var nextToken: Int32?
    private var predictNanos: UInt64 = 0
    /// The states a later call does not write over: every state but the KV caches, whose columns at and past a call's
    /// position its mask never reads and its stores overwrite. A snapshot covers them (`StateSnapshot`).
    let snapshotBindings: Set<String>
    /// The failure that left these states part-way through a call: a step program that failed in or after a call that
    /// writes one of them, or a speculative step or prefill that failed past its checks. The position does not say
    /// what they hold, so the same call made again would give other tokens than plain decode's: every run is refused
    /// until a reset.
    private(set) var partWay: String?

    struct Group: Hashable {
        let package: String
        let bindings: [String]
    }

    enum Held {
        case live(maker: String, state: FunctionState)
        case host(maker: String, values: [String: Tensor])
    }

    struct SiteKey: Hashable {
        let program: String
        let step: Int
    }

    /// A call site and what it was bound to: its function's load and the tensors themselves, held so that none is
    /// freed and its address reused while the site is kept.
    struct Site {
        let function: String
        let generation: Int
        let tensors: [Tensor]
        let site: CallSite
    }

    init(runtime: Runtime, capacity: Int?, sampler: Sampler, route: PrefillRoute = .program, lender: Session? = nil)
        throws {
        let p = sampler.params
        guard p.temperature >= 0, p.topP > 0, p.topP <= 1, p.topK >= 0 else {
            throw SolitonError.invalid("sampling at temperature \(p.temperature), top_p \(p.topP), top_k \(p.topK)")
        }
        if let owner = runtime.bundle.states.compactMap(\.owner).first(where: { $0 != lender?.bundle.component }) {
            throw SolitonError.invalid("component \(runtime.bundle.component) reads the KV caches of component \(owner): "
                                       + "it runs beside a session of \(owner), not on its own")
        }
        self.runtime = runtime
        self.sampler = sampler
        self.route = route
        self.lender = lender
        let kv = runtime.bundle.states.first { $0.kind == "kv" }
        if let capacity, let kv, !kv.buckets.contains(capacity) {
            throw SolitonError.invalid("capacity \(capacity) is not one of the bundle's buckets \(kv.buckets)")
        }
        self.capacity = capacity ?? kv?.buckets.max()
        persistentNames = runtime.bundle.persistent
        snapshotBindings = Set(runtime.bundle.states.filter { $0.kind != "kv" }.flatMap(\.bindings))
    }

    var bundle: BundleManifest { runtime.bundle }

    func programName(_ entry: String) -> String { "\(entry)_t\(capacity.map(String.init) ?? "None")" }

    // ------------------------------------------------------------------------------------------- the driver

    /// Ready the decode program (or `program`): every other function released and its eager ones loaded, in the
    /// order it calls them (loaded ahead as the runtime's policy allows), so that its first run is timed like the rest.
    public func prepare(_ program: String? = nil) throws {
        runtime.lock.lock()
        defer { runtime.lock.unlock() }
        let name = program ?? programName("decode")
        guard let steps = bundle.programs[name] else { throw SolitonError.invalid("no step program \(name)") }
        let keys = eager(name)
        try runtime.hold(keys.union(holding))
        var sequence: [String] = []
        for step in steps where step.isPredict && keys.contains(step.function!) && !sequence.contains(step.function!) {
            sequence.append(step.function!)
        }
        for k in sequence.indices {
            try loadAhead(sequence, from: k)
            try load(sequence[k])
        }
    }

    /// Every token of `ids` into the states, by the session's route: the prefill program over the prompt's chunks,
    /// stage by stage, or decode steps (always where the bundle has no prefill program). It draws nothing from the
    /// sampler. A prefill that fails after it changed a state leaves the states part-way through the prompt, and the
    /// session refuses every call until a reset (`partWay`). `rows` (n, D) are the rows of the prompt's placeholder
    /// tokens, in order, as the program takes them; a prompt with rows goes through the prefill program.
    public func prefill(_ ids: [Int32], rows: Tensor? = nil) throws {
        runtime.lock.lock()
        defer { runtime.lock.unlock() }
        try room(ids.count)
        let name = programName("prefill")
        if let rows { try check(rows, for: ids, of: name) }
        let start = Clock.now()
        defer { stats.lastPrefillNanos = Clock.now() - start }
        decoded = nil
        nextToken = nil
        stagedPrefill = nil
        guard let program = bundle.programs[name], rows != nil || !byDecodeSteps(ids.count) else {
            let stream = sampler.stream
            defer {                                      // the decode program's draws and logits are not the session's,
                sampler.stream = stream                  // even when a step fails
                decoded = nil
                nextToken = nil
            }
            for token in ids {
                try step(token)
                stats.prefillTokens += 1
                stats.prefillDecodeTokens += 1
            }
            return
        }
        let chunks = try byProgram(name, program, ids, given: rows)
        if chunks.count == 1 { stagedPrefill = Clock.now() - start }
    }

    /// The tokens whose rows step program `name` takes from the caller.
    func placeholders(of name: String) -> Set<Int> {
        (bundle.programs[name] ?? []).reduce(into: []) { $0.formUnion($1.placeholders) }
    }

    /// Refuses `rows` unless they are one row, of the program's width, for each placeholder token of `ids`.
    func check(_ rows: Tensor, for ids: [Int32], of name: String) throws {
        let tokens = placeholders(of: name)
        guard let lookup = bundle.programs[name]?.first(where: { !$0.placeholders.isEmpty }),
              let shape = lookup.attrs["shape"]?.array, shape.count == 4, let width = shape[1].int else {
            throw SolitonError.invalid("\(name) takes no rows from the caller: the bundle has no such program, or none "
                                       + "of its lookups has a placeholder token")
        }
        let n = ids.count { tokens.contains(Int($0)) }
        guard rows.dtype == .float32, rows.shape == [n, width] else {
            throw SolitonError.invalid("rows of shape \(rows.shape) for \(n) placeholder tokens of width \(width)")
        }
    }

    /// The rows of a program over chunks of `rows` tokens, its first step's shape (1, D, 1, S) giving S.
    static func rows(_ program: [Step]) -> Int? {
        guard let s = program.first?.attrs["shape"]?.array?.last?.int, s > 0 else { return nil }
        return s
    }

    /// `ids` into the states by the prefill program `name`, stage by stage, from the session's position, which it
    /// advances; returns each chunk's start, its tokens and the bindings it kept of `keeping` (a speculative driver's
    /// hidden rows, `h_out`).
    @discardableResult
    func byProgram(_ name: String, _ program: [Step], _ ids: [Int32], keeping: Set<String> = [], given: Tensor? = nil)
        throws -> [(start: Int, tokens: ArraySlice<Int32>, values: [String: Tensor])] {
        guard let chunk = Session.rows(program) else {
            throw SolitonError.format("\(name): its first step gives no chunk shape")
        }
        var chunks: [[String: Tensor]] = [], parts: [(Int, ArraySlice<Int32>)] = []
        let tokens = given == nil ? [] : placeholders(of: name)
        var taken = 0                                       // the given rows earlier chunks took
        for start in stride(from: 0, to: ids.count, by: chunk) {
            let part = ids[start..<min(start + chunk, ids.count)]
            let row = try Tensor(.int32, [chunk])
            for (i, t) in part.enumerated() { row.ints()[i] = t }
            chunks.append(["tokens": row, "position": try scalar(position + start),
                           "lengths": try Tensor(.int32, [1]).filled(Int32(part.count))])
            if let given {
                let n = part.count { tokens.contains(Int($0)) }, width = given.shape[1]
                if n > 0 {
                    let rows = try Tensor(.float32, [n, width])
                    rows.pointer.copyMemory(from: given.floats().baseAddress! + taken * width, byteCount: 4 * n * width)
                    chunks[chunks.count - 1][Stages.given] = rows
                }
                taken += n
            }
            parts.append((position + start, part))
        }
        let out = chunks.isEmpty ? [] : try run(name, chunks, keep: false, keeping: keeping)
        position += ids.count
        stats.prefillTokens += ids.count
        return zip(parts, out).map { ($0.0, $0.1, $1.filter { keeping.contains($0.key) }) }
    }

    /// Whether to prefill `n` tokens by decode steps: as the session's route says; for `.auto`, when the decode
    /// program's functions are all loaded and the runtime's measured costs put the first token sooner that way.
    func byDecodeSteps(_ n: Int) -> Bool {
        switch route {
        case .program: return false
        case .decodeSteps: return true
        case .auto:
            let decode = programName("decode")
            guard n > 0, let most = runtime.costs[decode]?.threshold, n <= most else { return false }
            return eager(decode).allSatisfy { runtime.host.loaded[$0] != nil }
        }
    }

    /// One decode step of `token` at the session's position: (logits (V,), the next token). The logits tensor is the
    /// session's, rewritten in place by its next decode step: copy what must outlive that. A step that loads nothing
    /// is one of the runtime's measured steps; the first step after a one-chunk prefill by the prefill program, which
    /// loads the decode program's functions again, completes a measured cost of that route. A step that fails before
    /// its program changed a state (a function that does not load, say) may be made again; one that fails after
    /// leaves the session part-way, refusing every call until a reset.
    @discardableResult
    public func decode(_ token: Int32) throws -> (logits: Tensor, next: Int32) {
        runtime.lock.lock()
        defer { runtime.lock.unlock() }
        let next = try advance(token)
        return (logits!, next)
    }

    /// `decode`, its logits left in their shards until `logits` asks for them: the next token.
    @discardableResult
    public func advance(_ token: Int32) throws -> Int32 {
        runtime.lock.lock()
        defer { runtime.lock.unlock() }
        let start = Clock.now(), loads = stats.loads, prefill = stagedPrefill
        stagedPrefill = nil
        predictNanos = 0
        let out = try step(token)
        stats.decodeSteps += 1
        stats.lastDecodeNanos = Clock.now() - start
        stats.lastDecodePredictNanos = predictNanos
        if stats.loads == loads {
            runtime.costs[programName("decode"), default: PrefillCosts()].record(step: stats.lastDecodeNanos)
        } else if let prefill {
            runtime.costs[programName("decode"), default: PrefillCosts()].record(staged: prefill + stats.lastDecodeNanos)
        }
        return out.next
    }

    /// The decode program's run on `token` at the session's position, which it advances: its logits (`merge` writes
    /// them) and the next token.
    @discardableResult
    func step(_ token: Int32) throws -> (logits: Tensor, next: Int32) {
        try room(1)
        let name = programName("decode")
        let frame = frames[name] ?? [:]
        let tokens = try frame["tokens"] ?? Tensor(.int32, [1])
        let positions = try frame["position"] ?? Tensor(.int32, [])
        tokens.ints()[0] = token
        positions.ints()[0] = Int32(position)
        let out = try run(name, [["tokens": tokens, "position": positions]], keep: true)[0]
        position += 1
        return try took(out, of: name)
    }

    /// What a run of the decode program `name` gave, as the session's last step.
    func took(_ out: [String: Tensor], of name: String) throws -> (logits: Tensor, next: Int32) {
        guard let logits = out["logits"], logits.dtype == .float32, let next = out["next_token"], next.count == 1 else {
            throw SolitonError.runtime("\(name) gives no float32 logits and one next token")
        }
        decoded = logits
        nextToken = next.ints()[0]
        return (logits, next.ints()[0])
    }

    /// The prompt prefilled but its last token, which decode takes and continues from: (tokens, logits).
    public func generate(_ prompt: [Int32], maxTokens: Int, stop: Set<Int32> = []) throws -> ([Int32], [[Float]]) {
        guard let last = prompt.last else { throw SolitonError.invalid("an empty prompt") }
        try prefill(Array(prompt.dropLast()))
        var token = last, tokens: [Int32] = [], rows: [[Float]] = []
        for _ in 0..<maxTokens {
            let (logits, next) = try decode(token)
            token = next
            tokens.append(next)
            rows.append(Array(logits.floats()))
            if stop.contains(next) { break }
        }
        return (tokens, rows)
    }

    /// Zero every state, start the sampler's stream again from its seed and return to position 0: the session is then
    /// as a new one.
    public func reset() throws {
        runtime.lock.lock()
        defer { runtime.lock.unlock() }
        for tensor in persistent.values { try tensor.ensureHostAccess() }
        for tensor in persistent.values { tensor.zero() }
        groups = [:]
        partWay = nil
        sampler.reseed()
        stagedPrefill = nil
        position = 0
        decoded = nil
        unmerged = []
        nextToken = nil
        stats = SessionStats()
    }

    /// Whether the session can go back to an earlier position (`rewind`): where its states are KV caches alone, each
    /// with a column for every position of the capacity. A conv or recurrent state holds what the later tokens made of
    /// it.
    public var rewinds: Bool {
        bundle.states.allSatisfy { $0.kind == "kv" && $0.shapePerLayer.contains { $0 == nil } }
    }

    /// The session back at `position`: it holds its first `position` tokens and goes on from there. The KV columns of
    /// the later ones stay, past the position of every later call, whose mask does not read them and whose stores
    /// write over them. The last step's logits and token are gone, as after a prefill; the sampler's stream and the
    /// stats go on. At its own position it changes nothing.
    public func rewind(to position: Int) throws {
        runtime.lock.lock()
        defer { runtime.lock.unlock() }
        guard rewinds else {
            throw SolitonError.invalid("component \(bundle.component) holds a state other than a KV cache of its whole "
                                       + "capacity, which does not go back to an earlier position")
        }
        try intact()
        guard position >= 0, position <= self.position else {
            throw SolitonError.invalid("a session at position \(self.position) does not go back to \(position)")
        }
        guard position < self.position else { return }
        self.position = position
        stagedPrefill = nil
        decoded = nil
        unmerged = []
        nextToken = nil
    }

    func room(_ n: Int) throws {
        if let capacity, position + n > capacity {
            throw SolitonError.capacity("the KV cache holds \(capacity) positions; \(n) more at position \(position) "
                                        + "would overflow it")
        }
    }

    /// Refuses a call on a session an earlier call left part-way.
    func intact() throws {
        if let partWay {
            throw SolitonError.invalid("an earlier call failed and left the session's states part-way through it: "
                                       + "reset the session (the failure: \(partWay))")
        }
    }

    /// Notes that the call `error` ended left the states part-way through it.
    func leavePartWay(_ error: Error) {
        if partWay == nil { partWay = (error as? SolitonError)?.message ?? "\(error)" }
    }

    func scalar(_ value: Int) throws -> Tensor { try Tensor(.int32, []).filled(Int32(value)) }

    // ---------------------------------------------------------------------------------- the step executor

    /// The eager functions that step program `name` calls.
    func eager(_ name: String) -> Set<String> {
        Set((bundle.programs[name] ?? []).compactMap { step in
            step.isPredict && bundle.functions[step.function ?? ""]?.load == .eager ? step.function : nil
        })
    }

    /// The function `key`, loaded if it is not (counted in the session's stats), and its load's generation.
    @discardableResult
    func load(_ key: String) throws -> (LoadedFunction, Int) {
        let (function, generation, time) = try runtime.host.function(key)
        if let time {
            stats.loads += 1
            stats.loadNanos += time.load
            stats.loadWaitNanos += time.wait
        }
        return (function, generation)
    }

    /// Start the loads ahead that the runtime's policy allows when a run comes to call `sequence[k]`, the functions it
    /// calls in order (one entry per run of calls to the same function): in that order, and without skipping one,
    /// each function not loaded or loading, while fewer than `threads` loads are in flight and, for an on-demand
    /// function, while it is at most `ahead` on-demand functions past the k-th. None while the k-th function's own
    /// load ahead has failed: the run makes it again first.
    func loadAhead(_ sequence: [String], from k: Int) throws {
        let host = runtime.host, policy = host.policy
        guard policy.threads > 0 else { return }
        if host.pending[sequence[k]]?.failed == true { return }     // made again first, with no new load beside it
        var onDemand = 0
        for j in k..<sequence.count {
            let key = sequence[j]
            if j > k, bundle.functions[key]?.load == .onDemand {
                onDemand += 1
                if onDemand > policy.ahead { return }
            }
            if host.loaded[key] != nil || host.pending[key] != nil { continue }
            if host.inFlight >= policy.threads { return }
            try host.load(ahead: key)
        }
    }

    /// Step program `name` over `chunks` (each chunk's inputs), each stage over every chunk before the next, so that a
    /// function loads once for all of them; one that loads on demand is released when the run next calls another.
    /// The run first releases every function but the eager ones it calls (nothing is ever released on a runtime that
    /// holds `all` it loads). When it comes to call a function it starts
    /// the loads ahead its runtime's policy allows, so that they run during its calls (ADR-041). Without `keep`, only
    /// the steps that the persistent bindings and those `keeping` names need run (`Stages.needed`), and a chunk's
    /// bindings that no later stage reads are dropped when it finishes a stage, as a long prompt's chunks would
    /// otherwise hold every segment's results. A kept run of one chunk (a decode step) reuses the tensors and call
    /// sites of the program's last such run. The bindings `keeping` names are never dropped (a speculative driver's
    /// hidden rows); the functions the session is `holding` stay resident beside the run's own eager ones. Returns
    /// each chunk's bindings, the persistent ones included. A run that fails in or after a call that writes a state
    /// other than a KV cache leaves the session part-way, and no run starts on such a session.
    /// With `only`, those of the program's steps alone run, on what the chunk gives of the others' results.
    func run(_ name: String, _ chunks: [[String: Tensor]], keep: Bool, keeping: Set<String> = [], only: [Int]? = nil)
        throws -> [[String: Tensor]] {
        try intact()
        var changed = false
        do {
            return try steps(name, chunks, keep: keep, keeping: keeping, only: only, changed: &changed)
        } catch {
            if changed { leavePartWay(error) }
            throw error
        }
    }

    /// `run`'s steps; `changed` is set before the first of them that writes a state other than a KV cache.
    private func steps(_ name: String, _ chunks: [[String: Tensor]], keep: Bool, keeping: Set<String>,
                       only: [Int]? = nil, changed: inout Bool) throws -> [[String: Tensor]] {
        guard let program = bundle.programs[name] else { throw SolitonError.invalid("no step program \(name)") }
        try runtime.hold(eager(name).union(holding))
        let key = keep ? name : ([name] + keeping.sorted()).joined(separator: " needed for ")
        if staged[key] == nil {
            let made = keep ? Array(program.indices) : Stages.needed(program, kept: persistentNames.union(keeping))
            staged[key] = Stages.of(made.map { program[$0] }, persistent: persistentNames).map { $0.map { made[$0] } }
        }
        let stages = only.map { [$0] } ?? staged[key]!
        // Stages save loads and releases. With every function loaded and none to release, a run whose chunks' bindings
        // nothing keeps takes chunk after chunk instead, each in the last one's tensors and call sites.
        let called = stages.joined().compactMap { program[$0].function }
        let reuse = keep ? chunks.count == 1
            : keeping.isEmpty && !chunks.isEmpty && called.allSatisfy {
                runtime.host.loaded[$0] != nil && (runtime.residency == .all || bundle.functions[$0]?.load != .onDemand)
            }
        if reuse && chunks.count > 1 {
            return try chunks.flatMap {
                try steps(name, [$0], keep: keep, keeping: keeping, changed: &changed)
            }
        }
        var order: [(stage: Int, chunk: Int, step: Int)] = []
        for (n, group) in stages.enumerated() {
            for c in chunks.indices { order += group.map { (n, c, $0) } }
        }
        var last: [String: Int] = [:]
        for (n, group) in stages.enumerated() {
            for s in group { for b in program[s].footprint.reads { last[b] = n } }
        }
        var released = Set<Int>(), after: String? = nil
        for i in order.indices.reversed() where program[order[i].step].isPredict {
            let function = program[order[i].step].function
            if function != after, runtime.residency != .all, bundle.functions[function ?? ""]?.load == .onDemand {
                released.insert(i)
            }
            after = function
        }
        // The functions the run calls, in order, one entry per run of calls to the same function, and the step of
        // `order` where each such run of calls begins; nothing to load ahead once every one is loaded.
        var sequence: [String] = [], begins: [Int: Int] = [:]
        for (i, (_, _, s)) in order.enumerated() where program[s].isPredict && program[s].function != sequence.last {
            begins[i] = sequence.count
            sequence.append(program[s].function!)
        }
        if sequence.allSatisfy({ runtime.host.loaded[$0] != nil }) { begins = [:] }
        var local = keep ? chunks : chunks.map { $0.filter { last[$0.key] != nil || keeping.contains($0.key) } }
        if reuse { local[0] = (frames[key] ?? [:]).merging(chunks[0]) { $1 } }
        let unread = sampler.params.isGreedy && runtime.hostOverride == nil ? merges(of: name, program) : []
        var ready: [Call] = []                                  // calls made already, together with an earlier step's
        for (i, (n, c, s)) in order.enumerated() {
            let step = program[s]
            let results: [(String, Tensor)]
            do {
                if step.isPredict {
                    if let k = begins[i] {
                        try loadAhead(sequence, from: k)        // this function's load too, if none is in flight
                        try load(step.function!)
                        try loadAhead(sequence, from: k)
                    }
                    if ready.isEmpty && reuse && begins.isEmpty {       // one chunk, every function loaded
                        let steps = order[i...].lazy.map { program[$0.step] }
                        let n = Stages.together(steps, persistent: persistentNames)
                        if n > 1 {
                            ready = try steps.prefix(n).map { try call($0, program: name, local[c], cached: true) }
                            try run(ready)
                        }
                    }
                    results = ready.isEmpty ? try predict(step, program: name, &local[c], cached: reuse, changed: &changed)
                        : ready.removeFirst().results
                    if released.contains(i) { try runtime.host.release([step.function!]) }
                } else {
                    results = try host(step, &local[c], merges: !unread.contains(s))
                }
            } catch let e as SolitonError {
                throw e.within("component \(bundle.component): step \(s) of \(name) (\(step.function ?? step.op))")
            }
            for (b, r) in results {
                if snapshotBindings.contains(b) { changed = true }
                try assign(b, r, &local[c])
            }
            if !reuse && !keep && (i + 1 == order.count || order[i + 1].stage != n || order[i + 1].chunk != c) {
                for b in local[c].keys where (last[b] ?? -1) <= n && !keeping.contains(b) { local[c][b] = nil }
            }
        }
        if reuse {
            frames[key] = keep ? local[0] : local[0].filter { chunks[0][$0.key] == nil }
            if !keep { local[0] = [:] }                         // the tensors are the next chunk's, not the caller's
        }
        return local.map { $0.merging(persistent) { a, _ in a } }
    }

    /// A binding's tensor: the chunk's own, else the session's persistent one (allocated, zero, on first use, in its
    /// state's dtype and shape per layer at the session's capacity, on an IOSurface where it can be).
    func value(_ binding: String, _ local: [String: Tensor]) throws -> Tensor {
        if let t = local[binding] ?? persistent[binding] { return t }
        guard let spec = bundle.states.first(where: { $0.bindings.contains(binding) }) else {
            throw SolitonError.runtime("binding \(binding) has no value")
        }
        let dtype = try DType(manifest: spec.dtype), shape = spec.shape(capacity: capacity)
        if spec.owner != nil {                          // the owner's buffer, which a reset of this session leaves alone
            guard let tensor = try lender?.value(binding, [:]), tensor.shape == shape, tensor.dtype == dtype else {
                throw SolitonError.format("\(binding) is not a \(shape) cache of component \(spec.owner!)")
            }
            return tensor
        }
        let surface = dtype == .float16 && runtime.kvBuffers == .surface
        let tensor = try (surface ? Tensor.surface(shape) : nil) ?? Tensor(dtype, shape)
        tensor.isCarriedState = spec.kind != "kv"
        tensor.isCache = spec.kind == "kv"
        persistent[binding] = tensor
        return tensor
    }

    /// The tensor a call writes the next value of state `binding` to: the state's spare, made as the state's own on
    /// first use, or a new one, which `assign` copies, where the function returns another dtype or shape.
    func spare(_ binding: String, _ dtype: DType, _ shape: [Int]) throws -> Tensor {
        let state = try value(binding, [:])
        guard state.dtype == dtype, state.shape == shape else { return try Tensor(dtype, shape) }
        if let t = spares[binding] { return t }
        let t = try (state.isSurface ? Tensor.surface(shape) : nil) ?? Tensor(dtype, shape)
        t.isCarriedState = state.isCarriedState
        t.isCache = state.isCache
        spares[binding] = t
        return t
    }

    /// A step's result into the chunk's bindings, or into the persistent tensor it names (in place, or by exchanging
    /// it with the state's spare when the call wrote it there).
    func assign(_ binding: String, _ tensor: Tensor, _ local: inout [String: Tensor]) throws {
        guard persistentNames.contains(binding) else {
            local[binding] = tensor
            return
        }
        let target = try persistent[binding] ?? value(binding, [:])
        if target === tensor { return }
        if spares[binding] === tensor {
            spares[binding] = target
            persistent[binding] = tensor
            return
        }
        try target.ensureHostAccess()
        try tensor.ensureHostAccess()
        guard target.shape == tensor.shape else {
            throw SolitonError.runtime("a \(tensor.shape) result for state \(binding) of shape \(target.shape)")
        }
        if target.dtype == tensor.dtype {
            guard tensor.isContiguous else {
                for i in 0..<tensor.count { HostOps.store(target, i, tensor.float(at: i)) }
                return
            }
            target.pointer.copyMemory(from: tensor.pointer, byteCount: tensor.byteCount)
        } else {
            for i in 0..<tensor.count { HostOps.store(target, i, tensor.float(at: i)) }
        }
    }

    /// The output tensor a step keeps for `binding`, reused when it has the shape and dtype asked and is none of the
    /// step's arguments (a result bound to a state is written to a tensor of its own, then into the state's).
    func output(_ binding: String, _ dtype: DType, _ shape: [Int], _ local: [String: Tensor], besides args: [Tensor],
                surface: Bool = false, padded: Bool = false) throws -> Tensor {
        if !persistentNames.contains(binding), let t = local[binding], t.dtype == dtype, t.shape == shape,
           !args.contains(where: { $0 === t }) {
            return t
        }
        return try (surface && dtype == .float16 ? Tensor.surface(shape, padded: padded) : nil) ?? Tensor(dtype, shape)
    }

    /// The merges among a program's steps whose logits its `host.sample` steps alone read.
    private func merges(of name: String, _ program: [Step]) -> Set<Int> {
        if let known = deferrable[name] { return known }
        let found = Set(program.indices.filter { i in
            guard program[i].op == "host.logits_merge", let out = program[i].outputs.first else { return false }
            return !persistentNames.contains(out)
                && program.allSatisfy { $0.op == "host.sample" || !$0.footprint.reads.contains(out) }
        })
        deferrable[name] = found
        return found
    }

    /// Writes logits a run left in their shards.
    func merge(_ logits: Tensor) {
        guard let i = unmerged.firstIndex(where: { $0.logits === logits }) else { return }
        HostOps.logitsMerge(unmerged.remove(at: i).shards, logits)
    }

    func host(_ step: Step, _ local: inout [String: Tensor], merges: Bool = true) throws -> [(String, Tensor)] {
        let args = try step.inputs.map { try value($0, local) }
        if step.op == "host.sample", let logits = args.first, let i = unmerged.firstIndex(where: { $0.logits === logits }) {
            if let picked = Sampler.argmax(of: unmerged[i].shards) {
                let next = try output(step.outputs[0], .int32, [picked.count], local, besides: args)
                for (k, token) in picked.enumerated() { next.ints()[k] = token }
                return [(step.outputs[0], next)]
            }
            merge(logits)
        }
        for tensor in args { try tensor.ensureHostAccess() }
        if let results = try runtime.hostOverride?(self, step, args) { return Array(zip(step.outputs, results)) }
        let table = step.table.map { runtime.tables[$0] } ?? runtime.table
        let shapes = try HostOps.outputs(step.op, args, step.attrs, table: table)
        if step.namesOutputs && step.op != "host.kv_store" && shapes.count != step.outputs.count {
            throw SolitonError.format("\(step.op) gives \(shapes.count) outputs; the step binds \(step.outputs.count)")
        }
        let outputs = try zip(step.outputs + Array(repeating: "", count: max(0, shapes.count - step.outputs.count)),
                              shapes).map {
            // a KV cache's window is as a cache is: the device reads it where the host wrote it
            try output($0, $1.0, $1.1, local, besides: args,
                       surface: step.op == "host.kv_window" && runtime.kvBuffers == .surface)
        }
        if step.op == "host.logits_merge" {
            unmerged.removeAll { $0.logits === outputs[0] }
            if !merges {
                unmerged.append((outputs[0], args))
                return [(step.outputs[0], outputs[0])]
            }
        }
        let env = HostOps.Environment(table: table, given: local[Stages.given]) { [sampler] in sampler.draw($0) }
        let results = try HostOps.run(step.op, args, step.attrs, into: outputs, env)
        if step.namesOutputs && results.count != step.outputs.count {
            throw SolitonError.format("\(step.op) gives \(results.count) results; the step binds \(step.outputs.count)")
        }
        return Array(zip(step.outputs, results))
    }

    /// A `predict` step's outputs by binding: its function run by Core ML, on its package's MLState when it has Core ML
    /// states, which the call may have written even when it fails (`changed`).
    func predict(_ step: Step, program: String, _ local: inout [String: Tensor], cached: Bool, changed: inout Bool)
        throws -> [(String, Tensor)] {
        let call = try self.call(step, program: program, local, cached: cached)
        if call.state != nil { changed = true }
        try run([call])
        return call.results
    }

    /// A `predict` step's call, bound to its tensors.
    private struct Call {
        let key: String
        let site: CallSite
        let state: FunctionState?
        let results: [(String, Tensor)]
    }

    private func call(_ step: Step, program: String, _ local: [String: Tensor], cached: Bool) throws -> Call {
        let key = step.function!
        let (function, generation) = try load(key)
        let state = step.states.isEmpty ? nil : try mlState(key, step.states, function)
        var inputs: [String: Tensor] = [:], outputs: [String: Tensor] = [:], results: [(String, Tensor)] = []
        for p in step.namedInputs { inputs[p.port] = try value(p.binding, local) }
        for p in step.namedOutputs {
            guard let (dtype, shape) = function.outputs[p.port] else {
                throw SolitonError.runtime("\(key) has no output \(p.port)")
            }
            let tensor = try persistentNames.contains(p.binding) ? spare(p.binding, dtype, shape)
                : output(p.binding, dtype, shape, local, besides: Array(inputs.values),
                         surface: runtime.kvBuffers == .surface, padded: true)
            outputs[p.port] = tensor
            results.append((p.binding, tensor))
        }
        let tensors = step.namedInputs.map { inputs[$0.port]! } + step.namedOutputs.map { outputs[$0.port]! }
        let siteKey = SiteKey(program: program, step: step.index)
        let site: CallSite
        let bound = (sites[siteKey] ?? []).filter { $0.function == key && $0.generation == generation }
        if cached, let s = bound.first(where: { s in
            s.tensors.count == tensors.count && zip(s.tensors, tensors).allSatisfy { $0 === $1 }
        }) {
            site = s.site
        } else {
            site = try function.bind(inputs: inputs, outputs: outputs)
            if cached {
                let alternates = step.namedOutputs.contains { persistentNames.contains($0.binding) }
                sites[siteKey] = [Site(function: key, generation: generation, tensors: tensors, site: site)]
                    + bound.prefix(alternates ? 1 : 0)
            }
        }
        return Call(key: key, site: site, state: state, results: results)
    }

    /// Runs `calls`: one, or several that may run at once (`Stages.together`), as Core ML's do.
    private func run(_ calls: [Call]) throws {
        let intervals = calls.map {
            runtime.signposter.beginInterval("predict", id: runtime.signposter.makeSignpostID(), "\($0.key)")
        }
        let start = Clock.now()
        defer {
            predictNanos += Clock.now() - start
            stats.predictions += calls.count
            stats.kvHandOvers += calls.reduce(0) { $0 + $1.site.handOvers }
            for interval in intervals { runtime.signposter.endInterval("predict", interval) }
        }
        if calls.count > 1, let sites = calls.map(\.site) as? [CoreMLCallSite], sites.allSatisfy(\.conversions.isEmpty) {
            try CoreMLCallSite.run(sites)
        } else {
            for call in calls { try call.site.run(state: call.state) }
        }
    }

    /// The MLState of the states `bindings` in the function's package, made by the first function to use them: zero,
    /// or the values read out, by binding, when the function that made the previous one was released.
    func mlState(_ key: String, _ bindings: [String], _ function: LoadedFunction) throws -> FunctionState {
        let group = Group(package: String(key.prefix { $0 != "." }), bindings: bindings)
        var held: [String: Tensor] = [:]
        switch groups[group] {
        case .live(_, let state)?: return state
        case .host(_, let values)?: held = values
        case nil:
            let taken = Set(bindings).intersection(groups.keys.flatMap(\.bindings))
            if !taken.isEmpty {
                throw SolitonError.runtime("\(key) binds states \(taken.sorted()) that the session holds in another "
                                           + "group: they would start from zero")
            }
        }
        let ports = bundle.functions[key]?.states ?? []
        guard ports.count == bindings.count else {
            throw SolitonError.format("\(key) has \(ports.count) states; its step binds \(bindings.count)")
        }
        let state = try function.makeState()
        for (port, b) in zip(ports, bindings) { try state.write(port.name, from: held[b]) }
        groups[group] = .live(maker: key, state: state)
        return state
    }

    /// Before the functions `keys` are released: hold as host tensors, by binding, the states in the MLStates they
    /// made, and drop the call sites bound to them, which would keep their models loaded.
    func readOut(_ keys: Set<String>) throws {
        for (group, held) in groups {
            guard case .live(let maker, let state) = held, keys.contains(maker) else { continue }
            let ports = bundle.functions[maker]?.states ?? []
            var values: [String: Tensor] = [:]
            for (port, b) in zip(ports, group.bindings) {
                let tensor = try Tensor(DType(manifest: port.dtype), port.shape)
                try state.read(port.name, into: tensor)
                values[b] = tensor
            }
            groups[group] = .host(maker: maker, values: values)
        }
        sites = sites.filter { !$0.value.contains { keys.contains($0.function) } }
    }
}

extension Tensor {
    /// The tensor with every element `value`.
    func filled(_ value: Int32) -> Tensor {
        for i in 0..<count {
            if dtype == .int32 { ints()[i] = value } else { HostOps.store(self, i, Float(value)) }
        }
        return self
    }
}
