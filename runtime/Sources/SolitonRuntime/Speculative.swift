import Foundation

/// The functions a runtime holds between its sessions' steps, a speculative session's or, with `all`, every one's: a
/// load-time choice (`soliton_open_opts.resident`),
/// whose default is the set step 2.9 measured (ADR-047).
public enum SpeculativeResidency: Sendable, Equatable {
    /// The verify program's functions and the drafter's, in place of the decode program's: EXP-0056's set, which fits
    /// the 27B on 24 GB (17.6 GB by ADR-031's measure). A prompt's last token goes through verify (ADR-042).
    case verify
    /// The decode program's functions too: a prompt's last token goes through decode, as ABI 1 sends it (ADR-034),
    /// unless the caller's drafts go beside it, through verify.
    case verifyAndDecode
    /// Every function a run has loaded, until the runtime goes: no run releases another's, so a prompt after the first
    /// loads nothing. It takes the memory of every function's weights at once, which 24 GB does not give the 27B
    /// (EXP-0036). A speculative session's prompt ends as with `verifyAndDecode`.
    case all
}

/// Rows a target model put into its states, as its drafter reads them: their tokens from `position` on, and each
/// row's hidden row, a column of a (1, D, 1, S) tensor the target's program gave (`h_out`), valid during the call.
public struct TargetRows {
    public let position: Int
    public let tokens: [Int32]
    public let hidden: [(tensor: Tensor, column: Int)]

    public init(position: Int, tokens: [Int32], hidden: [(tensor: Tensor, column: Int)]) {
        self.position = position
        self.tokens = tokens
        self.hidden = hidden
    }
}

/// A drafter (ADR-042): it proposes the tokens that follow the target's, and the target's verify program checks them,
/// so that its proposals change the speed and never the text.
public protocol Drafter: AnyObject {
    /// How the token streams name it.
    var name: String { get }
    /// The functions of the target's bundle it holds between its proposals: the target's runs keep them loaded beside
    /// their own, and other sessions' runs release them. A drafter with a runtime of its own (outside the bundle)
    /// names none and releases its functions itself (`release`).
    var functions: Set<String> { get }
    /// Whether it reads the rows of a prompt that the target prefills; if not, the target computes no hidden rows for
    /// them, and `accept` is given only the rows of steps.
    var readsPrompt: Bool { get }
    /// The drafts a step asks it for at most, unless the caller says.
    var depth: Int { get }
    /// Every row forgotten, as a new session's.
    func reset() throws
    /// Its functions released (before the target prefills), or loaded ahead of its first proposal.
    func release() throws
    func prepare() throws
    /// Rows the target put into its states, in position order: a prompt's prefilled rows, or the rows a step accepted.
    func accept(_ rows: TargetRows) throws
    /// Up to `count` tokens to follow `token`, the token at `position`, after the last row the target holds.
    func propose(after token: Int32, at position: Int, count: Int) throws -> [Int32]
}

extension Drafter {
    public var readsPrompt: Bool { true }
    public var depth: Int { Speculation.defaultDepth }
}

/// A drafter's pair waiting for a call: its hidden row, copied or a column of a tensor valid during the call that hands
/// it over, and the token after it.
private struct Pair {
    enum Hidden {
        case copied([Float])
        case column(Tensor, Int)
    }

    let hidden: Hidden
    let next: Int32
}

/// The bundle's drafter component (the MTP head, ADR-045), run by its step programs on a session of its own. At its
/// position q it reads the target's hidden row at q and the token at q + 1, and predicts the token at q + 2; drafting
/// on, it reads its own hidden row. `extend_t<T>` takes up to S pairs and gives the first draft, `draft_t<T>` each
/// further one, and `prefill_t<T>`, where the component has it, more pairs in chunks. A row waits for the token that
/// follows it, and complete pairs wait until a proposal runs them, so that a step's rows go through one extend call;
/// more than S − 1 complete pairs (a prompt's) go through the prefill program (or extend calls, where the component has
/// none) as they arrive, read from the target's hidden rows where they lie. The drafter's KV columns past its last pair
/// are read by no call (its masks read the columns before a call's position) and written over by the next.
final class ProgramDrafter: Drafter {
    let session: Session
    let name: String
    let extend: String
    let draft: String
    let prefill: String?
    /// The extend program's rows (S) and the prefill program's.
    let rows: Int
    let prefillRows: Int?
    /// The hidden rows' width (D), from the port the programs bind to `h`.
    let width: Int
    /// The functions the drafter holds between its proposals: its extend and draft programs' eager ones.
    let functions: Set<String>
    /// The row waiting for its following token, and the complete pairs waiting for a call, from `start`.
    private var pending: (position: Int, hidden: [Float])?
    private var queue: [Pair] = []
    private var start = 0
    private let tokens: Tensor, position: Tensor, lengths: Tensor, hidden: Tensor
    private let token1: Tensor, hidden1: Tensor

    /// The binding a drafter program's hidden rows come in by, and the one a target or drafter program gives them by.
    static let hiddenIn = "h", hiddenOut = "h_out"

    init(session: Session) throws {
        self.session = session
        let bundle = session.bundle
        name = bundle.component
        extend = session.programName("extend")
        draft = session.programName("draft")
        guard let extendSteps = bundle.programs[extend], let draftSteps = bundle.programs[draft] else {
            throw SolitonError.format("drafter component \(name) has no step programs \(extend) and \(draft)")
        }
        let prefillName = session.programName("prefill")
        prefill = bundle.programs[prefillName] == nil ? nil : prefillName
        guard let s = Session.rows(extendSteps), s >= 1, Session.rows(draftSteps) == 1 else {
            throw SolitonError.format("drafter component \(name): \(extend) or \(draft) gives no rows, or \(draft) more "
                                      + "than one")
        }
        rows = s
        prefillRows = prefill.flatMap { bundle.programs[$0] }.flatMap(Session.rows)
        guard let port = extendSteps.lazy.compactMap({ step -> TensorPort? in
            guard step.isPredict, let p = step.namedInputs.first(where: { $0.binding == ProgramDrafter.hiddenIn })
            else { return nil }
            return bundle.functions[step.function!]?.inputs.first { $0.name == p.port }
        }).first, port.shape.count == 4, port.shape[3] == s else {
            throw SolitonError.format("drafter component \(name): \(extend) reads no hidden rows (1, D, 1, \(s)) as "
                                      + "\(ProgramDrafter.hiddenIn)")
        }
        width = port.shape[1]
        let dtype = try DType(manifest: port.dtype)
        functions = session.eager(extend).union(session.eager(draft))
        tokens = try Tensor(.int32, [s])
        position = try Tensor(.int32, [])
        lengths = try Tensor(.int32, [1])
        hidden = try Tensor(dtype, [1, width, 1, s])
        token1 = try Tensor(.int32, [1])
        hidden1 = try Tensor(dtype, [1, width, 1, 1])
        session.holding = functions
    }

    func reset() throws {
        try session.reset()
        pending = nil
        queue = []
        start = 0
    }

    func release() throws {
        session.holding = []
        try session.runtime.hold([])
    }

    func prepare() throws {
        session.holding = functions
        try session.prepare(extend)
        try session.prepare(draft)
    }

    /// Column `column` of a (1, D, 1, S) tensor.
    func column(_ t: Tensor, _ column: Int) throws -> [Float] {
        try check(t, column)
        let s = t.shape[3]
        return (0..<width).map { t.float(at: $0 * s + column) }
    }

    func check(_ t: Tensor, _ column: Int) throws {
        guard t.shape.count == 4, t.shape[1] == width, column >= 0, column < t.shape[3] else {
            throw SolitonError.runtime("drafter \(name): hidden rows \(t.shape) where (1, \(width), 1, S) and a column "
                                       + "below S are expected (column \(column))")
        }
        try t.ensureHostAccess()
    }

    /// A pair's hidden row into column `column` of the (1, D, 1, S) tensor `t`.
    private func put(_ hidden: Pair.Hidden, into t: Tensor, column: Int) throws {
        let s = t.shape[3]
        switch hidden {
        case .copied(let values):
            for (d, v) in values.enumerated() { HostOps.store(t, d * s + column, v) }
        case .column(let source, let c):
            try check(source, c)
            let w = source.shape[3]
            if source.dtype == .float16 && t.dtype == .float16 {
                let src = source.halves(), dst = t.halves()
                for d in 0..<width { dst[d * t.rowStride + column] = src[d * source.rowStride + c] }
            } else {
                for d in 0..<width { HostOps.store(t, d * s + column, source.float(at: d * w + c)) }
            }
        }
    }

    private func copied(_ pair: Pair) throws -> Pair {
        if case .column(let t, let c) = pair.hidden { return Pair(hidden: .copied(try column(t, c)), next: pair.next) }
        return pair
    }

    func accept(_ rows: TargetRows) throws {
        guard !rows.tokens.isEmpty else { return }
        guard rows.hidden.count == rows.tokens.count else {
            throw SolitonError.runtime("drafter \(name): \(rows.tokens.count) rows with \(rows.hidden.count) hidden rows")
        }
        let end = pending.map { $0.position + 1 } ?? (queue.isEmpty ? rows.position : start + queue.count)
        guard rows.position == end else {
            throw SolitonError.runtime("drafter \(name): rows from position \(rows.position), after rows that end at "
                                       + "\(end)")
        }
        if queue.isEmpty { start = pending?.position ?? rows.position }
        var pairs = queue
        if let p = pending { pairs.append(Pair(hidden: .copied(p.hidden), next: rows.tokens[0])) }
        for i in 0..<(rows.tokens.count - 1) {
            pairs.append(Pair(hidden: .column(rows.hidden[i].tensor, rows.hidden[i].column), next: rows.tokens[i + 1]))
        }
        let last = rows.hidden[rows.hidden.count - 1]
        pending = (rows.position + rows.tokens.count - 1, try column(last.tensor, last.column))
        if pairs.count > self.rows - 1 {
            try run(pairs)
            start += pairs.count
            queue = []
        } else {
            queue = try pairs.map(copied)
        }
    }

    /// `pairs` from `start` through the prefill program, or extend calls where the component has none; each chunk's
    /// hidden rows copied from where they lie.
    private func run(_ pairs: [Pair]) throws {
        if let prefill, let s = prefillRows {
            var chunks: [[String: Tensor]] = []
            for c in stride(from: 0, to: pairs.count, by: s) {
                let part = pairs[c..<min(c + s, pairs.count)]
                let t = try Tensor(.int32, [s]), h = try Tensor(hidden.dtype, [1, width, 1, s])
                for (i, pair) in part.enumerated() {
                    t.ints()[i] = pair.next
                    try put(pair.hidden, into: h, column: i)
                }
                chunks.append(["tokens": t, "position": try session.scalar(start + c),
                               "lengths": try Tensor(.int32, [1]).filled(Int32(part.count)), ProgramDrafter.hiddenIn: h])
            }
            _ = try session.run(prefill, chunks, keep: false)
        } else {
            for c in stride(from: 0, to: pairs.count, by: rows) {
                _ = try run(extend: Array(pairs[c..<min(c + rows, pairs.count)]), at: start + c)
            }
        }
    }

    /// One extend call over `pairs` at `at`: its bindings.
    private func run(extend pairs: [Pair], at: Int) throws -> [String: Tensor] {
        for i in 0..<rows {
            tokens.ints()[i] = i < pairs.count ? pairs[i].next : 0
            try put(i < pairs.count ? pairs[i].hidden : .copied([Float](repeating: 0, count: width)), into: hidden,
                    column: i)
        }
        position.ints()[0] = Int32(at)
        lengths.ints()[0] = Int32(pairs.count)
        return try session.run(extend, [["tokens": tokens, "position": position, "lengths": lengths,
                                         ProgramDrafter.hiddenIn: hidden]], keep: true)[0]
    }

    func propose(after token: Int32, at position: Int, count: Int) throws -> [Int32] {
        if let p = pending {
            guard p.position + 1 == position else {
                throw SolitonError.runtime("drafter \(name): a proposal at position \(position) after a row at "
                                           + "\(p.position)")
            }
            if queue.isEmpty { start = p.position }
            queue.append(Pair(hidden: .copied(p.hidden), next: token))
            pending = nil
        }
        guard count > 0, !queue.isEmpty else { return [] }   // with none asked, the pairs wait for the next proposal
        guard start + queue.count == position else {
            throw SolitonError.runtime("drafter \(name): a proposal at position \(position) after pairs that end at "
                                       + "\(start + queue.count)")
        }
        session.holding = functions
        if queue.count > rows {
            let head = Array(queue.prefix(queue.count - rows))
            queue.removeFirst(head.count)
            try run(head)
            start += head.count
        }
        let n = queue.count
        let out = try run(extend: queue, at: start)
        start += n
        queue = []
        guard let next = out["next_token"], next.count >= n, let h = out[ProgramDrafter.hiddenOut] else {
            throw SolitonError.runtime("drafter \(name): \(extend) gives no next tokens for its rows or no hidden rows")
        }
        var drafts = [next.ints()[n - 1]]
        try put(.column(h, n - 1), into: hidden1, column: 0)
        // the last pair, at position − 1, predicted the token at position + 1; draft k reads it at position − 1 + k
        for k in 1..<count {
            token1.ints()[0] = drafts[k - 1]
            self.position.ints()[0] = Int32(position - 1 + k)
            let o = try session.run(draft, [["tokens": token1, "position": self.position,
                                             ProgramDrafter.hiddenIn: hidden1]], keep: true)[0]
            guard let t = o["next_token"], t.count >= 1, let h = o[ProgramDrafter.hiddenOut] else {
                throw SolitonError.runtime("drafter \(name): \(draft) gives no next token or no hidden row")
            }
            drafts.append(t.ints()[0])
            try put(.column(h, 0), into: hidden1, column: 0)
        }
        return drafts
    }
}

/// A drafter component of the bundle that keeps no caches of its own: its programs read the target's KV caches, up to
/// the last row the target holds, and that row's hidden row. `extend_t<T>` takes that hidden row and the token after it
/// and gives the first draft; `draft_t<T>`, each further one from the draft before it and the drafter's own hidden row.
/// Every call of a proposal is made at the position of the target's last row, as the caches have no later one. So only
/// the last row the target accepts matters to it, and it reads nothing of a prompt but the caches.
final class CacheDrafter: Drafter {
    let session: Session
    let name: String
    let extend: String
    let draft: String
    let functions: Set<String>
    let readsPrompt = false
    let depth = 4
    /// The position of the target's last row, whose hidden row `hidden` holds.
    private var last: Int?
    private let tokens: Tensor, position: Tensor, hidden: Tensor, own: Tensor

    init(session: Session) throws {
        self.session = session
        let bundle = session.bundle
        name = bundle.component
        extend = session.programName("extend")
        draft = session.programName("draft")
        func row(_ program: String) throws -> Tensor {
            guard let steps = bundle.programs[program], Session.rows(steps) == 1 else {
                throw SolitonError.format("drafter component \(bundle.component) has no step program \(program) of one row")
            }
            guard let port = steps.lazy.compactMap({ step -> TensorPort? in
                guard step.isPredict, let p = step.namedInputs.first(where: { $0.binding == ProgramDrafter.hiddenIn })
                else { return nil }
                return bundle.functions[step.function!]?.inputs.first { $0.name == p.port }
            }).first, port.shape.count == 4, port.shape[0] == 1, port.shape[2] == 1, port.shape[3] == 1 else {
                throw SolitonError.format("drafter component \(bundle.component): \(program) reads no hidden row "
                                          + "(1, D, 1, 1) as \(ProgramDrafter.hiddenIn)")
            }
            return try Tensor(DType(manifest: port.dtype), port.shape)
        }
        hidden = try row(extend)
        own = try row(draft)
        functions = session.eager(extend).union(session.eager(draft))
        tokens = try Tensor(.int32, [1])
        position = try Tensor(.int32, [])
        session.holding = functions
    }

    func reset() throws {
        try session.reset()
        last = nil
    }

    func release() throws {
        session.holding = []
        try session.runtime.hold([])
    }

    func prepare() throws {
        session.holding = functions
        try session.prepare(extend)
        try session.prepare(draft)
    }

    /// Column `column` of the hidden rows `rows` into `row`.
    private func take(_ rows: Tensor, _ column: Int, into row: Tensor) throws {
        guard rows.shape.count == 4, rows.shape[1] == row.count, column >= 0, column < rows.shape[3] else {
            throw SolitonError.runtime("drafter \(name): hidden rows \(rows.shape) where (1, \(row.count), 1, S) and a "
                                       + "column below S are expected (column \(column))")
        }
        try rows.ensureHostAccess()
        let s = rows.shape[3]
        for d in 0..<row.count { HostOps.store(row, d, rows.float(at: d * s + column)) }
    }

    func accept(_ rows: TargetRows) throws {
        guard let row = rows.hidden.last else { return }
        try take(row.tensor, row.column, into: hidden)
        last = rows.position + rows.hidden.count - 1
    }

    func propose(after token: Int32, at position: Int, count: Int) throws -> [Int32] {
        guard count > 0 else { return [] }
        guard let last, last + 1 == position else {
            throw SolitonError.runtime("drafter \(name): a proposal at position \(position) after a row at "
                                       + "\(last.map(String.init) ?? "no position")")
        }
        session.holding = functions
        self.position.ints()[0] = Int32(last)
        var drafts: [Int32] = []
        for k in 0..<count {
            let program = k == 0 ? extend : draft
            tokens.ints()[0] = drafts.last ?? token
            let out = try session.run(program, [["tokens": tokens, "position": self.position,
                                                 ProgramDrafter.hiddenIn: k == 0 ? hidden : own]], keep: true)[0]
            guard let next = out["next_token"], next.count == 1, let h = out[ProgramDrafter.hiddenOut] else {
                throw SolitonError.runtime("drafter \(name): \(program) gives no next token or no hidden row")
            }
            drafts.append(next.ints()[0])
            if k + 1 < count { try take(h, 0, into: own) }
        }
        return drafts
    }
}

/// Where a speculative session's drafts come from.
public enum DrafterSource {
    /// The caller's, given to each step.
    case caller
    /// The drafter component the bundle's `speculative` pipeline names (`ProgramDrafter`, or `CacheDrafter` where it
    /// reads the target's KV caches).
    case bundle
    /// A drafter of the caller's choosing (a drafter bundle of its own, later).
    case custom(Drafter)
}

/// The speculative driver (ADR-042, ADR-048): a greedy session of a component with a verify program, whose steps
/// verify a token and the drafts that follow it in one call of the verify program and emit the drafts its greedy
/// choices accept and its choice after them. Every token it emits is the verifier's greedy choice given the tokens
/// before it. A rejected draft is rolled back by step 2.9's mechanism (iii) [E:EXP-0057]: the states other than the KV
/// caches (the DeltaNet states) are copied to a snapshot before a step with drafts while they hold exactly the emitted
/// tokens, and after a step that rejects one, the next step puts the snapshot back and replays the accepted rows since
/// it in its own call, before its token and drafts; the KV columns rejected rows wrote lie past the position of every
/// later call, whose mask does not read them and whose stores write over them. A component whose states are KV caches
/// alone has nothing to put back or replay. A step with rows to replay verifies as
/// many drafts as fit in the verify program's rows beside them. A step ends at a token of `stop`: the drafts its call
/// verified after one are rolled back the same way, so that a caller who stops there leaves the states as plain
/// decoding to that token would.
public final class Speculation {
    public let session: Session
    public let drafter: Drafter?
    /// The drafts a step verifies at most.
    public let depth: Int
    let verify: String
    /// The verify program's rows (S).
    let rows: Int
    /// The decode program, when the runtime holds it resident (`verifyAndDecode`): a prompt's last token goes through it.
    let decode: String?
    /// The functions the session holds between steps: the target's resident set and the drafter's functions.
    let resident: Set<String>
    let snapshot = StateSnapshot()
    /// The tokens of the rows the states hold past the snapshot that the next step replays.
    public private(set) var replay: [Int32] = []
    /// Whether the next step takes a prompt's last token (none has run since the session began, reset or prefilled).
    private var fresh = true
    /// The last step's rows of logits, row `row` on of its `(S, V)` tensor, one per emitted token.
    public var logits: (tensor: Tensor, row: Int, count: Int)? {
        if let emitted { session.merge(emitted.tensor) }
        return emitted
    }
    private var emitted: (tensor: Tensor, row: Int, count: Int)?
    /// The tokens of the last verify call's rows that the states hold, from `position`, and the hidden rows it gave for
    /// them, from column `column`, until the next call: what the drafter needs of a row the session goes back to.
    private var held: (position: Int, tokens: [Int32], hidden: Tensor, column: Int)?
    /// The last token the last step emitted.
    public private(set) var lastToken: Int32?
    /// The tokens a step ends at (none by default): one the verifier chooses is the last the step emits, and a draft
    /// after it is not accepted, however right. A reset keeps them.
    public var stop: Set<Int32> = []
    private let tokens: Tensor, position: Tensor, lengths: Tensor

    /// The starting depth S-1 chose [E:EXP-0051], of a drafter that does not say its own and of a caller's drafts.
    public static let defaultDepth = 3

    /// A speculative driver over `session`, its drafts from `drafter`, verifying at most `depth` drafts a step (0: the
    /// drafter's own depth: 4 for one that reads the target's caches, else 3). Refused unless the session is greedy,
    /// prefills by the prefill program, and its component has a verify program at its capacity (and a decode program,
    /// when the runtime holds it resident).
    public init(session: Session, drafter source: DrafterSource, depth: Int = 0) throws {
        guard session.sampler.params.isGreedy else {
            throw SolitonError.invalid("the speculative driver runs greedy sessions only (ADR-042); a sampling session "
                                       + "decodes with the autoregressive driver")
        }
        guard session.route == .program else {
            throw SolitonError.invalid("a speculative session prefills by the prefill program, not by decode steps")
        }
        self.session = session
        verify = session.programName("verify")
        guard let steps = session.bundle.programs[verify], let s = Session.rows(steps), s >= 2 else {
            throw SolitonError.invalid("component \(session.bundle.component) has no verify program \(verify) of two "
                                       + "rows or more: it cannot speculate")
        }
        rows = s
        guard depth >= 0, depth <= s - 1 else {
            throw SolitonError.invalid("a depth of \(depth): \(verify) verifies a token and at most \(s - 1) drafts")
        }
        var resident = session.eager(verify)
        if session.runtime.residency != .verify {
            let name = session.programName("decode")
            guard session.bundle.programs[name] != nil else {
                throw SolitonError.invalid("the runtime holds the decode program resident, and the component has no "
                                           + "\(name)")
            }
            decode = name
            resident.formUnion(session.eager(name))
        } else {
            decode = nil
        }
        switch source {
        case .caller:
            drafter = nil
        case .bundle:
            let runtime = try session.runtime.drafter()
            drafter = runtime.bundle.borrowed.isEmpty
                ? try ProgramDrafter(session: runtime.session(capacity: session.capacity))
                : try CacheDrafter(session: runtime.session(capacity: session.capacity, lender: session))
        case .custom(let custom):
            drafter = custom
        }
        self.depth = depth == 0 ? min(drafter?.depth ?? Speculation.defaultDepth, s - 1) : depth
        self.resident = resident.union(drafter?.functions ?? [])
        tokens = try Tensor(.int32, [s])
        position = try Tensor(.int32, [])
        lengths = try Tensor(.int32, [1])
        session.holding = self.resident
    }

    var lock: NSRecursiveLock { session.runtime.lock }

    /// The resident set loaded, every other function released: the verify program's functions in the order it calls
    /// them (and the decode program's, when resident), then the drafter's.
    public func prepare() throws {
        lock.lock()
        defer { lock.unlock() }
        session.holding = resident
        try session.prepare(verify)
        if let decode { try session.prepare(decode) }
        try drafter?.prepare()
    }

    /// `ids` into the states after the rows a step left to replay: by the prefill program (its functions alone
    /// resident, the target's and the drafter's released, as ADR-035 asks), or by verify calls where the component has
    /// none; the drafter takes their hidden rows. The next step takes a prompt's last token. A prefill refused for the
    /// KV capacity changes nothing; one that fails otherwise leaves the session part-way, and every step and prefill
    /// is refused until a reset. `rows` are the rows of the prompt's placeholder tokens (`Session.prefill`).
    public func prefill(_ ids: [Int32], rows: Tensor? = nil) throws {
        lock.lock()
        defer { lock.unlock() }
        try session.intact()
        try session.room(ids.count)
        if let rows { try session.check(rows, for: ids, of: session.programName("prefill")) }
        do {
            try fill(ids, given: rows)
        } catch {
            session.leavePartWay(error)
            throw error
        }
    }

    /// A prefill past its checks.
    func fill(_ ids: [Int32], given: Tensor? = nil) throws {
        try settle()
        emitted = nil
        held = nil
        lastToken = nil
        fresh = true
        guard !ids.isEmpty else { return }
        let start = Clock.now(), first = session.position
        defer { session.stats.lastPrefillNanos = Clock.now() - start }
        let name = session.programName("prefill")
        if let program = session.bundle.programs[name] {
            try drafter?.release()
            session.holding = []
            defer { session.holding = resident }
            let reader = drafter.flatMap { $0.readsPrompt ? $0 : nil }
            let chunks = try session.byProgram(name, program, ids, keeping: reader == nil ? [] : [ProgramDrafter.hiddenOut],
                                               given: given)
            guard let drafter = reader else { return }
            var hidden: [(tensor: Tensor, column: Int)] = []
            for chunk in chunks {
                guard let h = chunk.values[ProgramDrafter.hiddenOut] else {
                    throw SolitonError.runtime("\(name) gives no hidden rows (\(ProgramDrafter.hiddenOut)) for the drafter")
                }
                hidden += (0..<chunk.tokens.count).map { (h, $0) }
            }
            try drafter.accept(TargetRows(position: first, tokens: ids, hidden: hidden))
        } else {
            var hidden: [(tensor: Tensor, column: Int)] = []
            for c in stride(from: 0, to: ids.count, by: rows) {
                let part = Array(ids[c..<min(c + rows, ids.count)])
                let out = try run(part, at: first + c)
                session.stats.prefillTokens += part.count
                session.position = first + c + part.count
                if drafter != nil {                             // the call's tensors are the next call's: copied
                    guard let h = out[ProgramDrafter.hiddenOut] else {
                        throw SolitonError.runtime("\(verify) gives no hidden rows (\(ProgramDrafter.hiddenOut))")
                    }
                    let copy = try Tensor(h.dtype, h.shape).copy(from: h)
                    hidden += part.indices.map { (copy, $0) }
                }
            }
            try drafter?.accept(TargetRows(position: first, tokens: ids, hidden: hidden))
        }
    }

    /// The whole of a prompt into the states in as few calls as the programs allow, and the tokens after it: the
    /// drafts accepted of those the prefill's last chunk has spare rows for, and the token after them; nil, with
    /// nothing done but rows replayed, where they allow no fewer.
    func whole(_ ids: [Int32], _ given: Tensor?, _ drafts: [Int32]) throws -> [Int32]? {
        try settle()
        held = nil
        let start = Clock.now(), p = session.position + ids.count - 1
        let drafts = Array(drafts.prefix(session.spareRows(after: ids.count)))
        let name = drafts.isEmpty ? decode ?? verify : verify
        session.holding = resident
        let asked = drafter == nil ? [] : [ProgramDrafter.hiddenOut]
        guard let out = try session.read(ids, drafts: drafts, given: given, to: name,
                                         keeping: Set(["logits", "next_token"] + asked)) else { return nil }
        guard let next = out["next_token"], next.count > drafts.count, let l = out["logits"], l.dtype == .float32 else {
            throw SolitonError.runtime("\(name) gives no float32 logits and next tokens")
        }
        let a = accepted(drafts, next, 0)
        session.position = p + a + 1
        if let drafter {
            guard let h = out[ProgramDrafter.hiddenOut] else {
                throw SolitonError.runtime("\(name) gives no hidden rows (\(ProgramDrafter.hiddenOut)) for the drafter")
            }
            let read = [ids.last!] + drafts[0..<a]
            try drafter.accept(TargetRows(position: p, tokens: read, hidden: read.indices.map { (h, $0) }))
            if name == verify { held = (p, read, h, 0) }
        }
        fresh = false
        if name != verify { _ = try session.took(out, of: name) }
        emitted = (l, 0, a + 1)
        lastToken = next.ints()[a]
        session.stats.lastPrefillNanos = Clock.now() - start
        session.stats.speculativeSteps += 1
        session.stats.draftedTokens += drafts.count
        session.stats.acceptedTokens += a
        session.stats.emittedTokens += a + 1
        return Array(drafts[0..<a]) + [next.ints()[a]]
    }

    /// How many of `drafts`, verified in the rows after row `row`, the verifier's choices `next` accept: those it chose
    /// too, up to the first token of `stop`, which it then emits as its own choice.
    private func accepted(_ drafts: [Int32], _ next: Tensor, _ row: Int) -> Int {
        var a = 0
        while a < drafts.count && drafts[a] == next.ints()[row + a] && !stop.contains(drafts[a]) { a += 1 }
        return a
    }

    /// One call of the verify program over `tokens` (1 to S rows, the rest padding) at `at`: its bindings, valid until
    /// its next call.
    func run(_ rowTokens: [Int32], at: Int) throws -> [String: Tensor] {
        for i in 0..<rows { tokens.ints()[i] = i < rowTokens.count ? rowTokens[i] : 0 }
        position.ints()[0] = Int32(at)
        lengths.ints()[0] = Int32(rowTokens.count)
        let out = try session.run(verify, [["tokens": tokens, "position": position, "lengths": lengths]], keep: true)[0]
        guard let next = out["next_token"], next.count == rows, let l = out["logits"], l.dtype == .float32,
              l.shape.count == 2, l.shape[0] == rows else {
            throw SolitonError.runtime("\(verify) gives no float32 logits and next tokens for its \(rows) rows")
        }
        return out
    }

    /// The rows a step left to replay put into the states by a call of their own, from the snapshot.
    func settle() throws {
        guard !replay.isEmpty else { return }
        let p = session.position
        try session.restore(snapshot)
        session.stats.restores += 1
        guard snapshot.position + replay.count == p else {
            throw SolitonError.runtime("the snapshot at \(snapshot.position) and \(replay.count) rows to replay do not "
                                       + "reach position \(p)")
        }
        _ = try run(replay, at: snapshot.position)
        session.stats.replayedRows += replay.count
        session.position = p
        replay = []
    }

    /// One step from `token`, the token at the session's position: the drafts (the drafter's, or `given`, the caller's:
    /// as many as the step can verify, at most the depth and `limit` − 1) verified in one call after the rows to
    /// replay; returns the drafts accepted and the verifier's greedy choice after them, at most `limit` tokens, and
    /// advances the position past `token` and the accepted drafts. A draft the verifier chose that is a token of
    /// `stop` is accepted as the step's last token: the drafts after it are rejected. A prompt's last token's step
    /// (the first after a prefill, a reset or the session's start) verifies the caller's drafts beside it, as any other
    /// step does. The bundle's drafter proposes none for it (ADR-047). With no draft to verify, the token goes through
    /// verify with one live row, or through decode when the decode program is resident. A step refused for its
    /// arguments or the KV capacity changes nothing; one that fails otherwise leaves the session part-way, and every
    /// step and prefill is refused until a reset.
    public func step(_ token: Int32, drafts given: [Int32]? = nil, limit: Int = .max) throws -> [Int32] {
        lock.lock()
        defer { lock.unlock() }
        if drafter != nil, let given, !given.isEmpty {
            throw SolitonError.invalid("this session's drafts are its drafter's; it takes none from the caller")
        }
        guard limit >= 1 else { throw SolitonError.invalid("a step that may emit \(limit) tokens") }
        try session.intact()
        try session.room(1)
        do {
            return try emit(token, given, limit, most: depth)
        } catch {
            session.leavePartWay(error)
            throw error
        }
    }

    /// A step past its checks, of at most `most` drafts. A prompt's last token takes the caller's, whoever drafts.
    func emit(_ token: Int32, _ given: [Int32]?, _ limit: Int, most: Int) throws -> [Int32] {
        let start = Clock.now()
        self.emitted = nil
        lastToken = nil
        held = nil
        let p = session.position
        defer { session.stats.lastSpeculateNanos = Clock.now() - start }
        session.holding = resident
        let off = replay.count
        let room = (session.capacity ?? Int.max) - p - 1
        var count = max(0, min(most, rows - 1 - off, room, limit - 1))
        if fresh { count = min(count, given?.count ?? 0) }                        // the drafter's: none (ADR-047)
        if fresh, count == 0, let decode {
            fresh = false
            let (l, next) = try session.step(token)
            if let drafter {
                guard let h = session.frames[decode]?[ProgramDrafter.hiddenOut] else {
                    throw SolitonError.runtime("\(decode) gives no hidden rows (\(ProgramDrafter.hiddenOut))")
                }
                try drafter.accept(TargetRows(position: p, tokens: [token], hidden: [(h, 0)]))
            }
            self.emitted = (l, 0, 1)
            lastToken = next
            session.stats.speculativeSteps += 1
            session.stats.emittedTokens += 1
            return [next]
        }
        let own = fresh && count > 0
        fresh = false
        var drafts: [Int32]
        if let drafter, !own {
            let t0 = Clock.now()
            drafts = Array(try drafter.propose(after: token, at: p, count: count).prefix(count))
            session.stats.draftNanos += Clock.now() - t0
        } else {
            drafts = Array((given ?? []).prefix(count))
        }
        if off > 0 {
            try session.restore(snapshot)
            session.stats.restores += 1
            guard snapshot.position + off == p else {
                throw SolitonError.runtime("the snapshot at \(snapshot.position) and \(off) rows to replay do not reach "
                                           + "position \(p)")
            }
        } else if !drafts.isEmpty && !session.snapshotBindings.isEmpty {
            try session.snapshot(into: snapshot)
            session.stats.snapshots += 1
        }
        let callRows = replay + [token] + drafts
        let at = p - off
        let out = try run(callRows, at: at)
        let next = out["next_token"]!, a = accepted(drafts, next, off)
        let emitted = Array(drafts[0..<a]) + [next.ints()[off + a]]
        session.stats.replayedRows += off
        replay = a == drafts.count || session.snapshotBindings.isEmpty ? [] : Array(callRows[0...(off + a)])
        session.position = p + a + 1
        if let drafter {
            guard let h = out[ProgramDrafter.hiddenOut] else {
                throw SolitonError.runtime("\(verify) gives no hidden rows (\(ProgramDrafter.hiddenOut)) for the drafter")
            }
            let read = [token] + drafts[0..<a]
            try drafter.accept(TargetRows(position: p, tokens: read, hidden: read.indices.map { (h, off + $0) }))
            held = (p, read, h, off)
        }
        self.emitted = (out["logits"]!, off, a + 1)
        lastToken = emitted.last
        session.stats.speculativeSteps += 1
        session.stats.draftedTokens += drafts.count
        session.stats.acceptedTokens += a
        session.stats.emittedTokens += emitted.count
        return emitted
    }

    /// Whether the session can go back (`rewind`): where its states do (`Session.rewinds`), and its drafter, if any,
    /// holds nothing of the target's rows but the last one.
    public var rewinds: Bool { session.rewinds && drafter?.readsPrompt != true }

    /// `Session.rewind` with the drafter. It goes on from the row before `position`: at once where that is a row of
    /// the last step's (or of a prompt's with drafts), whose hidden row the verify call still holds, else after the
    /// next step, which drafts nothing of its own, as after a prefill.
    public func rewind(to position: Int) throws {
        lock.lock()
        defer { lock.unlock() }
        guard rewinds || !session.rewinds else {
            throw SolitonError.invalid("the session's drafter has caches of its own, which do not go back to an "
                                       + "earlier position")
        }
        let before = session.position
        try session.rewind(to: position)
        guard position < before else { return }
        emitted = nil
        lastToken = nil
        fresh = true
        guard let drafter, let held, held.tokens.indices.contains(position - 1 - held.position) else { return }
        let i = position - 1 - held.position
        do {
            try drafter.accept(TargetRows(position: position - 1, tokens: [held.tokens[i]],
                                          hidden: [(held.hidden, held.column + i)]))
            fresh = false
        } catch {
            session.leavePartWay(error)
            throw error
        }
    }

    /// Every state zeroed, the sampler's stream and the drafter as new, at position 0.
    public func reset() throws {
        lock.lock()
        defer { lock.unlock() }
        try session.reset()
        try drafter?.reset()
        replay = []
        held = nil
        fresh = true
        emitted = nil
        lastToken = nil
        session.holding = resident
    }

    /// `prompt` prefilled but its last token, which the steps take and continue from, until `maxTokens` tokens (no
    /// step emits past them) or a token of `stop` or of the driver's own stop tokens, kept as the last: its step ends
    /// at it, so the states hold the tokens before it and no more, as plain decoding's do.
    public func generate(_ prompt: [Int32], maxTokens: Int, stop: Set<Int32> = []) throws -> [Int32] {
        guard let last = prompt.last else { throw SolitonError.invalid("an empty prompt") }
        let own = self.stop
        self.stop = own.union(stop)
        defer { self.stop = own }
        try prefill(Array(prompt.dropLast()))
        var token = last, out: [Int32] = []
        while out.count < maxTokens {
            out += try step(token, limit: maxTokens - out.count)
            token = out.last!
            if self.stop.contains(token) { break }
        }
        return out
    }
}
