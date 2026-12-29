import Foundation

/// How a program of one row or a few (decode, verify) goes on from a prompt's last row, once the prefill program's
/// calls have run it: the prefill's calls are the program's first ones at more rows, functions of the same packages with
/// the same ports, so what they return in the row's column is what those calls would, and only the program's later
/// steps are left to run. Their rounding differs, as any prefilled row's does from a decoded one's.
struct Continuation {
    /// The steps of the program left to run, in order.
    let steps: [Int]
    /// The functions the prefill's run calls.
    let read: [String]
    /// What the program's first calls return that those steps read: the prefill's binding, and the program's with its
    /// function and port.
    let taken: [(from: String, to: String, function: String, port: String)]

    /// How `program` goes on from the calls `prefill` runs; nil where it cannot: other calls first, or a later step that
    /// writes a state the prefill left unwritten.
    init?(from prefill: [Step], to program: [Step], persistent: Set<String>, keeping: Set<String>) {
        func package(_ step: Step) -> Substring { step.function!.prefix { $0 != "." } }
        let read = prefill.filter(\.isPredict), calls = program.filter(\.isPredict)
        guard !read.isEmpty, calls.count >= read.count,
              zip(read, calls).allSatisfy({ package($0) == package($1) && $0.states.isEmpty && $1.states.isEmpty })
        else { return nil }
        var sources: [String: (from: String, function: String, port: String)] = [:]
        for (a, b) in zip(read, calls) {
            let given = Dictionary(a.namedOutputs.map { ($0.port, $0.binding) }) { x, _ in x }
            for p in b.namedOutputs {
                guard let from = given[p.port] else { return nil }
                sources[p.binding] = (from, b.function!, p.port)
            }
        }
        let done = Set(calls.prefix(read.count).map(\.index))
        var live = keeping, steps: [Int] = [], taken: [String] = []
        for i in program.indices.reversed() where !done.contains(program[i].index) {
            let (reads, writes) = program[i].footprint
            guard !writes.isDisjoint(with: live.union([Stages.sampler])) else { continue }
            guard writes.isDisjoint(with: persistent) else { return nil }
            live.formUnion(reads)
            steps.append(i)
        }
        for b in live.sorted() where sources[b] != nil {
            guard !persistent.contains(b) else { return nil }
            taken.append(b)
        }
        guard !steps.isEmpty else { return nil }
        self.steps = steps.reversed()
        self.read = read.map { $0.function! }
        self.taken = taken.map { (sources[$0]!.from, $0, sources[$0]!.function, sources[$0]!.port) }
    }
}

extension Session {
    /// The rows a prefill's last chunk has left after a prompt of `n` tokens.
    func spareRows(after n: Int) -> Int {
        guard n > 0, let chunk = bundle.programs[programName("prefill")].flatMap(Session.rows) else { return 0 }
        return chunk - 1 - (n - 1) % chunk
    }

    /// The whole of a prompt into the states and the bindings that program `name` gives for its last token, whose row
    /// the prefill program's last chunk runs: the prefill, then the steps of `name` after the calls it shares with it
    /// (`Continuation`). The `drafts` after that token, no more than the chunk's spare rows and the program's rows
    /// take, go beside it through both. The position is then past the prompt alone; what the drafts wrote in the KV
    /// caches lies after it, where no later call reads. nil, with nothing done, where that saves nothing or cannot be:
    /// no such continuation, a function not loaded, or a last token that would take a chunk of its own.
    func read(_ ids: [Int32], drafts: [Int32] = [], given: Tensor? = nil, to name: String, keeping: Set<String>) throws
        -> [String: Tensor]? {
        let prefill = programName("prefill")
        guard let last = ids.last, let steps = bundle.programs[prefill], let program = bundle.programs[name],
              let chunk = Session.rows(steps), let rows = Session.rows(program), (ids.count - 1) % chunk != 0,
              !placeholders(of: prefill).contains(Int(last)),
              let plan = continuation(from: prefill, steps, to: name, program, keeping: keeping),
              Set(plan.read).union(eager(name)).allSatisfy({ runtime.host.loaded[$0] != nil }) else { return nil }
        let p = position + ids.count - 1, column = (ids.count - 1) % chunk, live = 1 + drafts.count
        guard live <= rows, column + live <= chunk, drafts.isEmpty || snapshotBindings.isEmpty else {
            throw SolitonError.runtime("\(drafts.count) drafts beside a prompt's last token: \(name) has \(rows) rows, "
                                       + "\(prefill) \(chunk - column) from that token on, and a state other than a KV "
                                       + "cache does not go back past them")
        }
        guard try byProgram(prefill, steps, ids + drafts, given: given).last != nil, let left = frames[prefill] else {
            throw SolitonError.runtime("\(prefill) leaves none of its tensors for \(name) to go on from")
        }
        position -= drafts.count
        stats.prefillTokens -= drafts.count
        let tokens = try Tensor(.int32, [rows])
        for (i, t) in ([last] + drafts).enumerated() { tokens.ints()[i] = t }
        var local = ["tokens": tokens, "position": try scalar(p),
                     "lengths": try Tensor(.int32, [1]).filled(Int32(live))]
        for t in plan.taken {
            guard let from = left[t.from], let (dtype, shape) = try load(t.function).0.outputs[t.port],
                  dtype == from.dtype, dtype == .float16, shape.count == from.shape.count, shape.last == rows,
                  shape.dropLast() == from.shape.dropLast() else {
                throw SolitonError.runtime("\(prefill) gives no \(t.port) of the rows of \(name)")
            }
            let to = try output(t.to, dtype, shape, frames[name] ?? [:], besides: [],
                                surface: runtime.kvBuffers == .surface, padded: true)
            try from.ensureHostAccess()
            try to.ensureHostAccess()
            let source = from.halves(), target = to.halves()
            for d in 0..<from.count / chunk {
                for i in 0..<live { target[d * to.rowStride + i] = source[d * from.rowStride + column + i] }
            }
            local[t.to] = to
        }
        return try run(name, [local], keep: true, only: plan.steps)[0]
    }

    /// The steps a run of the prefill program makes, and how `name` goes on from them (kept, as they do not change).
    private func continuation(from prefill: String, _ steps: [Step], to name: String, _ program: [Step],
                              keeping: Set<String>) -> Continuation? {
        let key = "\(prefill) \(name) \(keeping.sorted())"
        if let known = continuations[key] { return known }
        let made = Stages.needed(steps, kept: persistentNames).map { steps[$0] }
        let plan = Continuation(from: made, to: program, persistent: persistentNames, keeping: keeping)
        continuations[key] = .some(plan)
        return plan
    }

    /// The whole of a prompt into the states, and the token after it: `prefill` of all but its last token and `decode` of
    /// that one, in fewer calls where the bundle's programs allow (`read`). The logits are the last token's.
    public func prompt(_ ids: [Int32], rows: Tensor? = nil) throws -> Int32 {
        runtime.lock.lock()
        defer { runtime.lock.unlock() }
        guard let last = ids.last else { throw SolitonError.invalid("an empty prompt") }
        try intact()
        try room(ids.count)
        if let rows { try check(rows, for: ids, of: programName("prefill")) }
        let start = Clock.now(), decode = programName("decode")
        do {
            if route == .program, let out = try read(ids, given: rows, to: decode, keeping: ["logits", "next_token"]) {
                stats.lastPrefillNanos = Clock.now() - start
                stats.decodeSteps += 1
                stagedPrefill = nil
                return try took(out, of: decode).next
            }
        } catch {
            leavePartWay(error)
            throw error
        }
        try prefill(Array(ids.dropLast()), rows: rows)
        return try advance(last)
    }
}

extension Speculation {
    /// `Session.prompt` for a speculative session: the prompt's last token goes through the decode program where the
    /// runtime holds it, else through verify with one live row, and its hidden row to the drafter. The caller's
    /// `drafts` of the tokens after the prompt, whoever the session's drafter is, are verified beside that token as a
    /// step verifies them: returns those accepted and the verifier's choice after them, at most `limit` tokens. Drafts
    /// that do not fit are left out and take no call of their own: those past the verify program's rows, the KV
    /// capacity, `limit` − 1 or the spare rows of the prefill's last chunk, where that chunk reads the last token, and
    /// those from a placeholder on. The depth, the drafts a step asks of the drafter, does not bound them. Where the
    /// states are not KV caches alone, a prompt with drafts is `prefill` and a step, whose rollback those states need.
    public func prompt(_ ids: [Int32], rows given: Tensor? = nil, drafts: [Int32] = [], limit: Int = .max) throws
        -> [Int32] {
        lock.lock()
        defer { lock.unlock() }
        guard let last = ids.last else { throw SolitonError.invalid("an empty prompt") }
        guard limit >= 1 else { throw SolitonError.invalid("a prompt that may emit \(limit) tokens") }
        try session.intact()
        try session.room(ids.count)
        let name = session.programName("prefill")
        if let given { try session.check(given, for: ids, of: name) }
        let most = min(rows - 1, (session.capacity ?? Int.max) - session.position - ids.count, limit - 1)
        let placeholders = drafts.isEmpty ? [] : session.placeholders(of: name)
        let drafts = Array(drafts.prefix(most).prefix { !placeholders.contains(Int($0)) })
        do {
            if drafter?.readsPrompt != true, drafts.isEmpty || session.snapshotBindings.isEmpty,
               let emitted = try whole(ids, given, drafts) {
                return emitted
            }
            try fill(Array(ids.dropLast()), given: given)
            return try emit(last, drafts, limit, most: rows - 1)
        } catch {
            session.leavePartWay(error)
            throw error
        }
    }
}
