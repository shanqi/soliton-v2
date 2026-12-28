import Foundation

/// The host ops (11-runtime.md's HostOps): each computes what the compiler's interpreter computes for it
/// (`soliton.interp.lowered`, ADR-034), value for value, from its attributes and its arguments, into output tensors
/// the session keeps from step to step.
enum HostOps {
    static let names: Set<String> = ["host.embedding_lookup", "host.rope_tables", "host.make_mask", "host.kv_window",
                                     "host.row_mask", "host.conv_select", "host.kv_store", "host.logits_merge",
                                     "host.sample", "host.cluster_sample"]
    /// The additive mask value of host-built masks, as the interpreter's.
    static let masked: Float = -40000

    /// What host ops need from their session: the table a lookup reads and the sampler of `host.sample`.
    struct Environment {
        let table: EmbeddingTable?
        /// The rows (n, D) a caller gives for the chunk's placeholder tokens, in order.
        var given: Tensor?
        let sample: (UnsafeBufferPointer<Float>) throws -> Int32

        init(table: EmbeddingTable?, given: Tensor? = nil, sample: @escaping (UnsafeBufferPointer<Float>) throws -> Int32) {
            self.table = table
            self.given = given
            self.sample = sample
        }
    }

    /// The dtype and shape of each output of `op` on `args`; a KV store's output is its cache, not a new tensor.
    static func outputs(_ op: String, _ args: [Tensor], _ attrs: [String: JSON], table: EmbeddingTable?) throws
        -> [(DType, [Int])] {
        let dtype = try DType(manifest: attrs["dtype"]?.string ?? (op == "host.logits_merge" ? "fp32" : "fp16"))
        switch op {
        case "host.embedding_lookup":
            guard let table else { throw SolitonError.runtime("no embedding table") }
            return [(dtype, [1, try columns(attrs, of: table).count, 1, try arg(args, 0).count])]
        case "host.rope_tables":
            let s = try attrs["chunk"].map { try int($0, "chunk") } ?? arg(args, 0).count
            let shape = [1, 1, try int(attrs["dims"], "dims"), s]
            return [(dtype, shape), (dtype, shape)]
        case "host.make_mask":
            let t = try int(attrs["capacity"], "capacity"), s = try int(attrs["chunk"], "chunk")
            let (keys, overflow) = t.addingReportingOverflow(s)
            guard !overflow else { throw SolitonError.format("a mask of capacity \(t) and chunk \(s)") }
            return [(dtype, [1, attrs["pattern"]?.string == "state_blend" ? t : keys, 1, s])]
        case "host.kv_window":
            let cache = try arg(args, 0), w = try int(attrs["window"], "window"), caches = args.dropLast()
            guard cache.shape.count == 4, w > 0, w <= cache.shape[3] else {
                throw SolitonError.format("a window of \(w) over a KV cache \(cache.shape)")
            }
            guard caches.dropFirst().allSatisfy({
                $0.dtype == cache.dtype && $0.shape.count == 4 && $0.shape[0] == 1
                    && $0.shape[2...] == cache.shape[2...]
            }) else { throw SolitonError.format("one window over the KV caches \(caches.map(\.shape))") }
            let channels = caches.dropFirst().reduce(cache.shape[1]) { $0 + $1.shape[1] }
            return [(cache.dtype, [cache.shape[0], channels, cache.shape[2], w])]
        case "host.row_mask":
            return [(dtype, [1, 1, 1, try int(attrs["chunk"], "chunk")])]
        case "host.conv_select":
            let w = try int(attrs["window"], "window"), s = try int(attrs["chunk"], "chunk")
            let taps = try attrs["taps"].map { try int($0, "taps") } ?? w
            let (rows, overflow) = w.addingReportingOverflow(s)
            guard !overflow else { throw SolitonError.format("a conv selection of window \(w) and chunk \(s)") }
            return [(dtype, [1, 1, rows, taps])]
        case "host.kv_store":
            return []
        case "host.logits_merge":
            guard let first = args.first, first.shape.count == 4 else {
                throw SolitonError.runtime("logits_merge takes shards of rank 4")
            }
            let s = first.shape[3]
            guard args.allSatisfy({ $0.shape.count == 4 && $0.shape[0] == 1 && $0.shape[2] == 1 && $0.shape[3] == s })
            else { throw SolitonError.runtime("logits_merge takes shards (1, V, 1, \(s)), not \(args.map(\.shape))") }
            return [(dtype, [s, args.reduce(0) { $0 + $1.shape[1] }])]
        case "host.sample":
            let logits = try arg(args, 0)
            guard logits.shape.count == 2 else { throw SolitonError.runtime("sample takes logits (S, V)") }
            return [(.int32, [logits.shape[0]])]
        case "host.cluster_sample":
            return [(.int32, [1])]
        default:
            throw SolitonError.format("host op \(op) is not one the runtime implements")
        }
    }

    /// Runs `op` on `args` into `outputs` (allocated as `outputs(...)` describes); returns the step's results.
    static func run(_ op: String, _ args: [Tensor], _ attrs: [String: JSON], into outputs: [Tensor],
                    _ env: Environment) throws -> [Tensor] {
        switch op {
        case "host.embedding_lookup": try embeddingLookup(args, attrs, outputs[0], env)
        case "host.rope_tables": try ropeTables(args, attrs, outputs[0], outputs[1])
        case "host.make_mask": try makeMask(args, attrs, outputs[0])
        case "host.kv_window": try kvWindow(args, attrs, outputs[0])
        case "host.row_mask": try rowMask(args, attrs, outputs[0])
        case "host.conv_select": try convSelect(args, attrs, outputs[0])
        case "host.kv_store": return try kvStore(args, attrs)
        case "host.logits_merge": logitsMerge(args, outputs[0])
        case "host.sample": try sample(args, outputs[0], env)
        case "host.cluster_sample": try clusterSample(args, attrs, outputs[0], env)
        default: throw SolitonError.format("host op \(op) is not one the runtime implements")
        }
        return outputs
    }

    static func arg(_ args: [Tensor], _ i: Int) throws -> Tensor {
        guard i < args.count else { throw SolitonError.runtime("argument \(i) is missing") }
        return args[i]
    }

    static func int(_ value: JSON?, _ name: String) throws -> Int {
        guard let n = value?.int else { throw SolitonError.format("attribute \(name) is missing or not an integer") }
        return n
    }

    static func double(_ value: JSON?, _ name: String) throws -> Double {
        guard let x = value?.double else { throw SolitonError.format("attribute \(name) is missing or not a number") }
        return x
    }

    /// Writes `values(i)` to element `i` of `out` in its dtype, rounding a Double once (to fp16 directly, as NumPy's
    /// `astype` from float64).
    @inline(__always)
    static func store(_ out: Tensor, _ element: Int, _ value: Double) {
        let i = out.place(of: element)
        switch out.dtype {
        case .float16: out.halves()[i] = Float16(value)
        case .float32: out.floats()[i] = Float(value)
        case .int32: out.ints()[i] = saturating(Float(value))
        }
    }

    @inline(__always)
    static func store(_ out: Tensor, _ element: Int, _ value: Float) {
        let i = out.place(of: element)
        switch out.dtype {
        case .float16: out.halves()[i] = Float16(value)
        case .float32: out.floats()[i] = value
        case .int32: out.ints()[i] = saturating(value)
        }
    }

    /// The columns [begin, end) of a table's rows that a lookup takes: all of them, or its `columns`.
    static func columns(_ attrs: [String: JSON], of table: EmbeddingTable) throws -> Range<Int> {
        guard let given = attrs["columns"] else { return 0..<table.width }
        let ends = (given.array ?? []).compactMap(\.int)
        guard ends.count == 2, given.array?.count == 2, ends[0] >= 0, ends[0] < ends[1], ends[1] <= table.width else {
            throw SolitonError.format("a lookup of columns \(given.pythonDumps()) of a table \(table.width) wide")
        }
        return ends[0]..<ends[1]
    }

    /// A lookup's `placeholders`: each token that stands for something other than text, and the token whose row it
    /// has; nil where the caller gives its row.
    static func placeholders(_ attrs: [String: JSON]) throws -> [Int: Int?] {
        guard let given = attrs["placeholders"] else { return [:] }
        var out: [Int: Int?] = [:]
        for p in given.array ?? [given] {
            guard let token = p["token"]?.int, p["reads"] == nil || p["reads"]?.int != nil else {
                throw SolitonError.format("a lookup with placeholders \(given.pythonDumps())")
            }
            out.updateValue(p["reads"]?.int, forKey: token)
        }
        return out
    }

    /// The token rows (S,), or their `columns`, as a BC1S input (1, D, 1, S), each value times `scale` in float32. A
    /// placeholder that `reads` another token has that one's row; the others take the caller's rows in order, as they
    /// are, or their own where the caller gives none.
    static func embeddingLookup(_ args: [Tensor], _ attrs: [String: JSON], _ out: Tensor, _ env: Environment) throws {
        guard let table = env.table else { throw SolitonError.runtime("no embedding table") }
        let ids = try arg(args, 0), s = ids.count, columns = try columns(attrs, of: table)
        let scale = Float(try attrs["scale"].map { try double($0, "scale") } ?? 1)
        let stands = try placeholders(attrs)
        var rows: [Int?] = [], given: [Int] = []            // each column's row of the table, or nil and the caller's
        rows.reserveCapacity(s)
        for j in 0..<s {
            let id = try ids.integer(at: j)
            if let stand = stands[id] {
                if let other = stand {
                    rows.append(other)
                    continue
                }
                if let taken = env.given, given.count < taken.shape[0] {
                    guard taken.shape == [taken.shape[0], columns.count] else {
                        throw SolitonError.runtime("given rows \(taken.shape) for a lookup of \(columns.count) columns")
                    }
                    rows.append(nil)
                    given.append(j)
                    continue
                }
            }
            rows.append(id)
        }
        if let taken = env.given, !given.isEmpty { place(taken, at: given, in: out) }
        guard given.count < s else { return }
        if table.gathers && out.dtype == .float16 {
            try table.gather(rows, columns: columns, scale: scale, into: out.halves().baseAddress!, stride: s)
            return
        }
        let groups = table.groups(covering: columns), skipped = columns.lowerBound - groups.lowerBound * table.unit
        var row = [Float](repeating: 0, count: groups.count * table.unit)
        for case let (j, id?) in rows.enumerated() {
            try row.withUnsafeMutableBufferPointer { try table.row(id, groups: groups, into: $0.baseAddress!) }
            for d in 0..<columns.count { store(out, d * s + j, row[skipped + d] * scale) }
        }
    }

    /// The first rows of `given` (n, D), in order, as the columns `columns` of `out` (1, D, 1, S).
    private static func place(_ given: Tensor, at columns: [Int], in out: Tensor) {
        let width = given.shape[1], s = out.shape[3]
        guard given.dtype == .float32, out.dtype == .float16 else {
            for (n, j) in columns.enumerated() {
                for d in 0..<width { store(out, d * s + j, given.float(at: n * width + d)) }
            }
            return
        }
        let from = given.floats(), to = out.halves()
        for block in stride(from: 0, to: width, by: 64) {       // a block of columns of every row at a time stays in cache
            for (n, j) in columns.enumerated() {
                for d in block..<min(block + 64, width) { to[d * s + j] = Float16(from[n * width + d]) }
            }
        }
    }

    /// cos and sin (1, 1, dims, S) at offset + 0 … chunk − 1 (or at the positions given), each half repeated for the
    /// rotate-half form, from float64; the angles' frequencies come from `base`, or are `inverse_frequencies`.
    static func ropeTables(_ args: [Tensor], _ attrs: [String: JSON], _ cos: Tensor, _ sin: Tensor) throws {
        let first = try arg(args, 0)
        let positions: [Int]
        if let chunk = attrs["chunk"] {
            let offset = try first.scalar()
            positions = (0..<(try int(chunk, "chunk"))).map { offset + $0 }
        } else {
            positions = try (0..<first.count).map { try first.integer(at: $0) }
        }
        let dims = try int(attrs["dims"], "dims"), half = dims / 2, s = positions.count
        guard dims % 2 == 0 else { throw SolitonError.format("RoPE over \(dims) dimensions, an odd number") }
        let scale = attrs["scale"]?.double ?? 1.0, inverse: [Double]
        if let given = attrs["inverse_frequencies"] {
            inverse = try (given.array ?? []).map { try double($0, "inverse_frequencies") }
            guard inverse.count == half else {
                throw SolitonError.format("\(inverse.count) inverse frequencies for RoPE over \(dims) dimensions")
            }
        } else {
            let base = try double(attrs["base"], "base")
            inverse = (0..<half).map { Foundation.pow(base, Double(-2 * $0) / Double(dims)) }
        }
        for (j, p) in positions.enumerated() {
            let scaled = Double(p) * scale
            for c in 0..<half {
                let theta = scaled * inverse[c]
                let (cv, sv) = (Foundation.cos(theta), Foundation.sin(theta))
                store(cos, c * s + j, cv)
                store(cos, (c + half) * s + j, cv)
                store(sin, c * s + j, sv)
                store(sin, (c + half) * s + j, sv)
            }
        }
    }

    /// Whether the runtime builds a mask of these attributes: over a cache and the call's new rows (`readonly_io`), or
    /// one row's over a cache that holds its position already (`state_blend`).
    static func masks(_ attrs: [String: JSON]) -> Bool {
        let pattern = attrs["pattern"]?.string
        return pattern == "readonly_io" || pattern == "state_blend" && attrs["chunk"]?.int == 1
    }

    /// Query i (at position offset + i) reads the cache columns before the offset and the real new rows up to i:
    /// `readonly_io` keys are [T cache columns ; S new rows]. (1, T + S, 1, S). With a `window` W the cache columns are
    /// kvWindow's, positions offset − W …, and query i also reads no position W or more before its own. One query over a
    /// cache that holds its own position too (`state_blend`) reads the T columns up to the offset, or kvWindow's that
    /// end there: (1, T, 1, 1).
    static func makeMask(_ args: [Tensor], _ attrs: [String: JSON], _ out: Tensor) throws {
        let offset = try arg(args, 0).scalar(), t = try int(attrs["capacity"], "capacity")
        let s = try int(attrs["chunk"], "chunk")
        let length = args.count > 1 ? try args[1].scalar() : s
        let window = try attrs["window"].map { try int($0, "window") }
        guard window == nil || window == t else {
            throw SolitonError.format("a mask of window \(window!) over \(t) cache columns")
        }
        guard masks(attrs) else {
            throw SolitonError.format("the runtime builds readonly_io masks, not \(BundleSchema.python(attrs["pattern"])) "
                                      + "for \(s) rows")
        }
        if attrs["pattern"]?.string == "state_blend" {
            let seen = min(max(offset + 1, 0), t)
            fill(out, 0..<t, masked)
            fill(out, window == nil ? 0..<seen : t - seen..<t, 0)
            return
        }
        // The cache's columns are read by every query alike, but for the window's first, then the chunk's own rows.
        let seen = min(max(offset, 0), t), columns = window == nil ? 0..<seen : t - seen..<t
        fill(out, 0..<(t + s) * s, masked)
        fill(out, columns.lowerBound * s..<columns.upperBound * s, 0)
        if window != nil {                                       // key j is position offset − W + j
            for j in columns.clamped(to: 0..<min(s, t)) { fill(out, j * s + j..<(j + 1) * s, masked) }
        }
        for j in 0..<max(0, min(s, length)) {
            fill(out, (t + j) * s + j..<(t + j) * s + (window == nil ? s : min(s, t + j)), 0)
        }
    }

    /// The elements `range` of `out` set to `value`.
    static func fill(_ out: Tensor, _ range: Range<Int>, _ value: Float) {
        guard !range.isEmpty else { return }
        switch out.dtype {
        case .float16: out.halves()[range].update(repeating: Float16(value))
        case .float32: out.floats()[range].update(repeating: value)
        case .int32: out.ints()[range].update(repeating: saturating(value))
        }
    }

    /// The cache columns (1, C, 1, W) of positions offset − W … offset − 1, for `window` W, or with the pattern
    /// `state_blend` of offset − W + 1 … offset; zeros before position 0. The arguments are the caches, one's channels
    /// after another's, and then the position.
    static func kvWindow(_ args: [Tensor], _ attrs: [String: JSON], _ out: Tensor) throws {
        let t = try arg(args, 0).shape[3], w = out.shape[3]
        let at = try arg(args, max(1, args.count - 1)).scalar()
        let offset = at + (attrs["pattern"]?.string == "state_blend" ? 1 : 0)
        guard at >= 0, offset <= t else {
            throw SolitonError.capacity("the KV cache holds \(t) positions; a window that ends at \(offset) is past it")
        }
        let size = out.dtype.size, n = min(w, offset)
        var starts = [out.pointer]
        for cache in args.dropLast() {
            try cache.ensureHostAccess()
            starts.append(starts.last! + cache.count / t * w * size)
        }
        nonisolated(unsafe) let caches = args.dropLast(), first = starts
        _ = try inParts(caches.count, atLeast: 6) { part in
            for (cache, start) in zip(caches[part], first[part]) {
                for r in 0..<cache.count / t {
                    let to = start + r * w * size
                    memset(to, 0, (w - n) * size)
                    (to + (w - n) * size).copyMemory(from: cache.pointer + (r * t + offset - n) * size,
                                                     byteCount: n * size)
                }
            }
        }
    }

    /// `body` over 0..<count in as many as four contiguous parts of `least` or more, each on a core of its own where one
    /// is free; its results in the parts' order.
    static func inParts<T>(_ count: Int, atLeast least: Int, _ body: (Range<Int>) throws -> T) throws -> [T] {
        let parts = max(1, min(4, count / least))
        guard parts > 1 else { return [try body(0..<count)] }
        var results = [Result<T, Error>?](repeating: nil, count: parts)
        withoutActuallyEscaping(body) { body in
            nonisolated(unsafe) let body = body
            results.withUnsafeMutableBufferPointer { results in
                nonisolated(unsafe) let results = results
                DispatchQueue.concurrentPerform(iterations: parts) { i in
                    results[i] = Result { try body(i * count / parts..<(i + 1) * count / parts) }
                }
            }
        }
        return try results.map { try $0!.get() }
    }

    /// 1 for a chunk's real rows (below the length), 0 for its padding: (1, 1, 1, S).
    static func rowMask(_ args: [Tensor], _ attrs: [String: JSON], _ out: Tensor) throws {
        let length = try arg(args, 0).scalar()
        for i in 0..<(try int(attrs["chunk"], "chunk")) { store(out, i, i < length ? Float(1) : Float(0)) }
    }

    /// The one-hot (1, 1, K − 1 + S, taps) that picks the next conv window from [old window ; chunk rows], the taps
    /// rows ending at the real length.
    static func convSelect(_ args: [Tensor], _ attrs: [String: JSON], _ out: Tensor) throws {
        let w = try int(attrs["window"], "window"), s = try int(attrs["chunk"], "chunk")
        let taps = try attrs["taps"].map { try int($0, "taps") } ?? w
        let end = min(max(try arg(args, 0).scalar(), 0), s)
        for i in 0..<out.count { store(out, i, Float(0)) }
        for c in 0..<taps {
            let row = end + w - taps + c
            if row >= 0 { store(out, row * taps + c, Float(1)) }
        }
    }

    /// The `readonly_io` write of new columns (…, S) into the cache (…, T) from the offset, skipping padded columns
    /// past the length; in place, as the cache is the session's. Into `caches` caches, each one's channels of the
    /// columns after another's.
    @discardableResult
    static func kvStore(_ args: [Tensor], _ attrs: [String: JSON] = [:]) throws -> [Tensor] {
        let count = try attrs["caches"].map { try int($0, "caches") } ?? 1
        guard count >= 1, count < args.count else {
            throw SolitonError.format("a KV store into \(count) caches with \(args.count) arguments")
        }
        let caches = args[..<count], cache = args[0], new = args[count], offset = try arg(args, count + 1).scalar()
        /// The caches' shape but for their capacity, the channels of all of them.
        func columns() -> [Int]? {
            if count == 1 { return cache.shape.dropLast() }
            guard caches.allSatisfy({
                $0.shape.count == 4 && $0.shape[0] == 1 && $0.shape[2...] == cache.shape[2...]
            }) else { return nil }
            return [1, caches.reduce(0) { $0 + $1.shape[1] }, cache.shape[2]]
        }
        guard let t = cache.shape.last, let s = new.shape.last, columns() == Array(new.shape.dropLast()) else {
            throw SolitonError.runtime("a KV store of new columns \(new.shape) into "
                                       + caches.map { "a cache \($0.shape)" }.joined(separator: ", "))
        }
        let n = args.count > count + 2 ? try args[count + 2].scalar() : s
        guard n >= 0 && n <= s && offset >= 0 else {
            throw SolitonError.runtime("a KV store of \(n) of \(s) columns at \(offset)")
        }
        guard offset + n <= t else {
            throw SolitonError.capacity("the KV cache holds \(t) positions; writing \(n) at \(offset) overflows it")
        }
        if let other = caches.first(where: { $0.dtype != .float16 }) {
            throw SolitonError.runtime("a KV cache of \(other.dtype), not fp16")
        }
        var row = 0                                             // of the new columns
        for cache in caches {
            try cache.ensureHostAccess()
            let dst = cache.halves()
            for r in 0..<cache.count / max(t, 1) {
                switch new.dtype {
                case .float16:
                    memcpy(dst.baseAddress! + r * t + offset, new.halves().baseAddress! + row * new.rowStride, 2 * n)
                default:
                    for k in 0..<n { dst[r * t + offset + k] = Float16(new.float(at: row * s + k)) }
                }
                row += 1
            }
        }
        return Array(caches)
    }

    /// Shards' logits (1, V_j, 1, S) to (S, V).
    static func logitsMerge(_ args: [Tensor], _ out: Tensor) {
        let s = out.shape[0], v = out.shape[1]
        var start = 0
        for shard in args {
            let width = shard.shape[1], row = shard.rowStride
            if s == 1 && row == 1 && shard.dtype == .float16 && out.dtype == .float32 {
                let src = shard.halves(), dst = out.floats()
                for k in 0..<width { dst[start + k] = Float(src[k]) }
            } else if shard.dtype == .float16 && out.dtype == .float32 {
                // A verify call's rows, millions of scores: a row at a time over blocks of columns the caches hold.
                let src = shard.halves(), dst = out.floats()
                for block in stride(from: 0, to: width, by: 1024) {
                    for i in 0..<s {
                        for k in block..<min(block + 1024, width) { dst[i * v + start + k] = Float(src[k * row + i]) }
                    }
                }
            } else {
                for k in 0..<width {
                    for i in 0..<s { store(out, i * v + start + k, shard.float(at: k * s + i)) }
                }
            }
            start += width
        }
    }

    /// The next token of each row of logits (S, V): the session's sampler.
    static func sample(_ args: [Tensor], _ out: Tensor, _ env: Environment) throws {
        let logits = try arg(args, 0)
        guard logits.dtype == .float32 else { throw SolitonError.runtime("sample takes float32 logits") }
        let s = logits.shape[0], v = logits.shape[1], values = logits.floats()
        for i in 0..<s {
            out.ints()[i] = try env.sample(UnsafeBufferPointer(rebasing: values[i * v..<(i + 1) * v]))
        }
    }

    /// The most likely next token (1,) among those of the `top` clusters of the highest scores: the one whose row of the
    /// table has the highest product with the row given. The better cluster's token wins a tie, then the earlier in its
    /// cluster; of equal clusters, the first.
    static func clusterSample(_ args: [Tensor], _ attrs: [String: JSON], _ out: Tensor, _ env: Environment) throws {
        guard let table = env.table else { throw SolitonError.runtime("no embedding table") }
        let scores = try arg(args, 0), row = try arg(args, 1)
        let clusters = try int(attrs["clusters"], "clusters"), top = try int(attrs["top"], "top")
        guard scores.count == clusters, row.count == table.width, top > 0, top <= clusters else {
            throw SolitonError.format("the top \(top) of \(clusters) clusters from scores \(scores.shape) and a row "
                                      + "\(row.shape) of a table \(table.width) wide")
        }
        let values = (0..<clusters).map { scores.float(at: $0) }
        var best: [Int] = []
        best.reserveCapacity(top + 1)
        for c in 0..<clusters where best.count < top || values[c] > values[best[top - 1]] {
            best.insert(c, at: best.firstIndex { values[$0] < values[c] } ?? best.count)
            if best.count > top { best.removeLast() }
        }
        out.ints()[0] = try table.likeliest(of: best, among: clusters, given: (0..<row.count).map { row.float(at: $0) })
    }
}
