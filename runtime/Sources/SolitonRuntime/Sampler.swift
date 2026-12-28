import Foundation

/// How a sampler draws: greedy at temperature 0, else the logits over the temperature, the `topK` most likely
/// (0: all), then the smallest set whose probability reaches `topP`, as the prototype's sampler.
public struct SamplingParams: Sendable, Equatable {
    public var temperature: Float
    public var topP: Float
    public var topK: Int
    public var seed: UInt64

    public init(temperature: Float = 0, topP: Float = 1, topK: Int = 0, seed: UInt64 = 0) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.seed = seed
    }

    public static let greedy = SamplingParams()

    public var isGreedy: Bool { temperature <= 0 }
}

/// A session's sampler (11-runtime.md): greedy as NumPy's `argmax` picks, or a seeded draw. The random stream is
/// SplitMix64, not NumPy's: sampled tokens follow the prototype's distribution, not its draws.
public final class Sampler {
    public let params: SamplingParams
    var stream: SplitMix64

    public init(_ params: SamplingParams = .greedy) {
        self.params = params
        stream = SplitMix64(state: params.seed)
    }

    /// The stream back at its seed, as a new sampler's.
    public func reseed() { stream = SplitMix64(state: params.seed) }

    public func draw(_ logits: UnsafeBufferPointer<Float>) -> Int32 {
        draw(logits, params)
    }

    /// A token of `logits` drawn with `params` from this sampler's stream.
    public func draw(_ logits: UnsafeBufferPointer<Float>, _ params: SamplingParams) -> Int32 {
        if params.isGreedy || logits.count < 2 { return Sampler.argmax(logits) }
        let order = Sampler.top(logits, params.topK > 0 ? min(params.topK, logits.count) : logits.count)
        guard let first = order.first else { return Sampler.argmax(logits) }
        let peak = Double(logits[first]), temperature = Double(max(params.temperature, 1e-6))
        var p = order.map { Foundation.exp((Double(logits[$0]) - peak) / temperature) }
        let total = p.reduce(0, +)
        // An infinite peak (an fp16 head's overflow) or logits all -inf give no distribution: draw as greedy picks.
        guard total.isFinite && total > 0 else { return Sampler.argmax(logits) }
        p = p.map { $0 / total }
        var cumulative = 0.0, keep = p.count
        for (i, q) in p.enumerated() {
            cumulative += q
            if cumulative >= Double(params.topP) {
                keep = i + 1
                break
            }
        }
        let kept = p[..<keep].reduce(0, +)
        let u = stream.uniform() * kept
        var acc = 0.0
        for i in 0..<keep {
            acc += p[i]
            if u < acc { return Int32(order[i]) }
        }
        return Int32(order[keep - 1])
    }

    /// The index of the first largest value; a NaN wins, as in NumPy. The largest of each block of values is found
    /// eight at a time, and its place looked up in the first block that holds the largest of all.
    public static func argmax(_ values: UnsafeBufferPointer<Float>) -> Int32 {
        guard let base = values.baseAddress, !values.isEmpty else { return 0 }
        let size = 4096
        var best = -Float.infinity, at = 0
        for start in stride(from: 0, to: values.count, by: size) {
            let count = min(size, values.count - start), whole = count / 8 * 8
            let block = UnsafeRawPointer(base + start)
            var top = SIMD8<Float>(repeating: -.infinity), odd = SIMDMask<SIMD8<Int32>>(repeating: false)
            for k in stride(from: 0, to: whole, by: 8) {
                let v = block.loadUnaligned(fromByteOffset: k * 4, as: SIMD8<Float>.self)
                odd = odd .| (v .!= v)
                top.replace(with: v, where: v .> top)
            }
            var largest = top.max(), hasNaN = any(odd)
            for k in whole..<count {
                hasNaN = hasNaN || values[start + k].isNaN
                largest = max(largest, values[start + k])
            }
            if hasNaN { return Int32((start..<start + count).first { values[$0].isNaN }!) }
            if largest > best {
                best = largest
                at = start
            }
        }
        return Int32((at..<values.count).first { values[$0] == best } ?? 0)
    }

    /// The index of each row's first largest score in logits that lie in shards (1, V_j, 1, S), one shard's after
    /// another's: what `argmax` gives of the rows (S, V) that `host.logits_merge` makes of them, without making them. The
    /// largest of each block of scores is found eight at a time, and its place looked up in the first block that holds
    /// the largest of all. nil where it does not say: a score is NaN, or the shards are not fp16 of 1, 2, 4 or 8 rows.
    static func argmax(of shards: [Tensor]) -> [Int32]? {
        guard let s = shards.first?.shape.last, [1, 2, 4, 8].contains(s),
              shards.allSatisfy({ $0.dtype == .float16 && $0.shape.count == 4 && $0.shape[3] == s }) else { return nil }
        guard shards.allSatisfy(\.isContiguous) else { return padded(shards, s) }
        let size = 4096                                         // the scores of all rows in a block, a multiple of 32
        var best = [Float16](repeating: -.infinity, count: s), at = [(shard: Int, start: Int)](repeating: (0, 0), count: s)
        for (n, shard) in shards.enumerated() {
            let values = shard.halves(), base = UnsafeRawPointer(shard.pointer)
            for start in stride(from: 0, to: shard.count, by: size) {
                let count = min(size, shard.count - start), whole = count / 32 * 32
                guard var top = largest(base + 2 * start, whole) else { return nil }
                for k in start + whole..<start + count {        // lane k % 8 holds scores of row k % s
                    if values[k].isNaN { return nil }
                    top[k % 8] = max(top[k % 8], values[k])
                }
                for i in 0..<s {
                    let most = stride(from: i, to: 8, by: s).reduce(-Float16.infinity) { max($0, top[$1]) }
                    if most > best[i] { (best[i], at[i]) = (most, (n, start)) }
                }
            }
        }
        let starts = shards.reduce(into: [0]) { $0.append($0.last! + $1.shape[1]) }
        return (0..<s).map { i in
            let (n, start) = at[i], values = shards[n].halves(), width = shards[n].shape[1]
            return Int32(starts[n] + ((start / s..<width).first { values[$0 * s + i] == best[i] } ?? 0))
        }
    }

    /// `argmax(of:)` of shards whose rows of scores are padded: a vector is a score of each row, or of one and padding.
    private static func padded(_ shards: [Tensor], _ s: Int) -> [Int32]? {
        var best = SIMD8<Float16>(repeating: -.infinity), at = [Int32](repeating: 0, count: s), first: Int32 = 0
        let lanes = SIMD8<Int16>(0, 1, 2, 3, 4, 5, 6, 7) .< Int16(s)
        for shard in shards {
            guard shard.rowStride >= 8 else { return nil }
            let width = shard.shape[1], base = UnsafeRawPointer(shard.pointer), step = 2 * shard.rowStride, size = 1024
            for start in stride(from: 0, to: width, by: size) {
                let end = min(start + size, width)
                var a = SIMD8<Float16>(repeating: -.infinity), b = a, odd = a .!= a
                for k in stride(from: start, to: end - 1, by: 2) {
                    let x = base.loadUnaligned(fromByteOffset: k * step, as: SIMD8<Float16>.self)
                    let y = base.loadUnaligned(fromByteOffset: (k + 1) * step, as: SIMD8<Float16>.self)
                    odd = odd .| (x .!= x) .| (y .!= y)
                    a.replace(with: x, where: x .> a)
                    b.replace(with: y, where: y .> b)
                }
                if (end - start) % 2 == 1 {
                    let x = base.loadUnaligned(fromByteOffset: (end - 1) * step, as: SIMD8<Float16>.self)
                    odd = odd .| (x .!= x)
                    a.replace(with: x, where: x .> a)
                }
                a.replace(with: b, where: b .> a)
                if any(odd .& lanes) { return nil }
                let better = (a .> best) .& lanes
                guard any(better) else { continue }
                for i in 0..<s where better[i] {
                    best[i] = a[i]
                    let values = shard.halves(), row = shard.rowStride
                    at[i] = first + Int32((start..<end).first { values[$0 * row + i] == a[i] }!)
                }
            }
            first += Int32(width)
        }
        return at
    }

    /// The largest of each lane of the `count` halves at `p`, a multiple of 32 of them; nil when one is NaN.
    private static func largest(_ p: UnsafeRawPointer, _ count: Int) -> SIMD8<Float16>? {
        var a = SIMD8<Float16>(repeating: -.infinity), b = a, c = a, d = a, odd = a .!= a
        for k in stride(from: 0, to: 2 * count, by: 64) {
            let x = p.loadUnaligned(fromByteOffset: k, as: SIMD8<Float16>.self)
            let y = p.loadUnaligned(fromByteOffset: k + 16, as: SIMD8<Float16>.self)
            let z = p.loadUnaligned(fromByteOffset: k + 32, as: SIMD8<Float16>.self)
            let w = p.loadUnaligned(fromByteOffset: k + 48, as: SIMD8<Float16>.self)
            odd = odd .| (x .!= x) .| (y .!= y) .| (z .!= z) .| (w .!= w)
            a.replace(with: x, where: x .> a)
            b.replace(with: y, where: y .> b)
            c.replace(with: z, where: z .> c)
            d.replace(with: w, where: w .> d)
        }
        guard !any(odd) else { return nil }
        a.replace(with: b, where: b .> a)
        c.replace(with: d, where: d .> c)
        a.replace(with: c, where: c .> a)
        return a
    }

    /// The indices of the `k` largest finite values, largest first (the lower index first among equals).
    static func top(_ values: UnsafeBufferPointer<Float>, _ k: Int) -> [Int] {
        if k >= values.count {
            return values.indices.filter { !values[$0].isNaN }.sorted { values[$0] > values[$1] || values[$0] == values[$1] && $0 < $1 }
        }
        var heap: [Int] = []                                // sorted, largest first
        heap.reserveCapacity(k + 1)
        for i in values.indices where !values[i].isNaN {
            let v = values[i]
            if heap.count == k, let last = heap.last, !(v > values[last]) { continue }
            var at = heap.count
            while at > 0 && v > values[heap[at - 1]] { at -= 1 }
            heap.insert(i, at: at)
            if heap.count > k { heap.removeLast() }
        }
        return heap
    }
}

/// SplitMix64: a small, seedable stream of 64-bit values.
struct SplitMix64 {
    var state: UInt64

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// A uniform value in [0, 1).
    mutating func uniform() -> Double { Double(next() >> 11) * 0x1.0p-53 }
}
