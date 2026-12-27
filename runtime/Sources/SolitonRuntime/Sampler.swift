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
