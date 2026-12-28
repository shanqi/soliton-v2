import Foundation
@testable import SolitonRuntime
import Testing

/// Greedy picks as NumPy's argmax; `top_k` 1, a tiny `top_p` or temperature 0 is greedy; otherwise draws follow the
/// probabilities, over `temperature`, of the tokens `top_k` and `top_p` keep (the prototype sampler's test), and a
/// seed fixes them.
@Test func greedyIsNumPysArgmax() {
    for (values, want) in [([1, 3, 3, 2] as [Float], 1), ([.nan, 1, 5, .nan], 0), ([-1, -1, -1], 0), ([2, .nan, 7], 1)] {
        values.withUnsafeBufferPointer { #expect(Sampler.argmax($0) == Int32(want), "\(values)") }
    }
}

/// The blocks and vectors argmax() reads by give what reading the values one by one does, wherever the largest, its
/// copies, a NaN or the end of the values fall.
@Test func argmaxReadsAnyLengthAsOneByOneDoes() {
    func plainly(_ values: [Float]) -> Int32 {
        if let nan = values.firstIndex(where: \.isNaN) { return Int32(nan) }
        return Int32(values.firstIndex(of: values.max()!)!)
    }
    var stream = Stream(3)
    for n in [1, 2, 7, 8, 9, 31, 4095, 4096, 4097, 4104, 12_301] {
        for trial in 0..<8 {
            var values = (0..<n).map { _ in Float((stream.uniform() * 40).rounded()) - 60 }       // many equal values
            if trial == 1 { values = values.map { _ in -.infinity } }
            if trial == 2 { values[n - 1] = .infinity }
            if trial == 3 { values[Int(stream.uniform() * Double(n - 1))] = .nan }
            if trial == 4 { values[n - 1] = .nan }
            values.withUnsafeBufferPointer { #expect(Sampler.argmax($0) == plainly(values), "\(n) values, trial \(trial)") }
        }
    }
}

/// Each row's token picked in its shards is the one picked from the merged rows, wherever the largest and its copies
/// fall, in shards whose elements lie one after another and in surfaces whose rows are padded, whatever the padding
/// holds; a row of minus infinity gives its first token, and a NaN, or shards of another form, nothing.
@Test func aTokenPickedInTheShardsIsTheMergedRows() throws {
    var stream = Stream(5)
    for s in [1, 2, 4, 8] {
        for (trial, widths) in [[1], [7, 5], [1500, 1024, 37], [4096, 4097], [2049, 640]].enumerated() {
            for padded in [false, true] {
                let shards = try widths.map { width in
                    let shard = padded ? try #require(Tensor.surface([1, width, 1, s], padded: true))
                        : try Tensor(.float16, [1, width, 1, s])
                    shard.halves().update(repeating: .nan)
                    for k in 0..<width {
                        for i in 0..<s {                        // many equal values; the last row has none to pick
                            shard.halves()[k * shard.rowStride + i] = s > 1 && i == s - 1 ? -.infinity
                                : Float16((stream.uniform() * 30).rounded()) - 40
                        }
                    }
                    return shard
                }
                #expect(!padded || !shards[0].isContiguous, "a row of \(s) halves is padded")
                func merged() throws -> [Int32] {
                    let out = try HostOps.outputs("host.logits_merge", shards, [:], table: nil).map { try Tensor($0.0, $0.1) }
                    let rows = try HostOps.run("host.logits_merge", shards, [:], into: out, greedy)[0], n = rows.count / s
                    return (0..<s).map { Sampler.argmax(UnsafeBufferPointer(rebasing: rows.floats()[$0 * n..<($0 + 1) * n])) }
                }
                #expect(try Sampler.argmax(of: shards) == merged(), "\(widths) of \(s), padded: \(padded)")
                let last = shards[shards.count - 1], at = (last.shape[1] - 1) * last.rowStride
                last.halves()[at] = 100
                #expect(try Sampler.argmax(of: shards) == merged(), "\(widths) of \(s), the last score, padded: \(padded)")
                last.halves()[stream.int(0..<last.shape[1]) * last.rowStride + stream.int(0..<s)] = .nan
                #expect(Sampler.argmax(of: shards) == nil, "trial \(trial)")
            }
        }
    }
    #expect(Sampler.argmax(of: []) == nil)
    #expect(Sampler.argmax(of: [try Tensor(.float16, [1, 9, 1, 3])]) == nil)
    #expect(Sampler.argmax(of: [try Tensor(.float32, [1, 9, 1, 1])]) == nil)
}

@Test func aSamplerDrawsFromTheTokensItKeeps() {
    var stream = Stream(0)
    let logits = (0..<200).map { _ in Float(stream.uniform() * 6 - 3) }
    logits.withUnsafeBufferPointer { row in
        for params in [SamplingParams(temperature: 1, topK: 1), SamplingParams(temperature: 1, topP: 1e-6),
                       SamplingParams()] {
            let sampler = Sampler(params)
            #expect((0..<20).allSatisfy { _ in sampler.draw(row) == Sampler.argmax(row) }, "\(params)")
        }
    }
    let row = [0.5, 0.3, 0.15, 0.05].map { Float(log($0)) }
    let cases: [(SamplingParams, [Double])] = [
        (SamplingParams(temperature: 1, seed: 1), [0.5, 0.3, 0.15, 0.05]),
        (SamplingParams(temperature: 1, topP: 0.7, seed: 1), [0.625, 0.375, 0, 0]),
        (SamplingParams(temperature: 1, topK: 3, seed: 1), [0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95, 0]),
        (SamplingParams(temperature: 0.5, seed: 1), [0.25, 0.09, 0.0225, 0.0025].map { $0 / 0.365 }),
    ]
    row.withUnsafeBufferPointer { row in
        for (params, want) in cases {
            let sampler = Sampler(params)
            var counts = [Double](repeating: 0, count: 4)
            for _ in 0..<4000 { counts[Int(sampler.draw(row))] += 1 / 4000 }
            #expect(zip(counts, want).allSatisfy { abs($0 - $1) < 0.03 }, "\(params): \(counts)")
        }
        let a = Sampler(SamplingParams(temperature: 1, seed: 9)), b = Sampler(SamplingParams(temperature: 1, seed: 9))
        let c = Sampler(SamplingParams(temperature: 1, seed: 10))
        let draws = (0..<64).map { _ in a.draw(row) }
        #expect(draws == (0..<64).map { _ in b.draw(row) })
        #expect(draws != (0..<64).map { _ in c.draw(row) })
    }
}

@Test func topKKeepsTheLargestFirstAndTheLowerIndexAmongEquals() {
    let values: [Float] = [1, 5, 3, 5, .nan, 4, -2]
    values.withUnsafeBufferPointer { v in
        #expect(Sampler.top(v, 3) == [1, 3, 5])
        #expect(Sampler.top(v, 7) == [1, 3, 5, 2, 0, 6])
    }
}

/// An infinite peak (an fp16 head's overflow) or logits all -inf give no distribution to draw from: the draw is the
/// greedy token, not whichever kept token the NaN arithmetic falls through to.
@Test func aDrawWithoutADistributionIsGreedy() {
    for (values, params) in [([1, .infinity, 2, 0.5] as [Float], SamplingParams(temperature: 1)),
                             ([1, Float.infinity, 2, 0.5], SamplingParams(temperature: 1, topK: 2)),
                             ([-Float.infinity, -Float.infinity, -Float.infinity], SamplingParams(temperature: 1, topP: 0.9))] {
        values.withUnsafeBufferPointer { row in
            let sampler = Sampler(params)
            #expect((0..<16).allSatisfy { _ in sampler.draw(row) == Sampler.argmax(row) }, "\(values) \(params)")
        }
    }
}
