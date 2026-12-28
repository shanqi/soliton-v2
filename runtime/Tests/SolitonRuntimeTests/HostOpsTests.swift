import CoreML
import CoreVideo
import CryptoKit
import Foundation
@testable import SolitonRuntime
import Testing

/// Each host op against the compiler's interpreter (ADR-034: the runtime computes each host op as the interpreter
/// does), bit for bit, on the cases tests/runtime/swift_fixtures.py drew from `soliton.interp.lowered`.

var greedy: HostOps.Environment { HostOps.Environment(table: nil) { Sampler.argmax($0) } }

@Test func everyHostOpGivesTheInterpretersBits() throws {
    let cases = try Fixtures.json("host_ops.json")["cases"]!.array!
    var ops = Set<String>()
    for c in cases {
        let op = c["op"]!.string!, attrs = c["attrs"]!.object!
        ops.insert(op)
        let args = try c["args"]!.array!.map(Fixtures.tensor)
        let outputs = try HostOps.outputs(op, args, attrs, table: nil).map { try Tensor($0.0, $0.1) }
        let results = try HostOps.run(op, args, attrs, into: outputs, greedy)
        let want = c["outputs"]!.array!
        try #require(results.count == want.count, "\(op) \(attrs)")
        for (got, w) in zip(results, want) {
            #expect(got.dtype == Fixtures.dtype(w["dtype"]!.string!), "\(op) \(attrs)")
            #expect(got.shape == w["shape"]!.array!.map { $0.int! }, "\(op) \(attrs)")
            #expect(Fixtures.bits(got) == w["bits"]!.array!.map { $0.int! }, "\(op) \(c["args"]!.pythonDumps().prefix(80))")
        }
    }
    #expect(ops == HostOps.names.subtracting(["host.embedding_lookup", "host.cluster_sample"]))
}

@Test func theEmbeddingLookupDequantizesTheTablesRows() throws {
    for e in try Fixtures.json("host_ops.json")["embedding"]!.array! {
        let scratch = try Scratch()
        try scratch.write("t/embedding.safetensors", Fixtures.bytes(e["parts"]!))
        try scratch.write("t/embedding.json", e["described"]!.pythonDumps())
        let table = try EmbeddingTable(directory: scratch.url.appendingPathComponent("t"))
        let ids = e["ids"]!.array!.map { $0.int! }
        let tokens = try Tensor(.int32, [ids.count])
        for (i, id) in ids.enumerated() { tokens.ints()[i] = Int32(id) }
        let attrs = e["attrs"]!.object!
        let outputs = try HostOps.outputs("host.embedding_lookup", [tokens], attrs, table: table)
            .map { try Tensor($0.0, $0.1) }
        let env = HostOps.Environment(table: table, given: try e["given"].map(Fixtures.tensor)) { Sampler.argmax($0) }
        let got = try HostOps.run("host.embedding_lookup", [tokens], attrs, into: outputs, env)[0]
        #expect(got.shape == e["rows"]!["shape"]!.array!.map { $0.int! })
        #expect(Fixtures.bits(got) == e["rows"]!["bits"]!.array!.map { $0.int! })
        tokens.ints()[0] = Int32(table.rows)                // past the table
        #expect(throws: SolitonError.self) { try HostOps.run("host.embedding_lookup", [tokens], attrs, into: outputs, env) }
        for columns in ["[0, \(table.width + 1)]", "[4, 4]", "[-1, 4]", "[3]"] {
            let bad = attrs.merging(["columns": try JSON.parse(Array(columns.utf8))]) { $1 }
            #expect(throws: SolitonError.self) {
                _ = try HostOps.outputs("host.embedding_lookup", [tokens], bad, table: table)
            }
        }
    }
}

@Test func aClusteredHeadPicksTheInterpretersToken() throws {
    let op = "host.cluster_sample"
    for (i, c) in try Fixtures.json("host_ops.json")["clusters"]!.array!.enumerated() {
        let scratch = try Scratch()
        try scratch.write("t/embedding.safetensors", Fixtures.bytes(c["parts"]!))
        try scratch.write("t/embedding.json", c["described"]!.pythonDumps())
        let table = try EmbeddingTable(directory: scratch.url.appendingPathComponent("t"))
        let env = HostOps.Environment(table: table) { Sampler.argmax($0) }, attrs = c["attrs"]!.object!
        for p in c["picked"]!.array! {
            let args = try p["args"]!.array!.map(Fixtures.tensor)
            let out = try HostOps.outputs(op, args, attrs, table: table).map { try Tensor($0.0, $0.1) }
            let got = try HostOps.run(op, args, attrs, into: out, env)
            #expect(got.count == 1 && got[0].shape == [1] && Int(got[0].ints()[0]) == p["token"]!.int!, "table \(i)")
        }
        let args = try c["picked"]!.array![0]["args"]!.array!.map(Fixtures.tensor), out = try Tensor(.int32, [1])
        for bad in [["clusters": 7], ["top": 9], ["top": 0]] {
            let attrs = attrs.merging(bad.mapValues { JSON.number("\($0)") }) { $1 }
            #expect(throws: SolitonError.self) { try HostOps.run(op, args, attrs, into: [out], env) }
        }
        try scratch.write("t/embedding.json", c["described"]!.pythonDumps().replacingOccurrences(of: "beside", with: "x"))
        let alone = HostOps.Environment(table: try EmbeddingTable(directory: scratch.url.appendingPathComponent("t"))) {
            Sampler.argmax($0)
        }
        #expect(throws: SolitonError.self) { try HostOps.run(op, args, attrs, into: [out], alone) }
    }
}

/// A table of random codes, scales and biases, with `clusters` beside it where asked: ids in a random order.
func affineTable(_ scratch: Scratch, rows: Int, width: Int, bits: Int, groupSize: Int, clusters: Bool, seed: UInt64) throws
    -> EmbeddingTable {
    var stream = Stream(seed), data = Data()
    let groups = width / groupSize, words = width * bits / 32
    func put<T>(_ value: T) { withUnsafeBytes(of: value) { data.append(contentsOf: $0) } }
    var offsets = [0]
    for _ in 0..<rows * words { put(UInt32(truncatingIfNeeded: stream.state.next()).littleEndian) }
    offsets.append(data.count)
    for part in 0..<2 {
        for _ in 0..<rows * groups { put((Float16(stream.uniform()) / 8 - (part == 0 ? 0 : 0.5)).bitPattern.littleEndian) }
        offsets.append(data.count)
    }
    var ids = Array(0..<Int32(rows))
    for i in ids.indices.reversed() { ids.swapAt(i, stream.int(0..<i + 1)) }
    for id in ids { put(id.littleEndian) }
    offsets.append(data.count)
    func entry(_ name: String, _ dtype: String, _ shape: [Int], _ i: Int) -> String {
        #""\#(name)": {"dtype": "\#(dtype)", "shape": \#(shape), "data_offsets": [\#(offsets[i]), \#(offsets[i + 1])]}"#
    }
    let header = "{" + [entry("e", "U32", [rows, words], 0), entry("s", "F16", [rows, groups], 1),
                        entry("b", "F16", [rows, groups], 2), entry("ids", "I32", [rows], 3)].joined(separator: ", ") + "}"
    var file = Data()
    withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { file.append(contentsOf: $0) }
    try scratch.write("t/embedding.safetensors", file + Data(header.utf8) + data)
    try scratch.write("t/embedding.json", #"{"format": {"kind": "affine", "bits": \#(bits), "group_size": \#(groupSize)}, "#
                      + #""tensors": ["e", "s", "b"]\#(clusters ? #", "beside": ["ids"]"# : "")}"#)
    return try EmbeddingTable(directory: scratch.url.appendingPathComponent("t"))
}

/// The rows a table of few-valued codes gathers are its dequantized rows, scaled in float32 and rounded once, bit for
/// bit: whole rows and columns that start and end inside a group or a word, each id in its own column.
@Test func gatheredRowsAreTheDequantizedOnes() throws {
    for (bits, groupSize) in [(2, 64), (4, 64), (4, 32), (4, 8)] {
        let scratch = try Scratch()
        let table = try affineTable(scratch, rows: 50, width: 256, bits: bits, groupSize: groupSize, clusters: false, seed: 9)
        #expect(table.gathers)
        for (columns, scale) in [(0..<256, Float(16)), (64..<128, 1), (3..<4, 0.7), (37..<201, 39.191837)] {
            let ids = [7, 0, 49, 7, 13], out = try Tensor(.float16, [1, columns.count, 1, ids.count + 1])
            out.halves().update(repeating: 5)
            try table.gather(ids + [nil], columns: columns, scale: scale, into: out.halves().baseAddress!, stride: ids.count + 1)
            var row = [Float](repeating: 0, count: 256)
            for (j, id) in ids.enumerated() {
                try row.withUnsafeMutableBufferPointer { try table.row(id, groups: 0..<256 / groupSize, into: $0.baseAddress!) }
                let got = (0..<columns.count).map { out.halves()[$0 * 6 + j].bitPattern }
                #expect(got == columns.map { Float16(row[$0] * scale).bitPattern }, "\(bits) bits, \(columns), row \(id)")
            }
            #expect((0..<columns.count).allSatisfy { out.halves()[$0 * 6 + 5] == 5 }, "a nil id's column is left as it is")
        }
        #expect(throws: SolitonError.self) {
            try table.gather([50], columns: 0..<4, scale: 1, into: try Tensor(.float16, [4]).halves().baseAddress!, stride: 1)
        }
    }
}

/// A 4-bit table's pick among clusters, of a few or of enough to share between cores, is the token of the highest
/// product, as computed one value at a time; of equal ones, the first cluster's first.
@Test func aPickAmongClustersIsTheHighestProducts() throws {
    let scratch = try Scratch()
    let table = try affineTable(scratch, rows: 512, width: 128, bits: 4, groupSize: 64, clusters: true, seed: 4)
    var stream = Stream(8)
    for trial in 0..<20 {
        let h = (0..<128).map { _ in Float(stream.uniform()) - 0.5 }
        let clusters = trial % 2 == 0 ? [3, 60, 17, 5 + trial] : (0..<32).map { ($0 * 37 + trial) % 64 }
        let ids = try #require(table.ordering), size = 512 / 64
        let token = try table.likeliest(of: clusters, among: 64, given: h)
        var row = [Float](repeating: 0, count: 128)
        func score(_ id: Int) throws -> Double {
            try row.withUnsafeMutableBufferPointer { try table.row(id, groups: 0..<2, into: $0.baseAddress!) }
            return zip(row, h).reduce(0) { $0 + Double($1.0) * Double($1.1) }
        }
        let order = table.data.withUnsafeBytes { raw in
            clusters.flatMap { c in
                (c * size..<(c + 1) * size).map { Int(raw.loadUnaligned(fromByteOffset: ids.offset + 4 * $0, as: Int32.self)) }
            }
        }
        let scores = try order.map { (try score($0), $0) }, best = scores.max { $0.0 < $1.0 }!
        #expect(order.contains(Int(token)))
        #expect(try score(Int(token)) > best.0 - 1e-4, "trial \(trial)")       // float32 sums, in another order
        #expect(try table.likeliest(of: clusters, among: 64, given: [Float](repeating: 0, count: 128)) == order[0])
    }
    #expect(throws: SolitonError.self) { _ = try table.likeliest(of: [64], among: 64, given: [Float](repeating: 0, count: 128)) }
}

/// Shards wider than the blocks the merge reads by, of any number of rows: score k of row i of a shard (1, V_j, 1, S)
/// at [i, start of the shard + k].
@Test func logitsOfSeveralRowsMergeByRow() throws {
    for s in [1, 2, 3, 8] {
        let shards = try [1500, 1024, 37].enumerated().map { j, width in
            let shard = try Tensor(.float16, [1, width, 1, s])
            for k in 0..<width { for i in 0..<s { shard.halves()[k * s + i] = Float16(j * 4 + i) + Float16(k) / 1024 } }
            return shard
        }
        let outputs = try HostOps.outputs("host.logits_merge", shards, [:], table: nil).map { try Tensor($0.0, $0.1) }
        let out = try HostOps.run("host.logits_merge", shards, [:], into: outputs, greedy)[0]
        #expect(out.shape == [s, 2561] && out.dtype == .float32)
        for i in 0..<s {
            let row = Array(out.floats()[i * 2561..<(i + 1) * 2561])
            let want = [1500, 1024, 37].enumerated().flatMap { j, width in
                (0..<width).map { Float(Float16(j * 4 + i) + Float16($0) / 1024) }
            }
            #expect(row == want, "row \(i) of \(s)")
        }
    }
}

/// The sha256 of fp16 bit patterns, little-endian, in order.
func digest(_ tensors: [Tensor]) -> String {
    var hasher = SHA256()
    for t in tensors {
        precondition(t.dtype == .float16)
        hasher.update(bufferPointer: UnsafeRawBufferPointer(start: t.pointer, count: t.byteCount))
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

@Test func ropeTablesAndMasksMatchTheInterpreterAtEveryPositionOfABucket() throws {
    let d = try Fixtures.json("host_ops.json")["digests"]!
    for name in ["rope_decode", "rope_prefill"] {
        let attrs = d[name]!["attrs"]!.object!, range = d[name]!["offsets"]!.array!.map { $0.int! }
        let shapes = try HostOps.outputs("host.rope_tables", [try int(0, shape: [])], attrs, table: nil)
        let cos = try Tensor(shapes[0].0, shapes[0].1), sin = try Tensor(shapes[1].0, shapes[1].1)
        var hasher = SHA256()
        for p in stride(from: range[0], to: range[1], by: range[2]) {
            _ = try HostOps.run("host.rope_tables", [try int(p, shape: [])], attrs, into: [cos, sin], greedy)
            for t in [cos, sin] { hasher.update(bufferPointer: UnsafeRawBufferPointer(start: t.pointer, count: t.byteCount)) }
        }
        #expect(hasher.finalize().map { String(format: "%02x", $0) }.joined() == d[name]!["sha256"]!.string!, "\(name)")
    }
    let decode = d["mask_decode"]!, prefill = d["mask_prefill"]!
    var masks: [Tensor] = []
    for p in decode["positions"]!.array!.map({ $0.int! }) {
        let attrs = decode["attrs"]!.object!
        let out = try HostOps.outputs("host.make_mask", [try int(p, shape: [])], attrs, table: nil)[0]
        masks.append(try HostOps.run("host.make_mask", [try int(p, shape: [])], attrs, into: [try Tensor(out.0, out.1)],
                                     greedy)[0])
    }
    #expect(digest(masks) == decode["sha256"]!.string!)
    masks = []
    for chunk in prefill["chunks"]!.array! {
        let (p, n) = (chunk.array![0].int!, chunk.array![1].int!), attrs = prefill["attrs"]!.object!
        let args = [try int(p, shape: []), try int(n)]
        let out = try HostOps.outputs("host.make_mask", args, attrs, table: nil)[0]
        masks.append(try HostOps.run("host.make_mask", args, attrs, into: [try Tensor(out.0, out.1)], greedy)[0])
    }
    #expect(digest(masks) == prefill["sha256"]!.string!)
}

@Test func aWindowIsNoWiderThanTheCacheAndEndsInsideIt() throws {
    let cache = try Tensor(.float16, [1, 2, 1, 8])
    func window(_ w: Int, _ offset: Int) throws -> Tensor {
        let args = [cache, try int(offset, shape: [])], attrs = ["window": JSON.number("\(w)")]
        let out = try HostOps.outputs("host.kv_window", args, attrs, table: nil)[0]
        return try HostOps.run("host.kv_window", args, attrs, into: [try Tensor(out.0, out.1)], greedy)[0]
    }
    #expect(try window(8, 8).shape == [1, 2, 1, 8])
    #expect(throws: SolitonError.self) { _ = try window(9, 0) }
    #expect(throws: SolitonError(.capacity, "the KV cache holds 8 positions; a window that ends at 9 is past it")) {
        _ = try window(4, 9)
    }
    let mask: [String: JSON] = ["capacity": .number("8"), "chunk": .number("1"), "window": .number("4"),
                                "pattern": .string("readonly_io")]
    #expect(throws: SolitonError.self) {
        try HostOps.makeMask([try int(0, shape: [])], mask, try Tensor(.float16, [1, 9, 1, 1]))
    }
}

@Test func aKVStoreRefusesToWritePastTheCache() throws {
    let cache = try Tensor(.float16, [1, 2, 1, 8]), new = try Tensor(.float16, [1, 2, 1, 4])
    #expect(throws: SolitonError(.capacity, "the KV cache holds 8 positions; writing 4 at 5 overflows it")) {
        _ = try HostOps.kvStore([cache, new, try int(5, shape: [])])
    }
    _ = try HostOps.kvStore([cache, new, try int(5, shape: []), try int(3)])     // three real columns fit
    #expect(throws: SolitonError.self) { _ = try HostOps.kvStore([cache, new, try int(0, shape: []), try int(5)]) }
    // of several caches: as many channels as they have together, one capacity, and no fewer arguments than it says
    let other = try Tensor(.float16, [1, 3, 1, 8]), both = try Tensor(.float16, [1, 5, 1, 4]), at = try int(4, shape: [])
    #expect(try HostOps.kvStore([cache, other, both, at], ["caches": .number("2")]).count == 2)
    #expect(throws: SolitonError.self) { try HostOps.kvStore([cache, other, new, at], ["caches": .number("2")]) }
    #expect(throws: SolitonError.self) { try HostOps.kvStore([cache, both, at], ["caches": .number("3")]) }
    #expect(throws: SolitonError.self) { try HostOps.kvStore([cache, both, at], ["caches": .number("0")]) }
    let shorter = try Tensor(.float16, [1, 3, 1, 6])
    #expect(throws: SolitonError.self) { try HostOps.kvStore([cache, shorter, both, at], ["caches": .number("2")]) }
    #expect(throws: SolitonError.self) {
        try HostOps.outputs("host.kv_window", [cache, shorter, at], ["window": .number("4")], table: nil)
    }
}

/// A KV cache on an IOSurface-backed pixel buffer: contiguous like a page-aligned tensor, the host's writes through its
/// pointer visible to Core ML once it is handed to the device, and the host's again after; a layout the pixel buffer
/// would pad is refused, and the runtime then keeps page-aligned memory.
@Test func aSurfaceTensorHandsTheHostsWritesToTheDevice() throws {
    let t = try #require(Tensor.surface([1, 8, 1, 64]))
    #expect(t.isSurface && t.dtype == .float16 && t.count == 512)
    #expect(try t.multiArray.strides.map(\.intValue) == Tensor.strides([1, 8, 1, 64]))
    #expect(t.halves().allSatisfy { $0 == 0 })
    for i in 0..<t.count { t.halves()[i] = Float16(i % 97) }
    t.releaseToDevice()
    let seen = try t.multiArray.withUnsafeBytes { raw in Array(raw.bindMemory(to: Float16.self).prefix(512)) }
    #expect(seen == (0..<512).map { Float16($0 % 97) })
    try t.reclaimForHost()
    t.halves()[3] = 1000
    t.releaseToDevice()
    t.releaseToDevice()                                      // handing it over twice is harmless
    #expect(try t.multiArray.withUnsafeBytes { $0.bindMemory(to: Float16.self)[3] } == 1000)
    try t.reclaimForHost()
    try t.reclaimForHost()
    #expect(Tensor.surface([5]) == nil && Tensor.surface([1, 0, 1, 4]) == nil)
    #expect(Tensor.surface([1, 1 << 62, 1, 16]) == nil)     // an overflowing shape: the page-aligned init refuses it
    #expect(throws: SolitonError.self) { _ = try Tensor(.float16, [1, 1 << 62, 1, 16]) }
    // The tiny bundle's caches (the binding's tests) and the 27B's get surfaces.
    #expect(Tensor.surface([1, 128, 1, 128])?.isSurface == true && Tensor.surface([1, 1024, 1, 8192])?.isSurface == true)
}

/// A surface whose rows are padded, as the Neural Engine lays out narrow ones: its elements are counted, read, copied,
/// zeroed and merged without the padding, and a KV cache stored from it holds what it does from contiguous memory.
@Test func aPaddedSurfaceReadsAsItsElements() throws {
    #expect(Tensor.surface([1, 6, 1, 3]) == nil)
    let t = try #require(Tensor.surface([1, 6, 1, 3], padded: true)), plain = try Tensor(.float16, [1, 6, 1, 3])
    #expect(t.count == 18 && t.rowStride > 3 && !t.isContiguous && t.halves().count == 6 * t.rowStride)
    t.halves().update(repeating: 77)
    for i in 0..<18 {
        HostOps.store(t, i, Float(i))
        plain.halves()[i] = Float16(i)
    }
    #expect((0..<18).allSatisfy { t.halves()[$0 / 3 * t.rowStride + $0 % 3] == Float16($0) } && t.halves()[3] == 77)
    #expect((0..<18).map { t.float(at: $0) } == (0..<18).map(Float.init))
    let copy = try Tensor(.float16, [1, 6, 1, 3]).copy(from: t)
    #expect(Array(copy.halves()) == Array(plain.halves()))
    let array = try MLMultiArray(shape: [1, 6, 1, 3], dataType: .float16)
    for i in 0..<18 { array[i] = NSNumber(value: 40 - i) }
    try StridedCopy.copy(array, into: t)
    #expect((0..<18).map { t.float(at: $0) } == (0..<18).map { Float(40 - $0) })
    let back = try MLMultiArray(shape: [1, 6, 1, 3], dataType: .float16)
    try StridedCopy.copy(t, into: back)
    #expect((0..<18).allSatisfy { back[$0].intValue == 40 - $0 })
    for i in 0..<18 { plain.halves()[i] = Float16(40 - i) }
    let caches = try [t, plain].map { new in
        let cache = try Tensor(.float16, [1, 6, 1, 8])
        _ = try HostOps.kvStore([cache, new, try int(2, shape: [])])
        return Array(cache.halves())
    }
    #expect(caches[0] == caches[1])
    t.zero()
    #expect(t.halves().allSatisfy { $0 == 0 })
}

/// A call holds its surface inputs unlocked (Core ML sees the host's writes), and every one is locked for the host
/// again afterwards, when the call throws as when it returns, a tensor bound twice included; host writes check it.
@Test func aCallHandsItsSurfacesToTheDeviceAndBack() throws {
    let a = try #require(Tensor.surface([1, 8, 1, 64])), b = try #require(Tensor.surface([1, 4, 1, 128]))
    func unlocked(_ t: Tensor) -> Bool { !t.isLockedForHost && CVPixelBufferGetBaseAddress(t.surface!) == nil }
    var released = 0
    let seen = try Tensor.handedToDevice([a, b, a], released: &released) { (unlocked(a), unlocked(b)) }
    #expect(seen == (true, true) && released == 2)
    #expect(a.isLockedForHost && b.isLockedForHost && CVPixelBufferGetBaseAddress(a.surface!) == UnsafeMutableRawPointer(a.pointer))
    #expect(throws: SolitonError(.runtime, "the call failed")) {
        try Tensor.handedToDevice([a, b], released: &released) { () -> Int in
            #expect(unlocked(a) && unlocked(b))
            throw SolitonError(.runtime, "the call failed")
        }
    }
    #expect(a.isLockedForHost && b.isLockedForHost)
    a.releaseToDevice()                                      // as if taking it back had failed after a call
    try a.ensureHostAccess()
    #expect(a.isLockedForHost)
    let plain = try Tensor(.float16, [1, 4, 1, 16])
    #expect(plain.isLockedForHost && !plain.isSurface)
}

/// A state a call took and returned stays with the device, unlocked: a snapshot, a restore and a reset each take it
/// back before they touch its memory, and so does a host step that reads it.
@Test func aStateLeftWithTheDeviceIsTakenBackBeforeTheHostTouchesIt() throws {
    let states = [StateSpec(kind: "conv", layers: [0], shapePerLayer: [1, 8, 1, 64], dtype: "fp16", names: ["conv"],
                            buckets: [], pattern: nil)]
    let steps = [step(0, op: "host.mix", inputs: ["conv[0]"], outputs: ["x"])]
    let runtime = Runtime(bundle: BundleManifest(url: URL(fileURLWithPath: "/nonexistent"), component: "text",
                                                 states: states, functions: [:], programs: ["p": steps]),
                          loader: FakeLoader())
    var seen: [Float16] = []
    runtime.hostOverride = { _, _, args in
        seen.append(args[0].halves()[511])
        return [args[0]]
    }
    let session = try runtime.session(), state = try session.value("conv[0]", [:]), snapshot = StateSnapshot()
    #expect(state.isSurface && state.isCarriedState)
    state.halves()[511] = 3
    #expect(state.releaseToDevice())
    try session.snapshot(into: snapshot)
    #expect(state.isLockedForHost && snapshot.values["conv[0]"]!.halves()[511] == 3)
    state.halves()[511] = 5
    #expect(state.releaseToDevice())
    _ = try session.run("p", [[:]], keep: true)
    #expect(state.isLockedForHost && seen == [5] && state.releaseToDevice())
    try session.restore(snapshot)
    #expect(state.isLockedForHost && state.halves()[511] == 3 && state.releaseToDevice())
    try session.reset()
    #expect(state.isLockedForHost && state.halves()[511] == 0)
}

/// Host writes to a KV cache that a call left handed to the device lock it again first: the KV store, a session's
/// reset and a result assigned to the cache.
@Test(.opensABundle) func hostWritesTakeASurfaceCacheBack() throws {
    let cache = try #require(Tensor.surface([1, 4, 1, 64])), new = try Tensor(.float16, [1, 4, 1, 1])
    new.halves()[0] = 3
    cache.releaseToDevice()
    _ = try HostOps.kvStore([cache, new, try int(2, shape: [])])
    #expect(cache.isLockedForHost && cache.halves()[2] == 3)
    let scratch = try Scratch()
    let runtime = try Runtime(url: try twoSegments(scratch), loader: FakeLoader())
    let session = try runtime.session()
    let state = try #require(Tensor.surface([1, 4, 1, 16]) ?? Tensor.surface([1, 4, 1, 64]))
    session.persistent["kv_k[0]"] = state
    state.releaseToDevice()
    try session.reset()
    #expect(state.isLockedForHost)
    state.releaseToDevice()
    var local: [String: Tensor] = [:]
    try session.assign("kv_k[0]", try Tensor(.float16, state.shape), &local)
    #expect(state.isLockedForHost)
}

/// Sizes that overflow are refused, not trapped: a tensor's, a mask's from its attributes.
@Test func overflowingSizesAreRefused() throws {
    #expect(throws: SolitonError.self) { _ = try Tensor(.float16, [4611686018427387904, 4]) }
    #expect(throws: SolitonError.self) { _ = try Tensor(.float32, [1 << 61, 2]) }
    #expect(throws: SolitonError.self) {
        _ = try HostOps.outputs("host.make_mask", [], ["capacity": .number("\(Int.max)"), "chunk": .number("1")], table: nil)
    }
    #expect(throws: SolitonError.self) {
        _ = try HostOps.outputs("host.conv_select", [], ["window": .number("\(Int.max)"), "chunk": .number("1")], table: nil)
    }
}

/// Work shared between cores: every index once, in at most four parts of the least size or more, the results in order; a
/// part's error is the call's. The windows of many caches are then those of each alone.
@Test func workInPartsIsTheWorkInOrder() throws {
    for count in 0..<40 {
        for least in 1...9 {
            let parts = try HostOps.inParts(count, atLeast: least) { $0 }
            #expect(parts.flatMap { Array($0) } == Array(0..<count) && parts.count <= 4)
            #expect(parts.count == 1 || parts.allSatisfy { $0.count >= least })
        }
    }
    #expect(throws: SolitonError.self) {
        _ = try HostOps.inParts(40, atLeast: 1) { if $0.contains(39) { throw SolitonError.runtime("the last part") } }
    }
    let caches = try (0..<26).map { i in
        let cache = try Tensor(.float16, [1, 2 + i % 3, 1, 16])
        for k in 0..<cache.count { cache.halves()[k] = Float16(100 * i + k) }
        return cache
    }
    let at = try Tensor(.int32, []), attrs: [String: JSON] = ["window": .number("6")]
    func window(_ caches: [Tensor]) throws -> [Int] {
        let args = caches + [at], outputs = try HostOps.outputs("host.kv_window", args, attrs, table: nil)
        let made = try HostOps.run("host.kv_window", args, attrs, into: outputs.map { try Tensor($0.0, $0.1) }, greedy)
        return Fixtures.bits(made[0])
    }
    for offset in [0, 4, 16] {
        at.ints()[0] = Int32(offset)
        #expect(try window(caches) == caches.flatMap { try window([$0]) })
    }
}
