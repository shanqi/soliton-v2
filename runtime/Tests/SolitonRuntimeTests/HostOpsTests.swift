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
