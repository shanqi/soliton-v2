import Foundation
@testable import SolitonRuntime
import Testing

/// The bundle reader refuses what the Python reader refuses, with its messages; the runtime refuses what the
/// prototype does not implement; the content hash is the bundle writer's, and refuses a symbolic link as it does;
/// no path a manifest names leaves the bundle; JSON reads and dumps as Python's does.

func manifest(_ change: [String: String] = [:]) throws -> JSON {
    var fields: [String: String] = [
        "format": "\"soliton-bundle\"", "format_version": "1",
        "backend": #"{"kind": "coreml", "min_os": {"macOS": "27.0.1"}}"#,
        "components": #"[{"name": "text", "states": [{"kind": "kv"}], "step_programs": {"decode": [{"op": "predict"}]}}]"#,
        "pipelines": #"[{"name": "chat", "driver": "autoregressive"}]"#,
    ]
    fields.merge(change) { $1 }
    let text = "{" + fields.map { "\"\($0.key)\": \($0.value)" }.joined(separator: ", ") + "}"
    return try JSON.parse(Array(text.utf8))
}

@Test(arguments: [
    (["format_version": "2"], "format soliton-bundle 2"),
    (["components": #"[{"name": "text", "states": [{"kind": "lru"}], "step_programs": {}}]"#], "unknown state kind lru"),
    (["components": #"[{"name": "text", "states": [], "step_programs": {"d": [{"op": "host.gather"}]}}]"#],
     "unknown op host.gather"),
    (["pipelines": #"[{"name": "chat", "driver": "lookahead"}]"#], "unknown driver lookahead"),
    (["backend": #"{"kind": "coreml", "min_os": {"macOS": "99.0"}}"#], "needs macOS 99.0"),
    (["components": #"[{"name": "text", "states": [{"kind": "kv", "window": 4}], "step_programs": {}}]"#],
     "a kv state has unknown fields window"),
    (["components": #"[{"name": "text", "states": [], "step_programs": {"d": [{"op": "predict", "cache": 1}]}}]"#],
     "a predict step with unknown fields cache"),
    (["components": #"[{"name": "text", "states": [], "step_programs": {"d": [{"op": "host.sample", "seed": 1}]}}]"#],
     "a host.sample step with unknown fields seed"),
    (["components": #"[{"name": "text", "states": [], "step_programs": {"d": [{"op": "host.embedding_lookup", "table": "host/rows", "scale": 2.0}]}}]"#],
     "a host.embedding_lookup step with unknown fields scale"),
    (["pipelines": #"[{"name": "chat", "driver": "autoregressive", "speed": 2}]"#], "pipeline chat: unknown fields speed"),
    (["pipelines": #"[{"name": "chat", "driver": "autoregressive", "host": {"embedding": "e", "lm_head": "h"}}]"#],
     "pipeline chat host: unknown fields lm_head"),
    (["pipelines": #"[{"name": "chat", "driver": "autoregressive", "host": {"rope": {"partial_dims": 4, "yarn": 1}}}]"#],
     "pipeline chat host rope: unknown fields yarn"),
])
func theReaderRefusesWhatItDoesNotKnow(change: [String: String], message: String) throws {
    #expect(BundleSchema.refusals(try manifest(), osVersion: "27.2").isEmpty)
    let problems = BundleSchema.refusals(try manifest(change), osVersion: "27.2")
    #expect(problems.contains { $0.contains(message) }, "\(problems)")
}

@Test func theReaderTakesABIs2SpeculativeDriver() throws {
    // ABI 2's driver: a pipeline that names a target component and its drafter (ADR-048)
    let change = ["pipelines": #"[{"name": "chat", "driver": "autoregressive"}, "#
                  + #"{"name": "speculative", "driver": "speculative", "components": ["text", "mtp"]}]"#]
    #expect(BundleSchema.refusals(try manifest(change), osVersion: "27.2").isEmpty)
    #expect(BundleSchema.drivers == ["autoregressive", "speculative"])
}

@Test func theReaderComparesVersionsAsPythonDoes() {
    #expect(BundleSchema.versionTuple("27.0.1") == [27, 0, 1])
    #expect(BundleSchema.versionTuple("") == [0])
    #expect(!BundleSchema.versionTuple("27.2").lexicographicallyPrecedes(BundleSchema.versionTuple("27.0.1")))
    #expect(BundleSchema.versionTuple("27.0").lexicographicallyPrecedes(BundleSchema.versionTuple("27.0.1")))
}

@Test(arguments: [
    (#""op": "host.decay_scale""#, "host op host.decay_scale"),
    (#""repeat": 2"#, "predict steps with repeat"),
    (#""pattern": "state_blend""#, "KV pattern state_blend"),
    (#""decay": "scaled""#, "scaled decay"),
    (#""kv_store_pattern": "state_blend""#, "host.kv_store pattern state_blend"),
    (#""named": 1"#, "named host-step bindings"),
    (#""alias": 1"#, "host.kv_store results bound to another name"),
])
func theRuntimeRefusesWhatItDoesNotImplement(change: String, message: String) throws {
    let scratch = try Scratch()
    let url = try syntheticBundle(scratch) { text in
        var t = text
        switch change {
        case #""op": "host.decay_scale""#:
            t = t.replacingOccurrences(of: #""decode_t16": ["#, with: #""decode_t16": [{"op": "host.decay_scale"},"#)
        case #""repeat": 2"#:
            t = t.replacingOccurrences(of: #""out": {"hidden_out": "h_out"}}"#, with: #""out": {"hidden_out": "h_out"}, "repeat": 2}"#)
        case #""pattern": "state_blend""#:
            t = t.replacingOccurrences(of: #""pattern": "readonly_io""#, with: #""pattern": "state_blend""#)
        case #""decay": "scaled""#:
            t = t.replacingOccurrences(of: #""states": [{"kind": "kv""#, with:
                #""states": [{"kind": "recurrent", "layers": [0], "shape_per_layer": [1], "dtype": "fp16", "names": ["r"], "update": "overwrite", "decay": "scaled"}, {"kind": "kv""#)
        case #""kv_store_pattern": "state_blend""#:
            t = t.replacingOccurrences(of: #"{"op": "host.sample""#, with:
                #"{"op": "host.kv_store", "pattern": "state_blend", "in": ["kv_k[0]", "h", "position"], "out": ["kv_k[0]"]}, {"op": "host.sample""#)
        case #""named": 1"#:
            t = t.replacingOccurrences(of: #""in": ["shard"]"#, with: #""in": {"a": "shard"}"#)
        default:
            t = t.replacingOccurrences(of: #"{"op": "host.sample""#, with:
                #"{"op": "host.kv_store", "pattern": "readonly_io", "in": ["kv_k[0]", "h", "position"], "out": ["alias"]}, {"op": "host.sample""#)
        }
        return t
    }
    do {
        _ = try BundleManifest(url: url, osVersion: "27.2")
        Issue.record("the runtime read a bundle that asks for \(message)")
    } catch let e as SolitonError {
        #expect(e.kind == .format && e.message.contains(message), "\(e.message)")
    }
}

@Test func aTwoPartDecayIsReadAsTheDevicesAlone() throws {
    // ADR-052: a recurrent state held as two fp16 halves, both ordinary bindings; the runtime has nothing to do for it
    let scratch = try Scratch()
    let url = try syntheticBundle(scratch) { text in
        text.replacingOccurrences(of: #""states": [{"kind": "kv""#, with:
            #""states": [{"kind": "recurrent", "layers": [0], "shape_per_layer": [1], "dtype": "fp16", "names": ["r", "r_lo"], "update": "overwrite", "decay": "two_part"}, {"kind": "kv""#)
    }
    let bundle = try BundleManifest(url: url, osVersion: "27.2")
    let recurrent = try #require(bundle.states.first { $0.kind == "recurrent" })
    #expect(recurrent.bindings == ["r[0]", "r_lo[0]"])
}

@Test(arguments: ["26.7.3", "27.0", "27.0.1", "27.2", "99.0"])
func theTestsThatOpenABundleAreSkippedExactlyWhereTheReaderRefusesIt(_ version: String) throws {
    let scratch = try Scratch()
    let url = try syntheticBundle(scratch)
    var refused = false
    do { _ = try BundleManifest(url: url, osVersion: version) } catch let e as SolitonError {
        #expect(e.kind == .unsupportedOS, "\(e.message)")
        refused = true
    }
    #expect(opensBundles(version) == !refused)
}

@Test func aBundleNeedingANewerOSIsRefusedAsSuch() throws {
    let scratch = try Scratch()
    let url = try syntheticBundle(scratch, minOS: "99.1")
    #expect(throws: SolitonError.self) { _ = try BundleManifest(url: url) }
    do { _ = try BundleManifest(url: url) } catch let e as SolitonError { #expect(e.kind == .unsupportedOS) }
    do {
        _ = try BundleManifest(url: scratch.url.appendingPathComponent("none"))
        Issue.record("read a bundle that is not there")
    } catch let e as SolitonError {
        #expect(e.kind == .io && e.message.contains("none: no readable manifest"), "\(e.message)")
    }
}

@Test func theReaderParsesTheSyntheticBundle() throws {
    let scratch = try Scratch()
    let b = try BundleManifest(url: try syntheticBundle(scratch), osVersion: "27.2")
    #expect(b.persistent == ["kv_k[0]"])
    #expect(b.states[0].shape(capacity: 16) == [1, 4, 1, 16])
    #expect(Set(b.functions.keys) == ["sb00.decode_t16", "head_00.head"])
    #expect(b.functions["sb00.decode_t16"]!.compiledURL(in: b.url).path.hasSuffix("components/text/compiled/sb00.mlmodelc"))
    #expect(b.programs["decode_t16"]!.map(\.op) == ["host.embedding_lookup", "predict", "predict", "host.logits_merge",
                                                    "host.sample"])
    #expect(b.eosTokenIDs == [1])
}

@Test func theContentHashIsTheBundleWriters() throws {
    let fixture = try Fixtures.json("content_hash.json")
    let scratch = try Scratch()
    for (rel, data) in fixture["files"]!.object! { try scratch.write(rel, Fixtures.bytes(data)) }
    #expect(try BundleSchema.contentHash(scratch.url) == fixture["sha256"]!.string!)
    try scratch.write("reports/bench/another.json", "{}")       // outside the hash
    #expect(try BundleSchema.contentHash(scratch.url) == fixture["sha256"]!.string!)
    try scratch.write("a/b", "changed")
    #expect(try BundleSchema.contentHash(scratch.url) != fixture["sha256"]!.string!)
}

/// The message of the `SolitonError` that `body` throws, or nil when it throws none.
func refusal(_ body: () throws -> Void) -> String? {
    do {
        try body()
        return nil
    } catch let e as SolitonError {
        return e.message
    } catch {
        return "\(error)"
    }
}

/// The synthetic bundle with its content hash in its manifest, as the bundle writer leaves one.
func hashedBundle(_ scratch: Scratch, change: (String) -> String = { $0 }) throws -> URL {
    let url = try syntheticBundle(scratch, change: change)
    let manifest = url.appendingPathComponent("manifest.json")
    let text = try String(contentsOf: manifest, encoding: .utf8)
    let hash = try BundleSchema.contentHash(url)
    try text.replacingOccurrences(of: #""content_hash": """#, with: "\"content_hash\": \"\(hash)\"")
        .write(to: manifest, atomically: true, encoding: .utf8)
    return url
}

@Test func theContentHashRefusesASymbolicLink() throws {
    // a directory behind a link was outside the hash (the walk passed it by), and a link to a file was followed
    let scratch = try Scratch()
    let fm = FileManager.default
    let url = try syntheticBundle(scratch)
    let hash = try BundleSchema.contentHash(url)
    try scratch.write("outside/weight.bin", "weights")
    let outside = scratch.url.appendingPathComponent("outside")
    try fm.createDirectory(at: url.appendingPathComponent("components"), withIntermediateDirectories: true)
    for (rel, target) in [("components/extra", outside), ("components/weight.bin", outside.appendingPathComponent("weight.bin"))] {
        let link = url.appendingPathComponent(rel)
        try fm.createSymbolicLink(at: link, withDestinationURL: target)
        let message = refusal { _ = try BundleSchema.contentHash(url) }
        #expect(message?.contains("\(rel) is a symbolic link; a bundle holds only directories and regular files") == true,
                "\(message ?? "hashed")")
        try fm.removeItem(at: link)
    }
    #expect(try BundleSchema.contentHash(url) == hash)
}

@Test(arguments: ["embedding", "package"], ["../outside/embedding", "host/../../outside/embedding", "ABSOLUTE", "LINKED"])
func theReaderRefusesAManifestPathThatLeavesTheBundle(field: String, path: String) throws {
    // only the schema's pattern kept these inside; the reader opened the table wherever the path led
    let scratch = try Scratch()
    let fm = FileManager.default
    _ = try BundleManifest(url: try syntheticBundle(scratch), osVersion: "27.2")
    let outside = scratch.url.appendingPathComponent("outside")
    try fm.createDirectory(at: outside, withIntermediateDirectories: true)
    try fm.copyItem(at: scratch.url.appendingPathComponent("b.soliton/host/embedding"),
                    to: outside.appendingPathComponent("embedding"))
    let named = ["ABSOLUTE": outside.appendingPathComponent("embedding").path, "LINKED": "host/embedding"][path] ?? path
    let url = try syntheticBundle(scratch) { text in
        field == "embedding"
            ? text.replacingOccurrences(of: #""embedding": "host/embedding""#, with: "\"embedding\": \"\(named)\"")
            : text.replacingOccurrences(of: #""package": "components/text/sb00.mlpackage""#,
                                        with: "\"package\": \"\(named)\"")
    }
    if path == "LINKED" {
        try fm.removeItem(at: url.appendingPathComponent("host"))
        try fm.createSymbolicLink(at: url.appendingPathComponent("host"), withDestinationURL: outside)
    }
    let message = refusal { _ = try BundleManifest(url: url, osVersion: "27.2") }
    let expected = path == "LINKED" ? "which passes the symbolic link host" : "names \(named), which leaves the bundle"
    #expect(message?.contains(expected) == true, "\(message ?? "read")")
}

@Test func aTamperedBundleIsRefusedWithTheHashCheckOn() throws {
    let scratch = try Scratch()
    let fm = FileManager.default
    let url = try hashedBundle(scratch)
    #expect(try BundleManifest(url: url, checkHash: true, osVersion: "27.2").persistent == ["kv_k[0]"])
    let table = url.appendingPathComponent("host/embedding/embedding.safetensors")
    let original = try Data(contentsOf: table)
    var changed = original
    changed[changed.count - 1] ^= 0x7f
    try changed.write(to: table)
    let message = refusal { _ = try BundleManifest(url: url, checkHash: true, osVersion: "27.2") }
    #expect(message?.contains("its files do not match its content hash") == true, "\(message ?? "read")")
    _ = try BundleManifest(url: url, osVersion: "27.2")                 // unchecked, as before: the caller's choice
    try original.write(to: table)
    _ = try BundleManifest(url: url, checkHash: true, osVersion: "27.2")
    // a directory behind a symbolic link: the hash walked past it, so such a bundle opened with the check on
    try scratch.write("outside/weight.bin", "weights")
    try fm.createDirectory(at: url.appendingPathComponent("components"), withIntermediateDirectories: true)
    try fm.createSymbolicLink(at: url.appendingPathComponent("components/extra"),
                              withDestinationURL: scratch.url.appendingPathComponent("outside"))
    let linked = refusal { _ = try BundleManifest(url: url, checkHash: true, osVersion: "27.2") }
    #expect(linked?.contains("components/extra is a symbolic link") == true, "\(linked ?? "read")")
}

@Test func jsonReadsAndDumpsAsPythonDoes() throws {
    let text = #"{"b": [1, 2.5, -0.0, 1e+16, 1e-06, 10000000.0, true, null], "a": "na\u00efve \ud834\udd1e \"q\" \\ \n\u007f", "é": {}}"#
    let value = try JSON.parse(Array(text.utf8))
    #expect(value.pythonDumps() == #"{"a": "na\u00efve \ud834\udd1e \"q\" \\ \n\u007f", "b": [1, 2.5, -0.0, 1e+16, 1e-06, 10000000.0, true, null], "\u00e9": {}}"#)
    #expect(value["b"]!.array![1].double == 2.5 && value["b"]!.array![0].int == 1)
    for bad in ["{", "[1,]", "{\"a\" 1}", "01", "\"\u{01}\"", "\"\\ud800\"", "1 2"] {
        #expect(throws: SolitonError.self, "\(bad)") { _ = try JSON.parse(Array(bad.utf8)) }
    }
    #expect(try JSON.parse(Array("NaN".utf8)).pythonDumps() == "NaN")
    // Python reads -0 as the integer 0, and an overflowing float as infinity.
    #expect(try JSON.parse(Array("[-0, -0.0, 1e400, -1E400, Infinity]".utf8)).pythonDumps()
            == "[0, -0.0, Infinity, -Infinity, Infinity]")
}

@Test func aMalformedEmbeddingTableIsRefusedNotTrapped() throws {
    let scratch = try Scratch()
    try scratch.write("t/embedding.json", #"{"format": {"kind": "fp16"}, "tensors": ["e"]}"#)
    func header(_ text: String, length: UInt64? = nil, data: Int = 0) -> Data {
        var bytes = Data()
        withUnsafeBytes(of: (length ?? UInt64(text.utf8.count)).littleEndian) { bytes.append(contentsOf: $0) }
        return bytes + Data(text.utf8) + Data(count: data)
    }
    for table in [header("{}", length: UInt64.max), header("{}", length: 1 << 40),
                  header(#"{"e": {"dtype": "F16", "shape": [2, 2], "data_offsets": [-8, 0]}}"#, data: 8),
                  header(#"{"e": {"dtype": "F16", "shape": [2, -2], "data_offsets": [0, -8]}}"#, data: 8),
                  header(#"{"e": {"dtype": "F16", "shape": [2, 2], "data_offsets": [8, 16]}}"#, data: 8)] {
        try scratch.write("t/embedding.safetensors", table)
        #expect(throws: SolitonError.self) { _ = try EmbeddingTable(directory: scratch.url.appendingPathComponent("t")) }
    }
}

@Test func aNonIntegerScalarIsRefusedNotTrapped() throws {
    let t = try Tensor(.float32, [])
    for v: Float in [.nan, .infinity, 2.5] {
        t.floats()[0] = v
        #expect(throws: SolitonError.self) { _ = try t.scalar() }
    }
    t.floats()[0] = 7
    #expect(try t.scalar() == 7)
    #expect(saturating(.nan) == 0 && saturating(.infinity) == .max && saturating(-1e20) == .min)
}

/// Floats dump as Python's `repr` writes them, from the shortest digits: positional notation up to 16 digits before
/// the point (9.5e15 is 9500000000000000.0) or 4 after it, exponent notation beyond.
@Test func floatsDumpAsPythonsRepr() throws {
    for f in try Fixtures.json("floats.json").array! {
        let value = Double(bitPattern: UInt64(f["bits"]!.string!)!), repr = f["repr"]!.string!
        #expect(JSON.pythonRepr(value) == repr, "\(value)")
        #expect(JSON.pythonNumber(repr) == repr)
    }
}

/// Sizes that overflow (a shape's product, the offsets' difference, an affine table's width) and entries that are
/// not integers are refused, not trapped.
@Test func anEmbeddingHeaderThatOverflowsIsRefused() throws {
    let scratch = try Scratch()
    func table(_ header: String, data: Int = 8) -> Data {
        var bytes = Data()
        withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { bytes.append(contentsOf: $0) }
        return bytes + Data(header.utf8) + Data(count: data)
    }
    let float = #"{"format": {"kind": "fp16"}, "tensors": ["e"]}"#
    let affine = #"{"format": {"kind": "affine", "bits": 2, "group_size": 64}, "tensors": ["e", "s", "b"]}"#
    for (described, header) in [
        (float, #"{"e": {"dtype": "F16", "shape": [4611686018427387904, 4], "data_offsets": [0, 8]}}"#),
        (float, #"{"e": {"dtype": "F16", "shape": [2, 2], "data_offsets": [2, -9223372036854775807]}}"#),
        (float, #"{"e": {"dtype": "F16", "shape": [2, "x", 2], "data_offsets": [0, 8]}}"#),
        (float, #"{"e": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8.5]}}"#),
        (affine, #"{"e": {"dtype": "U32", "shape": [0, 4611686018427387904], "data_offsets": [0, 0]}, "#
            + #""s": {"dtype": "F16", "shape": [0, 0], "data_offsets": [0, 0]}, "b": {"dtype": "F16", "shape": [0, 0], "data_offsets": [0, 0]}}"#),
    ] {
        try scratch.write("t/embedding.json", described)
        try scratch.write("t/embedding.safetensors", table(header))
        #expect(throws: SolitonError.self, "\(header)") {
            _ = try EmbeddingTable(directory: scratch.url.appendingPathComponent("t"))
        }
    }
}

/// Nesting past the parser's limit is refused instead of recursed into until the stack overflows; real manifests nest a
/// handful of levels.
@Test func deepNestingIsRefused() throws {
    let deep = String(repeating: "[", count: 50_000) + String(repeating: "]", count: 50_000)
    #expect(throws: SolitonError.self) { _ = try JSON.parse(Array(deep.utf8)) }
    let deepObject = String(repeating: #"{"a": "#, count: 65) + "1" + String(repeating: "}", count: 65)
    #expect(throws: SolitonError.self) { _ = try JSON.parse(Array(deepObject.utf8)) }
    let fine = String(repeating: "[", count: 64) + String(repeating: "]", count: 64)
    #expect(try JSON.parse(Array(fine.utf8)).array != nil)
}

/// A table with no rows (whose width nothing bounds), an affine width that is not a multiple of its groups, tensors not
/// named by strings and integer scales are refused.
@Test func malformedTablesAreRefused() throws {
    let scratch = try Scratch()
    func write(_ described: String, _ header: String, data: Int) throws {
        var bytes = Data()
        withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { bytes.append(contentsOf: $0) }
        try scratch.write("t/embedding.json", described)
        try scratch.write("t/embedding.safetensors", bytes + Data(header.utf8) + Data(count: data))
    }
    let float = #"{"format": {"kind": "fp16"}, "tensors": ["e"]}"#
    func affine(groups: Int) -> String {
        #"{"format": {"kind": "affine", "bits": 4, "group_size": \#(groups)}, "tensors": ["e", "s", "b"]}"#
    }
    let cases: [(String, String, Int)] = [
        (float, #"{"e": {"dtype": "F16", "shape": [0, 4611686018427387904], "data_offsets": [0, 0]}}"#, 0),
        (float, #"{"e": {"dtype": "F16", "shape": [4, 0], "data_offsets": [0, 0]}}"#, 0),
        (#"{"format": {"kind": "fp16"}, "tensors": ["e", 3]}"#, #"{"e": {"dtype": "F16", "shape": [1, 4], "data_offsets": [0, 8]}}"#, 8),
        // width 24 (3 words of 8 nibbles) in groups of 16
        (affine(groups: 16), #"{"e": {"dtype": "U32", "shape": [1, 3], "data_offsets": [0, 12]}, "#
            + #""s": {"dtype": "F16", "shape": [1, 1], "data_offsets": [12, 14]}, "b": {"dtype": "F16", "shape": [1, 1], "data_offsets": [14, 16]}}"#, 16),
        // integer scales
        (affine(groups: 8), #"{"e": {"dtype": "U32", "shape": [1, 1], "data_offsets": [0, 4]}, "#
            + #""s": {"dtype": "U32", "shape": [1, 1], "data_offsets": [4, 8]}, "b": {"dtype": "F16", "shape": [1, 1], "data_offsets": [8, 10]}}"#, 10),
    ]
    for (described, header, data) in cases {
        try write(described, header, data: data)
        #expect(throws: SolitonError.self, "\(header)") { _ = try EmbeddingTable(directory: scratch.url.appendingPathComponent("t")) }
    }
    // The same affine table in groups of 8 reads.
    try write(affine(groups: 8), #"{"e": {"dtype": "U32", "shape": [1, 3], "data_offsets": [0, 12]}, "#
              + #""s": {"dtype": "F16", "shape": [1, 3], "data_offsets": [12, 18]}, "b": {"dtype": "F16", "shape": [1, 3], "data_offsets": [18, 24]}}"#, data: 24)
    #expect(try EmbeddingTable(directory: scratch.url.appendingPathComponent("t")).width == 24)
}
