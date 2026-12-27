import Foundation
@testable import SolitonRuntime
import Testing

/// The fixtures tests/runtime/swift_fixtures.py writes from the compiler's interpreter.
enum Fixtures {
    static func json(_ name: String) throws -> JSON {
        let url = Bundle.module.resourceURL!.appendingPathComponent("Fixtures").appendingPathComponent(name)
        return try JSON.parse(Array(try Data(contentsOf: url)))
    }

    static func dtype(_ name: String) -> DType {
        ["fp16": DType.float16, "fp32": .float32, "int32": .int32][name]!
    }

    /// A fixture tensor: its dtype, shape and bit patterns.
    static func tensor(_ j: JSON) throws -> Tensor {
        let t = try Tensor(dtype(j["dtype"]!.string!), j["shape"]!.array!.map { $0.int! })
        for (i, b) in j["bits"]!.array!.enumerated() {
            switch t.dtype {
            case .float16: t.pointer.assumingMemoryBound(to: UInt16.self)[i] = UInt16(b.int!)
            case .float32: t.pointer.assumingMemoryBound(to: UInt32.self)[i] = UInt32(b.int!)
            case .int32: t.ints()[i] = Int32(b.int!)
            }
        }
        return t
    }

    /// A tensor's bit patterns, as the fixtures hold them.
    /// A fixture file's bytes.
    static func bytes(_ j: JSON) -> Data { Data(j.array!.map { UInt8($0.int!) }) }

    static func bits(_ t: Tensor) -> [Int] {
        (0..<t.count).map { i in
            switch t.dtype {
            case .float16: Int(t.pointer.assumingMemoryBound(to: UInt16.self)[i])
            case .float32: Int(t.pointer.assumingMemoryBound(to: UInt32.self)[i])
            case .int32: Int(t.ints()[i])
            }
        }
    }
}

/// A scratch directory, removed when the value is.
final class Scratch {
    let url: URL

    init() throws {
        url = FileManager.default.temporaryDirectory.appendingPathComponent("soliton-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }

    deinit { try? FileManager.default.removeItem(at: url) }

    func write(_ rel: String, _ data: Data) throws {
        let path = url.appendingPathComponent(rel)
        try FileManager.default.createDirectory(at: path.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: path)
    }

    func write(_ rel: String, _ text: String) throws { try write(rel, Data(text.utf8)) }
}

/// The macOS a synthetic bundle needs unless a test says otherwise: the bundle writer's minimum (`MIN_OS` in
/// compiler/soliton/bundle/__init__.py).
let bundleOS = "27.0.1"

/// Whether a macOS at `version` opens a bundle that needs `bundleOS`, by the reader's own comparison.
func opensBundles(_ version: String) -> Bool {
    !BundleSchema.versionTuple(version).lexicographicallyPrecedes(BundleSchema.versionTuple(bundleOS))
}

extension Trait where Self == ConditionTrait {
    /// For a test that opens a synthetic bundle as the running macOS, through `Runtime(url:)` or the C ABI, neither
    /// of which takes the version from its caller: on a macOS older than `bundleOS` the reader refuses the bundle
    /// before the test reaches what it tests, so the test is skipped there with that reason, as conftest.py skips
    /// the Python tests a bundle's OS check stops. A test of the reader alone names its version (`osVersion:`).
    static var opensABundle: Self {
        .enabled(if: opensBundles(BundleSchema.runningOS),
                 "needs macOS \(bundleOS) to open a bundle; this is \(BundleSchema.runningOS)")
    }
}

/// A bundle without compiled models: a manifest of one segment, one head shard and a KV state at capacity 16, and
/// the fixtures' fp16 embedding table (40 × 24). `change` edits the manifest's text before it is written.
func syntheticBundle(_ scratch: Scratch, minOS: String = bundleOS, change: (String) -> String = { $0 }) throws -> URL {
    let embedding = try Fixtures.json("host_ops.json")["embedding"]!.array!.first { $0["described"]!["parameter"]!.string == "e.weight" }!
    try scratch.write("b.soliton/host/embedding/embedding.safetensors", Fixtures.bytes(embedding["parts"]!))
    try scratch.write("b.soliton/host/embedding/embedding.json", embedding["described"]!.pythonDumps())
    let manifest = """
    {"format": "soliton-bundle", "format_version": 1, "status": "degraded",
     "backend": {"kind": "coreml", "min_os": {"macOS": "\(minOS)"}},
     "components": [{"name": "text", "kind": "decoder",
       "states": [{"kind": "kv", "layers": [0], "shape_per_layer": [1, 4, 1, "T"], "dtype": "fp16",
                   "names": ["kv_k"], "buckets": [16], "pattern": "readonly_io"}],
       "functions": [
         {"package": "components/text/sb00.mlpackage", "name": "decode_t16", "display_name": "d", "load": "eager",
          "inputs": [{"name": "hidden", "shape": [1, 24, 1, 1], "dtype": "fp16"}],
          "outputs": [{"name": "hidden_out", "shape": [1, 24, 1, 1], "dtype": "fp16"}]},
         {"package": "components/text/head_00.mlpackage", "name": "head", "load": "eager",
          "inputs": [{"name": "hidden", "shape": [1, 24, 1, 1], "dtype": "fp16"}],
          "outputs": [{"name": "logits", "shape": [1, 40, 1, 1], "dtype": "fp16"}]}],
       "step_programs": {"decode_t16": [
         {"op": "host.embedding_lookup", "in": "tokens", "out": "h",
          "attrs": {"shape": [1, 24, 1, 1], "dtype": "fp16"}},
         {"op": "predict", "function": "sb00.decode_t16", "in": {"hidden": "h"}, "out": {"hidden_out": "h_out"}},
         {"op": "predict", "function": "head_00.head", "in": {"hidden": "h_out"}, "out": {"logits": "shard"}},
         {"op": "host.logits_merge", "in": ["shard"], "out": ["logits"], "attrs": {}},
         {"op": "host.sample", "in": "logits", "out": "next_token"}]}}],
     "pipelines": [{"name": "chat", "driver": "autoregressive", "components": ["text"],
                    "host": {"embedding": "host/embedding", "rope": {"partial_dims": 8, "theta": 10000.0}}}],
     "eos_token_ids": [1], "content_hash": ""}
    """
    try scratch.write("b.soliton/manifest.json", change(manifest))
    return scratch.url.appendingPathComponent("b.soliton")
}

/// `seed` mixed with `values` in order, as the prototype's tests mix them.
func mixed(_ seed: Int, _ values: [Int]) -> Int {
    values.reduce(seed) { ($0 * 31 + $1) % 1_000_003 }
}

/// An int32 tensor of one value.
func int(_ value: Int, shape: [Int] = [1]) throws -> Tensor {
    let t = try Tensor(.int32, shape)
    t.ints()[0] = Int32(value)
    return t
}

/// A small, seedable stream for random programs.
struct Stream {
    var state: SplitMix64

    init(_ seed: UInt64) { state = SplitMix64(state: seed) }

    mutating func uniform() -> Double { state.uniform() }

    mutating func int(_ range: Range<Int>) -> Int { range.lowerBound + Int(state.next() % UInt64(range.count)) }

    mutating func choice<T>(_ items: [T]) -> T { items[int(0..<items.count)] }
}

func step(_ index: Int, op: String, function: String? = nil, inputs: [String] = [], outputs: [String]? = nil,
          named: [(String, String)] = [], out: [(String, String)] = [], states: [String] = [],
          attrs: [String: JSON] = [:]) -> Step {
    Step(index: index, op: op, function: function, namedInputs: named.map { Step.Port(port: $0.0, binding: $0.1) },
         namedOutputs: out.map { Step.Port(port: $0.0, binding: $0.1) }, inputs: inputs, outputs: outputs ?? [],
         namesOutputs: outputs != nil, states: states, attrs: attrs, pattern: op == "host.kv_store" ? "readonly_io" : nil,
         repeatCount: 1)
}
