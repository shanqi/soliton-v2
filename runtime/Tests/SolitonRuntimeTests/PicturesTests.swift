import CSoliton
import Foundation
@testable import SolitonRuntime
import Testing

/// `host.image_patches` against the compiler's interpreter, bit for bit, on the cases tests/runtime/swift_fixtures.py
/// drew from `soliton.interp.pictures`, and the encoder that runs a component's programs on its outputs.

/// A picture as `drawn` of swift_fixtures.py, its rows `gap` bytes apart.
func drawn(_ height: Int, _ width: Int, gap: Int = 0) -> [UInt8] {
    var out = [UInt8](repeating: 77, count: height * (width * 3 + gap))
    for y in 0..<height {
        for x in 0..<width {
            for c in 0..<3 { out[y * (width * 3 + gap) + x * 3 + c] = UInt8(((x * x * 3 + y * 5 + x * y * c) >> 2) & 255) }
        }
    }
    return out
}

/// A table of learned positions (2, `longest`, `width`) as `positions` of swift_fixtures.py, at `rel` of `scratch`.
func positions(_ scratch: Scratch, _ rel: String, longest: Int, width: Int, axes: Int = 2) throws {
    let count = axes * longest * width, shape = [axes, longest, width]
    var header = Data("{\"p\": {\"dtype\": \"F16\", \"shape\": \(shape), \"data_offsets\": [0, \(2 * count)]}}".utf8)
    header.append(Data(repeating: 32, count: (8 - header.count % 8) % 8))
    var data = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header
    for i in 0..<count {
        withUnsafeBytes(of: Float16(Float(i * 37 % 1021 - 510) / 256).bitPattern.littleEndian) { data.append(contentsOf: $0) }
    }
    try scratch.write("\(rel)/embedding.safetensors", data)
    try scratch.write("\(rel)/embedding.json", #"{"parameter": "p", "format": {"kind": "fp16"}, "tensors": ["p"]}"#)
}

/// The op's outputs for a picture drawn at `size` (height, width).
func imagePatches(_ op: ImagePatches, _ table: EmbeddingTable, _ size: [Int], gap: Int = 0) throws -> [Tensor] {
    let out = try op.outputs(width: table.width).map { try Tensor($0.0, $0.1) }
    for t in out { for i in 0..<t.count { HostOps.store(t, i, Float(9)) } }       // each value is written, padding too
    let grid = try op.grid(width: size[1], height: size[0])
    try op.positions(grid, table: table, into: Array(out.dropFirst()))
    try drawn(size[0], size[1], gap: gap).withUnsafeBufferPointer {
        op.pixels(try Picture(pixels: $0.baseAddress!, width: size[1], height: size[0], rowBytes: size[1] * 3 + gap), grid,
                  into: out[0])
    }
    return out
}

@Test(arguments: [0, 5]) func aPicturesPatchesAreTheInterpretersBits(gap: Int) throws {
    let cases = try Fixtures.json("pictures.json"), scratch = try Scratch()
    for c in cases["small"]!.array! {
        let op = try ImagePatches(c["attrs"]!.object!), size = c["size"]!.array!.map { $0.int! }
        try positions(scratch, "small", longest: op.patches / op.cell, width: 8)
        let table = try EmbeddingTable(directory: scratch.url.appendingPathComponent("small"), rank: 3)
        for (got, want) in zip(try imagePatches(op, table, size, gap: gap), c["outputs"]!.array!) {
            #expect(got.shape == want["shape"]!.array!.map { $0.int! })
            #expect(Fixtures.bits(got) == want["bits"]!.array!.map { $0.int! }, "\(size)")
        }
    }
    for c in cases["large"]!.array! {
        let op = try ImagePatches(c["attrs"]!.object!), size = c["size"]!.array!.map { $0.int! }
        try positions(scratch, "large", longest: op.patches / op.cell, width: c["width"]!.int!)
        let table = try EmbeddingTable(directory: scratch.url.appendingPathComponent("large"), rank: 3)
        for (got, want) in zip(try imagePatches(op, table, size, gap: gap), c["digests"]!.array!) {
            #expect(digest([got]) == want.string!, "\(size) \(got.shape)")
        }
    }
}

@Test func aPictureKeepsItsProportionsInWholeCells() throws {
    func settings(_ change: (from: String, to: String) = ("", "")) throws -> [String: JSON] {
        let text = #"{"patch": 16, "cell": 3, "patches": 2520, "dims": 64, "base": 100.0}"#
        return try JSON.parse(Array(text.replacingOccurrences(of: change.from, with: change.to).utf8)).object!
    }
    let op = try ImagePatches(settings())
    #expect(try op.grid(width: 1280, height: 800) == .init(rows: 39, columns: 63))
    #expect(try op.grid(width: 4000, height: 30) == .init(rows: 3, columns: 193 * 3))
    #expect(try op.grid(width: 40000, height: 30) == .init(rows: 3, columns: 280 * 3))      // at most every cell
    #expect(try op.grid(width: 1, height: 60000) == .init(rows: 280 * 3, columns: 3))
    for (w, h) in [(0, 5), (5, 0), (-1, 5), (Picture.longest + 1, 5)] {
        #expect(throws: SolitonError.self) { try op.grid(width: w, height: h) }
    }
    for bad in [("2520", "2521"), ("64", "6"), ("3", "0"), ("100.0", "\"x\"")] {
        #expect(throws: SolitonError.self) { try ImagePatches(settings(bad)) }
    }
}

/// An encoder whose one function sums each cell's first pixel value and position into the rows' two values.
final class CellLoader: FunctionLoader, @unchecked Sendable {
    var loads: [String] = [], policies: [String] = [], calls = 0, fails = false

    func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction {
        loads.append(spec.key)
        policies.append(spec.computePolicy)
        return CellFunction(self)
    }
}

final class CellFunction: LoadedFunction, CallSite {
    let loader: CellLoader
    let outputs: [String: (DType, [Int])] = ["hidden_out": (.float16, [1, 2, 1, 3])]
    var inputs: [String: Tensor] = [:], out: Tensor?

    init(_ loader: CellLoader) { self.loader = loader }
    func makeState() throws -> FunctionState { throw SolitonError.runtime("no state") }
    func bind(inputs: [String: Tensor], outputs: [String: Tensor]) throws -> CallSite {
        self.inputs = inputs
        out = outputs["hidden_out"]
        return self
    }
    func run(state: FunctionState?) throws {
        loader.calls += 1
        if loader.fails { throw SolitonError.runtime("the call fails") }
        for (d, port) in ["hidden", "position_rows"].enumerated() {
            for i in 0..<3 {
                HostOps.store(out!, d * 3 + i, (0..<9).reduce(Float(0)) { $0 + inputs[port]!.float(at: i * 9 + $1) })
            }
        }
    }
}

/// `syntheticBundle` with a picture encoder of 27 patches in cells of 9, its rows 2 wide, as its second component.
func pictureBundle(_ scratch: Scratch, change: (String) -> String = { $0 }) throws -> URL {
    let encoder = """
    {"name": "vision", "kind": "encoder", "compute_policy": "gpu", "states": [],
     "functions": [{"package": "components/vision/vision_sb00.mlpackage", "name": "encode_s27", "load": "eager",
       "inputs": [{"name": "hidden", "shape": [1, 48, 1, 27]}, {"name": "position_rows", "shape": [1, 8, 1, 27]}],
       "outputs": [{"name": "hidden_out", "shape": [1, 2, 1, 3]}]}],
     "step_programs": {"encode_s27": [
       {"op": "host.image_patches", "table": "host/vision_positions", "in": "picture",
        "out": ["h", "position_rows", "cos", "sin", "key_mask"],
        "attrs": {"patch": 4, "cell": 3, "patches": 27, "dims": 8, "base": 100.0, "dtype": "fp16"}},
       {"op": "predict", "function": "vision_sb00.encode_s27", "in": {"hidden": "h", "position_rows": "position_rows"},
        "out": {"hidden_out": "h_out"}}]}}
    """
    try positions(scratch, "b.soliton/host/vision_positions", longest: 9, width: 8)
    return try syntheticBundle(scratch) { change($0.replacingOccurrences(of: "\"next_token\"}]}}],",
                                                                         with: "\"next_token\"}]}},\n\(encoder)],")) }
}

func encoder(_ url: URL, _ loader: FunctionLoader) throws -> PictureEncoder {
    try PictureEncoder(bundle: BundleManifest(url: url, component: "vision", osVersion: bundleOS), loader: loader)
}

@Test func anEncoderLoadsOnceAndGivesARowForEachCell() throws {
    let scratch = try Scratch(), loader = CellLoader(), pictures = try encoder(try pictureBundle(scratch), loader)
    #expect(pictures.width == 2 && pictures.limit == 3 && loader.loads.isEmpty)
    let table = try EmbeddingTable(directory: scratch.url.appendingPathComponent("b.soliton/host/vision_positions"), rank: 3)
    for size in [[30, 40], [40, 30], [12, 24], [30, 40]] {
        let made = try imagePatches(pictures.patches, table, size)
        let n = try pictures.rows(width: size[1], height: size[0])
        #expect(n == 2, "\(size)")
        var rows = [Float](repeating: -1, count: 3 * 2)
        let count = try rows.withUnsafeMutableBufferPointer { rows in
            try drawn(size[0], size[1]).withUnsafeBufferPointer {
                try pictures.encode(Picture(pixels: $0.baseAddress!, width: size[1], height: size[0], rowBytes: size[1] * 3),
                                    into: rows)
            }
        }
        #expect(count == n)
        for i in 0..<n {
            for d in 0..<2 {
                let want = (0..<9).reduce(Float(0)) { $0 + made[d].float(at: i * 9 + $1) }
                #expect(rows[i * 2 + d] == Float(Float16(want)), "\(size) row \(i) value \(d)")
            }
        }
        #expect(rows[(n * 2)...].allSatisfy { $0 == -1 })                          // nothing past the picture's rows
    }
    #expect(loader.loads == ["vision_sb00.encode_s27"] && loader.policies == ["gpu"] && loader.calls == 4)
}

@Test func anEncoderRefusesNoRoomAndRunsAgainAfterACallThatFailed() throws {
    let scratch = try Scratch(), loader = CellLoader(), pictures = try encoder(try pictureBundle(scratch), loader)
    func run(_ room: Int) throws -> [Float] {
        var rows = [Float](repeating: 0, count: room)
        _ = try rows.withUnsafeMutableBufferPointer { rows in
            try drawn(30, 40).withUnsafeBufferPointer {
                try pictures.encode(Picture(pixels: $0.baseAddress!, width: 40, height: 30, rowBytes: 120), into: rows)
            }
        }
        return rows
    }
    #expect(throws: SolitonError.invalid("room for 1 rows; the picture gives 2")) { try run(3) }
    #expect(loader.loads.isEmpty)
    let first = try run(4)
    loader.fails = true
    #expect(throws: SolitonError.self) { try run(4) }
    loader.fails = false
    #expect(try run(4) == first && loader.loads.count == 1)
    #expect(throws: SolitonError.self) { try Picture(pixels: [0], width: 40, height: 30, rowBytes: 119) }
}

@Test func anEncoderWhoseProgramTheRuntimeCannotRunIsRefused() throws {
    for (from, to, message) in [
        ("\"patches\": 27", "\"patches\": 18", "does not end in a call"),
        ("\"shape\": [1, 2, 1, 3]", "\"shape\": [1, 2, 3]", "does not end in a call"),
        ("\"shape\": [1, 2, 1, 3]", "\"shape\": [1, 2, 1, 4611686018427387904]", "does not end in a call"),
        ("\"shape\": [1, 2, 1, 3]", "\"shape\": [1, 4611686018427387904, 1, 3]", "does not end in a call"),
        ("\"dims\": 8, \"base\": 100.0", "\"dims\": 6, \"base\": 100.0", "6 rotary dims"),
        ("\"compute_policy\": \"gpu\"", "\"compute_policy\": \"tpu\"", "the compute policy tpu"),
        ("\"in\": \"picture\"", "\"in\": {\"p\": \"picture\"}", "named host-step bindings"),
    ] {
        let scratch = try Scratch(), url = try pictureBundle(scratch) { $0.replacingOccurrences(of: from, with: to) }
        #expect("\(from)") { try encoder(url, CellLoader()) } throws: { "\($0)".contains(message) }
    }
    let scratch = try Scratch(), url = try pictureBundle(scratch)
    try positions(scratch, "b.soliton/host/vision_positions", longest: 5, width: 8)            // rows too few
    #expect("positions") { try encoder(url, CellLoader()) } throws: { "\($0)".contains("5 learned positions") }
    for axes in [1, 4] {                       // rows enough, but not a table for the columns and one for the rows
        try positions(scratch, "b.soliton/host/vision_positions", longest: 36 / axes, width: 8, axes: axes)
        #expect("\(axes) axes") { try encoder(url, CellLoader()) } throws: { "\($0)".contains("of \(axes) axes") }
    }
}

/// A session holds the runtime's lock for the length of each call; a picture's rows do not wait for it.
@Test(.opensABundle) func aPictureDoesNotWaitForASessionsCall() throws {
    let scratch = try Scratch(), runtime = try Runtime(url: try pictureBundle(scratch), loader: CellLoader())
    let done = DispatchSemaphore(value: 0), shared = UnsafeSendable(runtime)
    runtime.lock.lock()
    defer { runtime.lock.unlock() }
    Thread.detachNewThread {
        if (try? shared.value.pictures().rows(width: 40, height: 30)) == 2 { done.signal() }
    }
    #expect(done.wait(timeout: .now() + 10) == .success)
}

@Test(.opensABundle) func aBundlesPicturesGoThroughItsEncoderAndAnEncoderHasNoSessions() throws {
    let scratch = try Scratch(), url = try pictureBundle(scratch), loader = CellLoader()
    let runtime = try Runtime(url: url, loader: loader)
    #expect(try runtime.pictures() === runtime.pictures())
    #expect(try runtime.pictures().rows(width: 40, height: 30) == 2)
    #expect("encoder") { try Runtime(url: url, component: "vision", loader: loader) } throws: {
        "\($0)".contains("is an encoder, which has no sessions")
    }
    let plain = try Scratch()
    #expect("none") { try Runtime(url: try syntheticBundle(plain), loader: loader).pictures() } throws: {
        "\($0)".contains("has no picture encoder")
    }
    var opts = soliton_open_opts(size: UInt32(MemoryLayout<soliton_open_opts>.size), compute_units: 1, verify_content_hash: 0,
                                 kv_buffers: 0, component: nil, loading: 0, load_window: 0, load_threads: 0, reserved: 0,
                                 resident: 0)
    var bundle: OpaquePointer?, n = 9, d = 9
    try #require(soliton_bundle_open(url.path, &opts, &bundle) == SOLITON_OK)
    defer { soliton_bundle_close(bundle) }
    #expect(soliton_picture_rows(bundle, 40, 30, &n, &d) == SOLITON_OK && n == 2 && d == 2)
    #expect(soliton_picture_rows(bundle, 40, 30, nil, nil) == SOLITON_OK)
    #expect(soliton_picture_rows(bundle, 0, 30, &n, &d) == SOLITON_E_INVALID)
    #expect(soliton_picture_rows(nil, 40, 30, &n, &d) == SOLITON_E_INVALID)
    let pixels = drawn(30, 40)
    var rows = [Float](repeating: 0, count: 4)
    #expect(soliton_encode_picture(bundle, pixels, 40, 30, 0, nil, 2, &n) == SOLITON_E_INVALID)
    #expect(soliton_encode_picture(bundle, pixels, 40, 30, 119, &rows, 2, &n) == SOLITON_E_INVALID && n == 0)
    #expect(soliton_encode_picture(bundle, pixels, 40, 30, 0, &rows, 1, &n) == SOLITON_E_INVALID)
    #expect(soliton_encode_picture(bundle, pixels, 40, 30, 0, &rows, 2, &n) == SOLITON_E_RESIDENCY)   // no compiled model
}
