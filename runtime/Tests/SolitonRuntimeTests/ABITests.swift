import CSoliton
import Foundation
@testable import SolitonRuntime
import Testing

// The C ABI's contract (soliton.h) on bundles without compiled models: what fails before a function loads, and how
// it fails. Its runs on compiled models are in tests/runtime/test_binding.py.

@Test func abiVersionMatchesHeader() {
    #expect(SolitonRuntime.abiVersion == SOLITON_ABI_VERSION)
}

@Test func statusCodesAreStable() {
    let codes: [(soliton_status, Int)] = [
        (SOLITON_OK, 0), (SOLITON_E_INVALID, 1), (SOLITON_E_IO, 2), (SOLITON_E_FORMAT, 3),
        (SOLITON_E_UNSUPPORTED_OS, 4), (SOLITON_E_RESIDENCY, 5), (SOLITON_E_RUNTIME, 6),
        (SOLITON_E_CAPACITY, 7), (SOLITON_E_MEMORY, 8),
    ]
    for (status, raw) in codes {
        #expect(Int(status.rawValue) == raw)
    }
}

func lastError() -> String { String(cString: soliton_last_error()) }

let openSize = UInt32(MemoryLayout<soliton_open_opts>.size)

func open(_ url: URL, _ opts: soliton_open_opts? = nil) -> (soliton_status, OpaquePointer?) {
    var handle: OpaquePointer?
    var o = opts ?? soliton_open_opts(size: openSize, compute_units: 1, verify_content_hash: 0, kv_buffers: 0,
                                      component: nil, loading: 0, load_window: 0, load_threads: 0, reserved: 0, resident: 0)
    let status = url.path.withCString { soliton_bundle_open($0, &o, &handle) }
    return (status, handle)
}

@Test func openingRefusesWhatItCannotReadWithAStatusAndAMessage() throws {
    let scratch = try Scratch()
    var handle: OpaquePointer?
    #expect(soliton_bundle_open(nil, nil, &handle) == SOLITON_E_INVALID && handle == nil)
    #expect(lastError().contains("must not be NULL"))
    #expect(open(scratch.url.appendingPathComponent("none")).0 == SOLITON_E_IO)
    #expect(lastError().contains("no readable manifest"))
    try scratch.write("bad.soliton/manifest.json", "{\"format\": ")
    #expect(open(scratch.url.appendingPathComponent("bad.soliton")).0 == SOLITON_E_FORMAT)
    let newer = try Scratch()
    #expect(open(try syntheticBundle(newer, minOS: "99.0")).0 == SOLITON_E_UNSUPPORTED_OS)
    #expect(lastError().contains("the bundle needs macOS 99.0"))
    soliton_bundle_close(nil)
    soliton_session_destroy(nil)
}

@Test(.opensABundle) func openingRefusesOptionsItDoesNotKnowAndTakesTheDefaultsOfThoseLeftOut() throws {
    let scratch = try Scratch()
    let url = try syntheticBundle(scratch)
    var opts = soliton_open_opts(size: openSize, compute_units: 7, verify_content_hash: 0, kv_buffers: 0, component: nil,
                                 loading: 0, load_window: 0, load_threads: 0, reserved: 0, resident: 0)
    #expect(open(url, opts).0 == SOLITON_E_INVALID && lastError().contains("compute units 7"))
    opts.compute_units = 1
    opts.kv_buffers = 7
    #expect(open(url, opts).0 == SOLITON_E_INVALID && lastError().contains("KV buffers 7"))
    opts.kv_buffers = SOLITON_KV_HOST.rawValue
    let (host, hostBundle) = open(url, opts)
    #expect(host == SOLITON_OK)
    soliton_bundle_close(hostBundle)
    opts.loading = 7
    #expect(open(url, opts).0 == SOLITON_E_INVALID && lastError().contains("loading 7"))
    opts.loading = SOLITON_LOAD_ON_CALL.rawValue
    let (onCall, onCallBundle) = open(url, opts)
    #expect(onCall == SOLITON_OK)
    soliton_bundle_close(onCallBundle)
    opts.loading = SOLITON_LOAD_AHEAD.rawValue
    let vision = strdup("vision")!
    defer { free(vision) }
    opts.component = UnsafePointer(vision)
    #expect(open(url, opts).0 == SOLITON_E_FORMAT && lastError().contains("no component vision"))
    opts.size = 4                                           // only `size`: every other field takes its default
    let (status, bundle) = open(url, opts)
    #expect(status == SOLITON_OK && lastError() == "")      // each call clears the thread's last error
    soliton_bundle_close(bundle)
}

@Test(.opensABundle) func aSessionRefusesBadArgumentsAndPassingItsCapacityBeforeAnyLoad() throws {
    let scratch = try Scratch()
    let (status, bundle) = open(try syntheticBundle(scratch))
    try #require(status == SOLITON_OK)
    var session: OpaquePointer?
    var opts = soliton_session_opts(size: UInt32(MemoryLayout<soliton_session_opts>.size), capacity: 32, sampling: nil,
                                    prefill: 0, reserved: 0, driver: 0, drafter: 0, depth: 0)
    #expect(soliton_session_create(bundle, &opts, &session) == SOLITON_E_INVALID && session == nil)
    #expect(lastError().contains("capacity 32 is not one of the bundle's buckets [16]"))
    opts.capacity = 0
    opts.prefill = 7
    #expect(soliton_session_create(bundle, &opts, &session) == SOLITON_E_INVALID && session == nil)
    #expect(lastError().contains("prefill route 7"))
    for (route, want) in [(SOLITON_PREFILL_PROGRAM, PrefillRoute.program), (SOLITON_PREFILL_DECODE, .decodeSteps),
                          (SOLITON_PREFILL_AUTO, .auto)] {
        opts.prefill = route.rawValue
        var routed: OpaquePointer?
        #expect(soliton_session_create(bundle, &opts, &routed) == SOLITON_OK)
        #expect(Unmanaged<SessionHandle>.fromOpaque(UnsafeRawPointer(routed!)).takeUnretainedValue().session.route == want)
        soliton_session_destroy(routed)
    }
    opts.size = UInt32(MemoryLayout<soliton_session_opts>.offset(of: \.prefill)!)   // an ABI 1 struct before it
    opts.prefill = 7
    var older: OpaquePointer?
    #expect(soliton_session_create(bundle, &opts, &older) == SOLITON_OK)
    #expect(Unmanaged<SessionHandle>.fromOpaque(UnsafeRawPointer(older!)).takeUnretainedValue().session.route == .program)
    soliton_session_destroy(older)
    opts.size = UInt32(MemoryLayout<soliton_session_opts>.size)
    opts.prefill = 0
    opts.capacity = 32
    var hot = soliton_sampling(size: UInt32(MemoryLayout<soliton_sampling>.size), temperature: -1, top_p: 1, top_k: 0,
                               seed: 0)
    opts.capacity = 0
    let refused = withUnsafePointer(to: &hot) { p in
        opts.sampling = p
        return soliton_session_create(bundle, &opts, &session)
    }
    #expect(refused == SOLITON_E_INVALID && lastError().contains("temperature -1"))
    var zeroFilled = soliton_sampling()                     // top_p 0 there takes the default, every token
    zeroFilled.size = UInt32(MemoryLayout<soliton_sampling>.size)
    zeroFilled.temperature = 1
    var sampled: OpaquePointer?
    let accepted = withUnsafePointer(to: &zeroFilled) { p in
        opts.sampling = p
        return soliton_session_create(bundle, &opts, &sampled)
    }
    #expect(accepted == SOLITON_OK, "\(lastError())")
    soliton_session_destroy(sampled)
    opts.sampling = nil
    #expect(soliton_session_create(bundle, &opts, &session) == SOLITON_OK && session != nil)
    soliton_bundle_close(bundle)                             // the session keeps it open
    var stats = soliton_step_stats()
    stats.size = UInt32(MemoryLayout<soliton_step_stats>.size)
    #expect(soliton_stats(session, &stats) == SOLITON_OK && stats.position == 0)
    #expect(stats.size == UInt32(MemoryLayout<soliton_step_stats>.size))
    let tokens = [Int32](repeating: 2, count: 17)
    #expect(soliton_prefill(session, tokens, 17) == SOLITON_E_CAPACITY)
    #expect(lastError() == "the KV cache holds 16 positions; 17 more at position 0 would overflow it")
    #expect(soliton_prefill(session, nil, 3) == SOLITON_E_INVALID)
    #expect(soliton_prefill(nil, tokens, 1) == SOLITON_E_INVALID && lastError().contains("NULL"))
    let rows = [Float](repeating: 0, count: 24)
    #expect(soliton_prefill_rows(session, tokens, 1, rows, 1, 24) == SOLITON_E_INVALID)
    #expect(lastError().contains("takes no rows from the caller"), "\(lastError())")
    #expect(soliton_prefill_rows(session, tokens, 1, nil, 1, 24) == SOLITON_E_INVALID && lastError().contains("no rows"))
    #expect(soliton_prefill_rows(session, tokens, 1, rows, 2, 12) == SOLITON_E_INVALID)     // more rows than tokens
    #expect(soliton_prefill_rows(session, tokens, 17, nil, 0, 0) == SOLITON_E_CAPACITY)      // none: soliton_prefill
    var logits: UnsafePointer<Float>?, n = 0, token: Int32 = 0
    #expect(soliton_logits(session, &logits, &n) == SOLITON_E_INVALID && lastError().contains("no decode step yet"))
    #expect(soliton_sample(session, nil, &token) == SOLITON_E_INVALID)
    #expect(soliton_sample(session, nil, nil) == SOLITON_E_INVALID)
    #expect(soliton_decode(session, 99) == SOLITON_E_INVALID)           // the table has 40 rows
    #expect(lastError().contains("step 0 of decode_t16 (host.embedding_lookup): token 99 is outside"), "\(lastError())")
    #expect(soliton_decode(session, 5) == SOLITON_E_RESIDENCY)          // no compiled model: the load fails
    #expect(lastError().contains("sb00.decode_t16: cannot load function decode_t16"), "\(lastError())")
    #expect(soliton_prepare(session) == SOLITON_E_RESIDENCY)
    #expect(soliton_stats(session, &stats) == SOLITON_OK && stats.position == 0 && stats.decode_steps == 0)
    stats = soliton_step_stats()
    stats.size = 8                                           // a caller's struct that ends before `position`
    stats.position = 12345
    #expect(soliton_stats(session, &stats) == SOLITON_OK && stats.position == 12345 && stats.size == 8)
    var larger = [UInt8](repeating: 0xAB, count: 256)         // a newer caller's larger struct: size says what was written
    larger.withUnsafeMutableBytes { raw in
        raw.storeBytes(of: UInt32(256), as: UInt32.self)
        #expect(soliton_stats(session, raw.baseAddress!.assumingMemoryBound(to: soliton_step_stats.self)) == SOLITON_OK)
    }
    let written = MemoryLayout<soliton_step_stats>.size
    #expect(larger.withUnsafeBytes { $0.load(as: UInt32.self) } == UInt32(written))
    #expect(larger[written...].allSatisfy { $0 == 0xAB })
    #expect(soliton_reset(session) == SOLITON_OK && soliton_reset(nil) == SOLITON_E_INVALID)
    soliton_session_destroy(session)
}

final class Seen: @unchecked Sendable {
    var before = "", after = ""
}

@Test func theLastErrorIsTheCallingThreads() {
    var handle: OpaquePointer?
    #expect(soliton_bundle_open(nil, nil, &handle) == SOLITON_E_INVALID)
    let mine = lastError(), seen = Seen(), done = DispatchSemaphore(value: 0)
    let thread = Thread {
        seen.before = lastError()
        var h: OpaquePointer?
        _ = "/nonexistent/x.soliton".withCString { soliton_bundle_open($0, nil, &h) }
        seen.after = lastError()
        done.signal()
    }
    thread.start()
    done.wait()
    #expect(seen.before == "" && seen.after.contains("no readable manifest"))
    #expect(mine.contains("must not be NULL") && lastError() == mine)
}

@Test(.opensABundle) func theLoadingOptionsSetTheRuntimesPolicyAndZeroTakesTheirDefaults() throws {
    // The fields after `component` are ABI 1's later ones: a caller's struct that ends before them, or zeros in them,
    // take the defaults (two on-demand functions held at once, four loads at a time). A window of one holds one
    // on-demand function at a time and still loads the eager ones ahead.
    let scratch = try Scratch()
    let url = try syntheticBundle(scratch)
    func policy(_ opts: soliton_open_opts) throws -> LoadPolicy {
        let (status, handle) = open(url, opts)
        try #require(status == SOLITON_OK, "\(lastError())")
        defer { soliton_bundle_close(handle) }
        return Unmanaged<BundleHandle>.fromOpaque(UnsafeRawPointer(handle!)).takeUnretainedValue().runtime.loading
    }
    var opts = soliton_open_opts(size: openSize, compute_units: 1, verify_content_hash: 0, kv_buffers: 0, component: nil,
                                 loading: 0, load_window: 0, load_threads: 0, reserved: 0, resident: 0)
    #expect(try policy(opts) == .ahead && LoadPolicy.ahead == LoadPolicy(ahead: 1, threads: 4))
    opts.load_window = 3
    opts.load_threads = 2
    #expect(try policy(opts) == LoadPolicy(ahead: 2, threads: 2))
    opts.load_window = 1
    #expect(try policy(opts) == LoadPolicy(ahead: 0, threads: 2))
    opts.size = UInt32(MemoryLayout<soliton_open_opts>.offset(of: \.loading)!)    // an ABI 1 struct before them
    #expect(try policy(opts) == .ahead)
    opts.size = openSize
    opts.loading = SOLITON_LOAD_ON_CALL.rawValue
    #expect(try policy(opts) == .onCall)
}

@Test func theCABIRefusesACallAfterOneThatFailedPartWay() throws {
    let failures = Failures()
    let (status, s, b) = abiSession(twoCalls(failures), driver: SOLITON_DRIVER_AUTOREGRESSIVE.rawValue)
    defer {
        soliton_session_destroy(s)
        soliton_bundle_close(b)
    }
    try #require(status == SOLITON_OK, "\(lastError())")
    let want = reference([3], 2)
    var token: Int32 = -1
    #expect(soliton_decode(s, 3) == SOLITON_OK && soliton_sample(s, nil, &token) == SOLITON_OK && token == want[0])
    failures.calls = ["sb01.decode_t64"]
    #expect(soliton_decode(s, want[0]) == SOLITON_E_RUNTIME)
    #expect(soliton_decode(s, want[0]) == SOLITON_E_INVALID && lastError().contains("reset the session"))
    #expect(soliton_prefill(s, [want[0]], 1) == SOLITON_E_INVALID && lastError().contains("reset the session"))
    #expect(soliton_reset(s) == SOLITON_OK && soliton_decode(s, 3) == SOLITON_OK)
    #expect(soliton_decode(s, want[0]) == SOLITON_OK && soliton_sample(s, nil, &token) == SOLITON_OK)
    #expect(token == want[1])
}
