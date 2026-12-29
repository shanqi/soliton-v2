import CSoliton
import Foundation

// The C ABI (soliton.h) over the runtime: each function is checked against its declaration in the header. Handles are
// retained Swift objects; a session's handle keeps its bundle's alive. An error sets the calling thread's last error
// message, which each call clears first.

final class BundleHandle {
    let runtime: Runtime

    init(_ runtime: Runtime) { self.runtime = runtime }
}

final class SessionHandle {
    let session: Session
    let bundle: BundleHandle
    /// A speculative session's driver (ABI 2); nil for the autoregressive driver.
    let speculation: Speculation?

    init(_ session: Session, _ bundle: BundleHandle, speculation: Speculation? = nil) {
        self.session = session
        self.bundle = bundle
        self.speculation = speculation
    }
}

private let errorKey: pthread_key_t = {
    var key = pthread_key_t()
    pthread_key_create(&key) { free($0) }
    return key
}()

/// "", from a literal's static storage.
private var empty: UnsafePointer<CChar> {
    UnsafeRawPointer(("" as StaticString).utf8Start).assumingMemoryBound(to: CChar.self)
}

func setLastError(_ message: String?) {
    if let old = pthread_getspecific(errorKey) { free(old) }
    pthread_setspecific(errorKey, message.map { UnsafeRawPointer(strdup($0)) })
}

/// Runs `body` with the thread's last error cleared, mapping what it throws to a status and a message.
private func call(_ body: () throws -> Void) -> soliton_status {
    if pthread_getspecific(errorKey) != nil { setLastError(nil) }
    do {
        try body()
        return SOLITON_OK
    } catch let e as SolitonError {
        setLastError(e.message)
        return soliton_status(rawValue: e.kind.rawValue)
    } catch {
        setLastError("\(error)")
        return SOLITON_E_RUNTIME
    }
}

/// Field `field` of an option struct the caller sized `size` bytes, or nil when the caller's struct ends before it.
private func field<Struct, T>(_ options: UnsafePointer<Struct>, _ field: KeyPath<Struct, T>) -> T? {
    let size = Int(UnsafeRawPointer(options).load(as: UInt32.self))
    guard let offset = MemoryLayout<Struct>.offset(of: field), offset + MemoryLayout<T>.size <= size else { return nil }
    return UnsafeRawPointer(options).load(fromByteOffset: offset, as: T.self)
}

private func sampling(_ params: UnsafePointer<soliton_sampling>?) throws -> SamplingParams {
    guard let params else { return .greedy }
    let topP = field(params, \.top_p) ?? 1
    let p = SamplingParams(temperature: field(params, \.temperature) ?? 0, topP: topP == 0 ? 1 : topP,
                           topK: Int(field(params, \.top_k) ?? 0), seed: field(params, \.seed) ?? 0)
    guard p.temperature >= 0, p.topP > 0, p.topP <= 1 else {
        throw SolitonError.invalid("sampling at temperature \(p.temperature), top_p \(p.topP)")
    }
    return p
}

private func handle(_ s: OpaquePointer?) throws -> SessionHandle {
    guard let s else { throw SolitonError.invalid("the session is NULL") }
    return Unmanaged<SessionHandle>.fromOpaque(UnsafeRawPointer(s)).takeUnretainedValue()
}

private func session(_ s: OpaquePointer?) throws -> Session { try handle(s).session }

@c @implementation
public func soliton_last_error() -> UnsafePointer<CChar>? {
    pthread_getspecific(errorKey).map { UnsafePointer($0.assumingMemoryBound(to: CChar.self)) } ?? empty
}

@c @implementation
public func soliton_bundle_open(_ path: UnsafePointer<CChar>?, _ opts: UnsafePointer<soliton_open_opts>?,
                                _ out: UnsafeMutablePointer<OpaquePointer?>?) -> soliton_status {
    call {
        guard let path, let out else { throw SolitonError.invalid("soliton_bundle_open: path and out must not be NULL") }
        out.pointee = nil
        var units = ComputeUnits.cpuAndNeuralEngine, checkHash = false, component = "text", kv = KVBuffers.surface
        var loading = LoadPolicy.ahead, residency = SpeculativeResidency.verify
        if let opts {
            switch field(opts, \.compute_units) ?? SOLITON_UNITS_CPU_AND_NE.rawValue {
            case SOLITON_UNITS_CPU_AND_NE.rawValue: units = .cpuAndNeuralEngine
            case SOLITON_UNITS_CPU_ONLY.rawValue: units = .cpuOnly
            case let other: throw SolitonError.invalid("soliton_bundle_open: compute units \(other)")
            }
            checkHash = (field(opts, \.verify_content_hash) ?? 0) != 0
            switch field(opts, \.kv_buffers) ?? SOLITON_KV_SURFACE.rawValue {
            case SOLITON_KV_SURFACE.rawValue: kv = .surface
            case SOLITON_KV_HOST.rawValue: kv = .host
            case let other: throw SolitonError.invalid("soliton_bundle_open: KV buffers \(other)")
            }
            if let name = field(opts, \.component), let name { component = String(cString: name) }
            switch field(opts, \.loading) ?? SOLITON_LOAD_AHEAD.rawValue {
            case SOLITON_LOAD_AHEAD.rawValue:
                let window = field(opts, \.load_window) ?? 0, threads = field(opts, \.load_threads) ?? 0
                loading = LoadPolicy(ahead: window == 0 ? LoadPolicy.ahead.ahead : Int(window) - 1,
                                     threads: threads == 0 ? LoadPolicy.ahead.threads : Int(threads))
            case SOLITON_LOAD_ON_CALL.rawValue: loading = .onCall
            case let other: throw SolitonError.invalid("soliton_bundle_open: loading \(other)")
            }
            switch field(opts, \.resident) ?? SOLITON_RESIDENT_VERIFY.rawValue {
            case SOLITON_RESIDENT_VERIFY.rawValue: residency = .verify
            case SOLITON_RESIDENT_VERIFY_DECODE.rawValue: residency = .verifyAndDecode
            case SOLITON_RESIDENT_ALL.rawValue: residency = .all
            case let other: throw SolitonError.invalid("soliton_bundle_open: resident set \(other)")
            }
        }
        let runtime = try Runtime(url: URL(fileURLWithPath: String(cString: path)), units: units, component: component,
                                  checkHash: checkHash, kvBuffers: kv, loading: loading, residency: residency)
        out.pointee = OpaquePointer(Unmanaged.passRetained(BundleHandle(runtime)).toOpaque())
    }
}

@c @implementation
public func soliton_bundle_close(_ b: OpaquePointer?) {
    if let b { Unmanaged<BundleHandle>.fromOpaque(UnsafeRawPointer(b)).release() }
}

@c @implementation
public func soliton_session_create(_ b: OpaquePointer?, _ opts: UnsafePointer<soliton_session_opts>?,
                                   _ out: UnsafeMutablePointer<OpaquePointer?>?) -> soliton_status {
    call {
        guard let b, let out else { throw SolitonError.invalid("soliton_session_create: b and out must not be NULL") }
        out.pointee = nil
        let bundle = Unmanaged<BundleHandle>.fromOpaque(UnsafeRawPointer(b)).takeUnretainedValue()
        var capacity: Int?, params = SamplingParams.greedy, route = PrefillRoute.program
        var speculative = false, bundleDrafter = true, depth = 0
        if let opts {
            if let c = field(opts, \.capacity), c > 0 { capacity = Int(c) }
            if let p = field(opts, \.sampling) { params = try sampling(p) }
            switch field(opts, \.prefill) ?? SOLITON_PREFILL_PROGRAM.rawValue {
            case SOLITON_PREFILL_PROGRAM.rawValue: route = .program
            case SOLITON_PREFILL_AUTO.rawValue: route = .auto
            case SOLITON_PREFILL_DECODE.rawValue: route = .decodeSteps
            case let other: throw SolitonError.invalid("soliton_session_create: prefill route \(other)")
            }
            switch field(opts, \.driver) ?? SOLITON_DRIVER_AUTOREGRESSIVE.rawValue {
            case SOLITON_DRIVER_AUTOREGRESSIVE.rawValue: speculative = false
            case SOLITON_DRIVER_SPECULATIVE.rawValue: speculative = true
            case let other: throw SolitonError.invalid("soliton_session_create: driver \(other)")
            }
            switch field(opts, \.drafter) ?? SOLITON_DRAFTER_BUNDLE.rawValue {
            case SOLITON_DRAFTER_BUNDLE.rawValue: bundleDrafter = true
            case SOLITON_DRAFTER_CALLER.rawValue: bundleDrafter = false
            case let other: throw SolitonError.invalid("soliton_session_create: drafter \(other)")
            }
            depth = Int(field(opts, \.depth) ?? 0)
        }
        let session = try bundle.runtime.session(capacity: capacity, sampling: params, prefill: route)
        let speculation = speculative ? try Speculation(session: session, drafter: bundleDrafter ? .bundle : .caller,
                                                        depth: depth) : nil
        out.pointee = OpaquePointer(Unmanaged.passRetained(SessionHandle(session, bundle, speculation: speculation))
            .toOpaque())
    }
}

@c @implementation
public func soliton_session_destroy(_ s: OpaquePointer?) {
    if let s { Unmanaged<SessionHandle>.fromOpaque(UnsafeRawPointer(s)).release() }
}

@c @implementation
public func soliton_prepare(_ s: OpaquePointer?) -> soliton_status {
    call {
        let h = try handle(s)
        if let speculation = h.speculation { try speculation.prepare() } else { try h.session.prepare() }
    }
}

@c @implementation
public func soliton_prefill(_ s: OpaquePointer?, _ tokens: UnsafePointer<Int32>?, _ n: Int) -> soliton_status {
    call {
        let h = try handle(s)
        guard n >= 0, tokens != nil || n == 0 else { throw SolitonError.invalid("soliton_prefill: no tokens") }
        let ids = n == 0 ? [] : Array(UnsafeBufferPointer(start: tokens, count: n))
        if let speculation = h.speculation { try speculation.prefill(ids) } else { try h.session.prefill(ids) }
    }
}

/// The caller's `n_rows` rows of `width` floats for `n` tokens, copied; nil for none.
private func rowsGiven(_ rows: UnsafePointer<Float>?, _ n_rows: Int, _ width: Int, for n: Int, to call: String) throws
    -> Tensor? {
    guard n_rows >= 0, width >= 0, rows != nil || n_rows == 0 else { throw SolitonError.invalid("\(call): no rows") }
    let (count, overflow) = n_rows.multipliedReportingOverflow(by: width)
    guard !overflow, n_rows <= n else {
        throw SolitonError.invalid("\(call): \(n_rows) rows of width \(width) for \(n) tokens")
    }
    guard let rows, n_rows > 0 else { return nil }
    let copy = try Tensor(.float32, [n_rows, width])
    copy.pointer.copyMemory(from: rows, byteCount: 4 * count)
    return copy
}

@c @implementation
public func soliton_prefill_rows(_ s: OpaquePointer?, _ tokens: UnsafePointer<Int32>?, _ n: Int,
                                 _ rows: UnsafePointer<Float>?, _ n_rows: Int, _ width: Int) -> soliton_status {
    call {
        let h = try handle(s)
        guard n >= 0, tokens != nil || n == 0 else { throw SolitonError.invalid("soliton_prefill_rows: no tokens") }
        let ids = n == 0 ? [] : Array(UnsafeBufferPointer(start: tokens, count: n))
        let given = try rowsGiven(rows, n_rows, width, for: n, to: "soliton_prefill_rows")
        if let speculation = h.speculation { try speculation.prefill(ids, rows: given) }
        else { try h.session.prefill(ids, rows: given) }
    }
}

@c @implementation
public func soliton_prompt(_ s: OpaquePointer?, _ tokens: UnsafePointer<Int32>?, _ n: Int,
                           _ rows: UnsafePointer<Float>?, _ n_rows: Int, _ width: Int,
                           _ out_token: UnsafeMutablePointer<Int32>?) -> soliton_status {
    call {
        let h = try handle(s)
        guard n >= 1, let tokens else { throw SolitonError.invalid("soliton_prompt: no tokens") }
        guard let out_token else { throw SolitonError.invalid("soliton_prompt: out_token must not be NULL") }
        let ids = Array(UnsafeBufferPointer(start: tokens, count: n))
        let given = try rowsGiven(rows, n_rows, width, for: n, to: "soliton_prompt")
        out_token.pointee = try h.speculation?.prompt(ids, rows: given, limit: 1)[0]
            ?? h.session.prompt(ids, rows: given)
    }
}

@c @implementation
public func soliton_prompt_drafts(_ s: OpaquePointer?, _ tokens: UnsafePointer<Int32>?, _ n: Int,
                                  _ rows: UnsafePointer<Float>?, _ n_rows: Int, _ width: Int,
                                  _ drafts: UnsafePointer<Int32>?, _ n_drafts: Int,
                                  _ out_tokens: UnsafeMutablePointer<Int32>?, _ max_tokens: Int,
                                  _ out_n: UnsafeMutablePointer<Int>?) -> soliton_status {
    call {
        let h = try handle(s)
        guard let out_tokens, let out_n else {
            throw SolitonError.invalid("soliton_prompt_drafts: out_tokens and out_n must not be NULL")
        }
        out_n.pointee = 0
        guard n >= 1, let tokens else { throw SolitonError.invalid("soliton_prompt_drafts: no tokens") }
        guard n_drafts >= 0, drafts != nil || n_drafts == 0 else {
            throw SolitonError.invalid("soliton_prompt_drafts: no drafts")
        }
        guard max_tokens >= 1 else {
            throw SolitonError.invalid("soliton_prompt_drafts: room for \(max_tokens) tokens; a prompt emits at least "
                                       + "one")
        }
        guard h.speculation != nil || n_drafts == 0 else {
            throw SolitonError.invalid("soliton_prompt_drafts: the session's driver is autoregressive, which verifies "
                                       + "no drafts; ask for SOLITON_DRIVER_SPECULATIVE when creating it")
        }
        let ids = Array(UnsafeBufferPointer(start: tokens, count: n))
        let guesses = n_drafts == 0 ? [] : Array(UnsafeBufferPointer(start: drafts, count: n_drafts))
        let given = try rowsGiven(rows, n_rows, width, for: n, to: "soliton_prompt_drafts")
        let emitted = try h.speculation?.prompt(ids, rows: given, drafts: guesses, limit: max_tokens)
            ?? [h.session.prompt(ids, rows: given)]
        for (i, t) in emitted.enumerated() { out_tokens[i] = t }
        out_n.pointee = emitted.count
    }
}

@c @implementation
public func soliton_picture_rows(_ b: OpaquePointer?, _ width: Int, _ height: Int, _ n_rows: UnsafeMutablePointer<Int>?,
                                 _ row_width: UnsafeMutablePointer<Int>?) -> soliton_status {
    call {
        guard let b else { throw SolitonError.invalid("soliton_picture_rows: b must not be NULL") }
        let encoder = try Unmanaged<BundleHandle>.fromOpaque(UnsafeRawPointer(b)).takeUnretainedValue().runtime.pictures()
        let rows = try encoder.rows(width: width, height: height)
        n_rows?.pointee = rows
        row_width?.pointee = encoder.width
    }
}

@c @implementation
public func soliton_encode_picture(_ b: OpaquePointer?, _ pixels: UnsafePointer<UInt8>?, _ width: Int, _ height: Int,
                                   _ row_bytes: Int, _ rows: UnsafeMutablePointer<Float>?, _ capacity: Int,
                                   _ n_rows: UnsafeMutablePointer<Int>?) -> soliton_status {
    call {
        guard let b, let pixels, let rows, let n_rows else {
            throw SolitonError.invalid("soliton_encode_picture: b, pixels, rows and n_rows must not be NULL")
        }
        n_rows.pointee = 0
        let encoder = try Unmanaged<BundleHandle>.fromOpaque(UnsafeRawPointer(b)).takeUnretainedValue().runtime.pictures()
        guard capacity >= 0, row_bytes >= 0 else {
            throw SolitonError.invalid("soliton_encode_picture: room for \(capacity) rows, \(row_bytes) bytes a row")
        }
        try Picture.check(width: width, height: height)
        let picture = try Picture(pixels: pixels, width: width, height: height,
                                  rowBytes: row_bytes == 0 ? 3 * width : row_bytes)
        let room = UnsafeMutableBufferPointer(start: rows, count: min(capacity, encoder.limit) * encoder.width)
        n_rows.pointee = try encoder.encode(picture, into: room)
    }
}

@c @implementation
public func soliton_decode(_ s: OpaquePointer?, _ token: Int32) -> soliton_status {
    call {
        let h = try handle(s)
        guard h.speculation == nil else {
            throw SolitonError.invalid("soliton_decode: a speculative session steps by soliton_speculate")
        }
        try h.session.advance(token)
    }
}

@c @implementation
public func soliton_speculate(_ s: OpaquePointer?, _ token: Int32, _ drafts: UnsafePointer<Int32>?, _ n_drafts: Int,
                              _ out_tokens: UnsafeMutablePointer<Int32>?, _ max_tokens: Int,
                              _ out_n: UnsafeMutablePointer<Int>?) -> soliton_status {
    call {
        let h = try handle(s)
        guard let speculation = h.speculation else {
            throw SolitonError.invalid("soliton_speculate: the session's driver is autoregressive; ask for "
                                       + "SOLITON_DRIVER_SPECULATIVE when creating it")
        }
        guard let out_tokens, let out_n else {
            throw SolitonError.invalid("soliton_speculate: out_tokens and out_n must not be NULL")
        }
        out_n.pointee = 0
        guard n_drafts >= 0, drafts != nil || n_drafts == 0 else {
            throw SolitonError.invalid("soliton_speculate: no drafts")
        }
        guard max_tokens >= 1 else {
            throw SolitonError.invalid("soliton_speculate: room for \(max_tokens) tokens; a step emits at least one")
        }
        let given = n_drafts == 0 ? nil : Array(UnsafeBufferPointer(start: drafts, count: n_drafts))
        let emitted = try speculation.step(token, drafts: given, limit: max_tokens)
        for (i, t) in emitted.enumerated() { out_tokens[i] = t }
        out_n.pointee = emitted.count
    }
}

@c @implementation
public func soliton_stop_tokens(_ s: OpaquePointer?, _ tokens: UnsafePointer<Int32>?, _ n: Int) -> soliton_status {
    call {
        let h = try handle(s)
        guard let speculation = h.speculation else {
            throw SolitonError.invalid("soliton_stop_tokens: the session's driver is autoregressive, whose steps "
                                       + "emit one token each")
        }
        guard n >= 0, tokens != nil || n == 0 else { throw SolitonError.invalid("soliton_stop_tokens: no tokens") }
        speculation.stop = n == 0 ? [] : Set(UnsafeBufferPointer(start: tokens, count: n))
    }
}

@c @implementation
public func soliton_logits(_ s: OpaquePointer?, _ out: UnsafeMutablePointer<UnsafePointer<Float>?>?,
                           _ n: UnsafeMutablePointer<Int>?) -> soliton_status {
    call {
        guard let out, let n else { throw SolitonError.invalid("soliton_logits: out and n must not be NULL") }
        let h = try handle(s)
        if let speculation = h.speculation {
            guard let (rows, row, count) = speculation.logits, rows.shape.count == 2 else {
                throw SolitonError.invalid("soliton_logits: the session has no speculative step yet")
            }
            let vocab = rows.shape[1]
            out.pointee = UnsafePointer(rows.floats().baseAddress! + row * vocab)
            n.pointee = count * vocab
            return
        }
        guard let logits = h.session.logits else {
            throw SolitonError.invalid("soliton_logits: the session has no decode step yet")
        }
        out.pointee = UnsafePointer(logits.floats().baseAddress)
        n.pointee = logits.count
    }
}

@c @implementation
public func soliton_sample(_ s: OpaquePointer?, _ params: UnsafePointer<soliton_sampling>?,
                           _ out_token: UnsafeMutablePointer<Int32>?) -> soliton_status {
    call {
        let h = try handle(s)
        let session = h.session
        guard let out_token else { throw SolitonError.invalid("soliton_sample: out_token must not be NULL") }
        let row: UnsafeBufferPointer<Float>, drawn: Int32
        if let speculation = h.speculation {
            guard let (rows, first, count) = speculation.logits, let last = speculation.lastToken, rows.shape.count == 2
            else { throw SolitonError.invalid("soliton_sample: the session has no speculative step yet") }
            let vocab = rows.shape[1]
            row = UnsafeBufferPointer(rebasing: rows.floats()[(first + count - 1) * vocab..<(first + count) * vocab])
            drawn = last
        } else {
            guard let logits = session.logits, let next = session.nextToken else {
                throw SolitonError.invalid("soliton_sample: the session has no decode step yet")
            }
            row = UnsafeBufferPointer(logits.floats())
            drawn = next
        }
        out_token.pointee = params == nil ? drawn : session.sampler.draw(row, try sampling(params))
    }
}

@c @implementation
public func soliton_reset(_ s: OpaquePointer?) -> soliton_status {
    call {
        let h = try handle(s)
        if let speculation = h.speculation { try speculation.reset() } else { try h.session.reset() }
    }
}

@c @implementation
public func soliton_rewind(_ s: OpaquePointer?, _ position: Int) -> soliton_status {
    call {
        let h = try handle(s)
        if let speculation = h.speculation { try speculation.rewind(to: position) }
        else { try h.session.rewind(to: position) }
    }
}

@c @implementation
public func soliton_can_rewind(_ s: OpaquePointer?, _ out: UnsafeMutablePointer<UInt32>?) -> soliton_status {
    call {
        let h = try handle(s)
        guard let out else { throw SolitonError.invalid("soliton_can_rewind: out must not be NULL") }
        out.pointee = h.speculation?.rewinds ?? h.session.rewinds ? 1 : 0
    }
}

@c @implementation
public func soliton_stats(_ s: OpaquePointer?, _ out: UnsafeMutablePointer<soliton_step_stats>?) -> soliton_status {
    call {
        let session = try session(s)
        guard let out else { throw SolitonError.invalid("soliton_stats: out must not be NULL") }
        let size = Int(UnsafeRawPointer(out).load(as: UInt32.self))
        let st = session.stats
        var stats = soliton_step_stats()
        stats.size = UInt32(min(size, MemoryLayout<soliton_step_stats>.size))
        stats.position = UInt64(session.position)
        stats.decode_steps = UInt64(st.decodeSteps)
        stats.prefill_tokens = UInt64(st.prefillTokens)
        stats.predictions = UInt64(st.predictions)
        stats.loads = UInt64(st.loads)
        stats.load_ns = st.loadNanos
        stats.last_decode_ns = st.lastDecodeNanos
        stats.last_decode_predict_ns = st.lastDecodePredictNanos
        stats.last_prefill_ns = st.lastPrefillNanos
        stats.kv_handovers = UInt64(st.kvHandOvers)
        stats.load_wait_ns = st.loadWaitNanos
        stats.prefill_decode_tokens = UInt64(st.prefillDecodeTokens)
        stats.speculative_steps = UInt64(st.speculativeSteps)
        stats.drafted_tokens = UInt64(st.draftedTokens)
        stats.accepted_tokens = UInt64(st.acceptedTokens)
        stats.emitted_tokens = UInt64(st.emittedTokens)
        stats.snapshots = UInt64(st.snapshots)
        stats.restores = UInt64(st.restores)
        stats.replayed_rows = UInt64(st.replayedRows)
        stats.last_speculate_ns = st.lastSpeculateNanos
        stats.draft_ns = st.draftNanos
        withUnsafeBytes(of: &stats) { bytes in
            UnsafeMutableRawPointer(out).copyMemory(from: bytes.baseAddress!, byteCount: min(size, bytes.count))
        }
    }
}
