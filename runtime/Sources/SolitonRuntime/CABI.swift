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

    init(_ session: Session, _ bundle: BundleHandle) {
        self.session = session
        self.bundle = bundle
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

private func session(_ s: OpaquePointer?) throws -> Session {
    guard let s else { throw SolitonError.invalid("the session is NULL") }
    return Unmanaged<SessionHandle>.fromOpaque(UnsafeRawPointer(s)).takeUnretainedValue().session
}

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
        var loading = LoadPolicy.ahead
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
        }
        let runtime = try Runtime(url: URL(fileURLWithPath: String(cString: path)), units: units, component: component,
                                  checkHash: checkHash, kvBuffers: kv, loading: loading)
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
        if let opts {
            if let c = field(opts, \.capacity), c > 0 { capacity = Int(c) }
            if let p = field(opts, \.sampling) { params = try sampling(p) }
            switch field(opts, \.prefill) ?? SOLITON_PREFILL_PROGRAM.rawValue {
            case SOLITON_PREFILL_PROGRAM.rawValue: route = .program
            case SOLITON_PREFILL_AUTO.rawValue: route = .auto
            case SOLITON_PREFILL_DECODE.rawValue: route = .decodeSteps
            case let other: throw SolitonError.invalid("soliton_session_create: prefill route \(other)")
            }
        }
        let session = try bundle.runtime.session(capacity: capacity, sampling: params, prefill: route)
        out.pointee = OpaquePointer(Unmanaged.passRetained(SessionHandle(session, bundle)).toOpaque())
    }
}

@c @implementation
public func soliton_session_destroy(_ s: OpaquePointer?) {
    if let s { Unmanaged<SessionHandle>.fromOpaque(UnsafeRawPointer(s)).release() }
}

@c @implementation
public func soliton_prepare(_ s: OpaquePointer?) -> soliton_status {
    call { try session(s).prepare() }
}

@c @implementation
public func soliton_prefill(_ s: OpaquePointer?, _ tokens: UnsafePointer<Int32>?, _ n: Int) -> soliton_status {
    call {
        let session = try session(s)
        guard n >= 0, tokens != nil || n == 0 else { throw SolitonError.invalid("soliton_prefill: no tokens") }
        try session.prefill(n == 0 ? [] : Array(UnsafeBufferPointer(start: tokens, count: n)))
    }
}

@c @implementation
public func soliton_decode(_ s: OpaquePointer?, _ token: Int32) -> soliton_status {
    call { try session(s).decode(token) }
}

@c @implementation
public func soliton_logits(_ s: OpaquePointer?, _ out: UnsafeMutablePointer<UnsafePointer<Float>?>?,
                           _ n: UnsafeMutablePointer<Int>?) -> soliton_status {
    call {
        guard let out, let n else { throw SolitonError.invalid("soliton_logits: out and n must not be NULL") }
        guard let logits = try session(s).logits else {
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
        let session = try session(s)
        guard let out_token else { throw SolitonError.invalid("soliton_sample: out_token must not be NULL") }
        guard let logits = session.logits, let drawn = session.nextToken else {
            throw SolitonError.invalid("soliton_sample: the session has no decode step yet")
        }
        if let params {
            out_token.pointee = session.sampler.draw(UnsafeBufferPointer(logits.floats()), try sampling(params))
        } else {
            out_token.pointee = drawn
        }
    }
}

@c @implementation
public func soliton_reset(_ s: OpaquePointer?) -> soliton_status {
    call { try session(s).reset() }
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
        withUnsafeBytes(of: &stats) { bytes in
            UnsafeMutableRawPointer(out).copyMemory(from: bytes.baseAddress!, byteCount: min(size, bytes.count))
        }
    }
}
