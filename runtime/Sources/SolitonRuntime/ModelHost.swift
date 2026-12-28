import CoreML
import Foundation

/// A function a model host has loaded: Core ML's in the runtime, a fake in the step executor's unit tests.
public protocol LoadedFunction: AnyObject {
    /// Each output port's dtype and shape.
    var outputs: [String: (DType, [Int])] { get }
    /// A new state for the function's state ports (its contents undefined until written).
    func makeState() throws -> FunctionState
    /// The function bound to these tensors by port, to be run any number of times: inputs are read and outputs
    /// written in place at each run.
    func bind(inputs: [String: Tensor], outputs: [String: Tensor]) throws -> CallSite
}

public protocol CallSite: AnyObject {
    func run(state: FunctionState?) throws
    /// The KV caches its last run handed to the device without a copy (IOSurface-backed inputs).
    var handOvers: Int { get }
}

extension CallSite {
    public var handOvers: Int { 0 }
}

/// The values a function keeps between calls (Core ML's `MLState`), port by port.
public protocol FunctionState: AnyObject {
    func read(_ port: String, into tensor: Tensor) throws
    /// Writes `tensor` into a port, or zeros when it is nil.
    func write(_ port: String, from tensor: Tensor?) throws
}

/// Loads a bundle's functions. A runtime that loads ahead calls it from background threads, several loads at once.
public protocol FunctionLoader: Sendable {
    func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction
}

/// When a runtime loads the functions a step program calls (ADR-041). Loading ahead, a run starts each function's
/// load on a background thread before it calls it, in the order it calls them: every eager function of the program,
/// and on-demand ones up to `ahead` past the one it calls, so their loads overlap its calls. At most `threads` loads
/// are in flight at once. On call, a function loads when the run first calls it, and one on-demand function is
/// loaded at a time (ADR-038).
public struct LoadPolicy: Sendable, Hashable {
    /// On-demand functions loaded ahead of the one a run calls; 0 holds one at a time.
    public var ahead: Int
    /// Loads in flight at once on background threads; 0 loads each function on the run's own thread.
    public var threads: Int

    public init(ahead: Int, threads: Int) {
        self.ahead = max(0, ahead)
        self.threads = max(0, threads)
    }

    /// The default: the next on-demand function loaded while the run calls the one before, and the eager functions
    /// four at a time (EXP-0046's fastest to the first token, with the fewest functions ahead).
    public static let ahead = LoadPolicy(ahead: 1, threads: 4)
    /// ADR-038's residency: each function loads when first called, one on-demand function at a time.
    public static let onCall = LoadPolicy(ahead: 0, threads: 0)
}

/// The memory of a session's KV caches, and of the conv and recurrent states its functions take and return:
/// IOSurface-backed pixel buffers where their layout allows (the default: Core ML need not copy them at each call
/// [E:EXP-0044]), or page-aligned host memory.
public enum KVBuffers: Sendable {
    case surface, host
}

/// Core ML's units, as the C ABI names them.
public enum ComputeUnits: Sendable {
    case cpuAndNeuralEngine, cpuOnly

    /// Core ML's units for a function whose component has the compute policy `policy`: the policy's own (`gpu`, a
    /// picture encoder's, the CPU and the GPU), or the CPU alone where that is all a caller allows.
    func coreML(policy: String) -> MLComputeUnits {
        guard self != .cpuOnly else { return .cpuOnly }
        return switch policy {
        case "gpu": .cpuAndGPU
        case "cpu": .cpuOnly
        default: .cpuAndNeuralEngine
        }
    }
}

/// Loads each function with `MLModelConfiguration`: its units (its component's compute policy's), its `functionName`
/// and its manifest display name for placement attribution, from the package's compiled model at its stable path.
public struct CoreMLLoader: FunctionLoader {
    public let units: ComputeUnits

    public init(units: ComputeUnits) { self.units = units }

    public func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units.coreML(policy: spec.computePolicy)
        configuration.functionName = spec.name
        configuration.modelDisplayName = spec.displayName
        let url = spec.compiledURL(in: bundle)
        do {
            return try CoreMLFunction(MLModel(contentsOf: url, configuration: configuration), key: spec.key)
        } catch let e as SolitonError {
            throw e
        } catch {
            throw SolitonError(.residency, "\(spec.key): cannot load function \(spec.name) of \(url.path) "
                               + "(\(error.localizedDescription))")
        }
    }
}

final class CoreMLFunction: LoadedFunction {
    let model: MLModel
    let key: String
    let inputs: [String: (DType, [Int])]
    let outputs: [String: (DType, [Int])]

    init(_ model: MLModel, key: String) throws {
        self.model = model
        self.key = key
        func ports(_ d: [String: MLFeatureDescription]) throws -> [String: (DType, [Int])] {
            try d.mapValues { f in
                guard let c = f.multiArrayConstraint else {
                    throw SolitonError.runtime("\(key): port \(f.name) is not a multi-array")
                }
                return (try DType(c.dataType), c.shape.map(\.intValue))
            }
        }
        inputs = try ports(model.modelDescription.inputDescriptionsByName)
        outputs = try ports(model.modelDescription.outputDescriptionsByName)
    }

    func makeState() throws -> FunctionState { CoreMLState(model.makeState(), key: key) }

    func bind(inputs bound: [String: Tensor], outputs backings: [String: Tensor]) throws -> CallSite {
        var features: [String: MLFeatureValue] = [:], conversions: [(Tensor, Tensor)] = [], surfaces: [Tensor] = []
        var states: [Tensor] = []
        for (port, (dtype, shape)) in inputs {
            guard var tensor = bound[port] else { throw SolitonError.runtime("\(key): input \(port) is not bound") }
            guard tensor.shape == shape else {
                throw SolitonError.runtime("\(key): input \(port) is \(tensor.shape), the function takes \(shape)")
            }
            if tensor.dtype != dtype {                      // a host value in another dtype: converted per call
                let converted = try Tensor(dtype, shape)
                conversions.append((tensor, converted))
                tensor = converted
            }
            features[port] = MLFeatureValue(multiArray: try tensor.multiArray)
            if tensor.isSurface && tensor.isCarriedState {
                states.append(tensor)
            } else if tensor.isSurface && !surfaces.contains(where: { $0 === tensor }) {
                surfaces.append(tensor)
            }
        }
        let options = MLPredictionOptions()
        var written: [(String, Tensor)] = []
        for (port, tensor) in backings {
            guard let (dtype, shape) = outputs[port] else { throw SolitonError.runtime("\(key): no output \(port)") }
            guard tensor.dtype == dtype, tensor.shape == shape else {
                throw SolitonError.runtime("\(key): output \(port) is \(dtype) \(shape), not \(tensor.dtype) \(tensor.shape)")
            }
            written.append((port, tensor))
            if tensor.isSurface { states.append(tensor) }
        }
        options.outputBackings = Dictionary(uniqueKeysWithValues: try written.map { ($0.0, try $0.1.multiArray) })
        return CoreMLCallSite(function: self, provider: try MLDictionaryFeatureProvider(dictionary: features),
                              options: options, conversions: conversions, outputs: written, surfaces: surfaces,
                              states: states)
    }
}

final class CoreMLCallSite: CallSite {
    let function: CoreMLFunction
    let provider: MLDictionaryFeatureProvider
    let options: MLPredictionOptions
    let conversions: [(Tensor, Tensor)]
    let outputs: [(String, Tensor)]
    /// The IOSurface-backed inputs that the host writes, handed to the device for the call; the KV caches among them are
    /// counted (`handOvers`).
    let surfaces: [Tensor]
    /// The IOSurface-backed states the call takes and those it returns, which stay with the device after it.
    let states: [Tensor]
    private(set) var handOvers = 0

    init(function: CoreMLFunction, provider: MLDictionaryFeatureProvider, options: MLPredictionOptions,
         conversions: [(Tensor, Tensor)], outputs: [(String, Tensor)], surfaces: [Tensor], states: [Tensor]) {
        self.function = function
        self.provider = provider
        self.options = options
        self.conversions = conversions
        self.outputs = outputs
        self.surfaces = surfaces
        self.states = states
    }

    func run(state: FunctionState?) throws {
        for (source, converted) in conversions {
            try source.ensureHostAccess()
            for i in 0..<source.count { HostOps.store(converted, i, source.float(at: i)) }
        }
        for tensor in states { tensor.releaseToDevice() }
        handOvers = surfaces.count { $0.isCache && $0.isLockedForHost }
        var released = 0
        try keep(Tensor.handedToDevice(surfaces, released: &released) { try predict(state) })
    }

    /// Runs `sites` at once, calls without states or conversions none of which reads what another writes: the device goes
    /// from one to the next without waiting for the host in between.
    static func run(_ sites: [CoreMLCallSite]) throws {
        var surfaces: [Tensor] = [], released = 0
        for site in sites {
            for tensor in site.states { tensor.releaseToDevice() }
            site.handOvers = site.surfaces.count { $0.isCache && $0.isLockedForHost }
            for tensor in site.surfaces where !surfaces.contains(where: { $0 === tensor }) { surfaces.append(tensor) }
        }
        nonisolated(unsafe) let calls = sites
        var made = [Result<MLFeatureProvider, Error>?](repeating: nil, count: sites.count)
        try Tensor.handedToDevice(surfaces, released: &released) {
            made.withUnsafeMutableBufferPointer { made in
                nonisolated(unsafe) let made = made
                DispatchQueue.concurrentPerform(iterations: calls.count) { i in
                    made[i] = Result { try calls[i].predict(nil) }
                }
            }
        }
        for (site, result) in zip(sites, made) { try site.keep(result!.get()) }
    }

    /// The results Core ML gave elsewhere than in their backings, copied there.
    private func keep(_ result: MLFeatureProvider) throws {
        for (port, tensor) in outputs {
            guard let array = result.featureValue(for: port)?.multiArrayValue else {
                throw SolitonError.runtime("\(function.key): no output \(port)")
            }
            if try array === tensor.multiArray { continue }
            try tensor.ensureHostAccess()
            let same = array.withUnsafeBytes { $0.baseAddress == UnsafeRawPointer(tensor.pointer) }
            if !same { try StridedCopy.copy(array, into: tensor) }
        }
    }

    private func predict(_ state: FunctionState?) throws -> MLFeatureProvider {
        do {
            if let state {
                guard let state = state as? CoreMLState else { throw SolitonError.runtime("a state of another loader") }
                return try function.model.prediction(from: provider, using: state.state, options: options)
            }
            return try function.model.prediction(from: provider, options: options)
        } catch let e as SolitonError {
            throw e.within(function.key)
        } catch {
            throw SolitonError.runtime("\(function.key): the prediction failed (\(error.localizedDescription))")
        }
    }
}

final class CoreMLState: FunctionState {
    let state: MLState
    let key: String

    init(_ state: MLState, key: String) {
        self.state = state
        self.key = key
    }

    func read(_ port: String, into tensor: Tensor) throws {
        try state.withMultiArray(for: port) { try StridedCopy.copy($0, into: tensor) }
    }

    func write(_ port: String, from tensor: Tensor?) throws {
        try state.withMultiArray(for: port) { array in
            if let tensor {
                try StridedCopy.copy(tensor, into: array)
            } else {
                array.withUnsafeMutableBytes { raw, _ in _ = memset(raw.baseAddress!, 0, raw.count) }
            }
        }
    }
}

/// A function's load on a background thread, until a run takes it: the function or the loader's error, and the
/// load's time.
final class PendingLoad: @unchecked Sendable {
    private let condition = NSCondition()
    private var result: Result<LoadedFunction, Error>?
    private var nanos: UInt64 = 0

    /// Whether the loader has returned.
    var finished: Bool {
        condition.lock()
        defer { condition.unlock() }
        return result != nil
    }

    /// Whether the loader has returned an error.
    var failed: Bool {
        condition.lock()
        defer { condition.unlock() }
        if case .failure? = result { return true }
        return false
    }

    /// The loader's result, for a load that began at `start`; the caller keeps no reference to the function.
    func finish(_ result: consuming Result<LoadedFunction, Error>, start: UInt64) {
        condition.lock()
        self.result = consume result
        nanos = Clock.now() - start
        condition.broadcast()
        condition.unlock()
    }

    /// The load's result and time, once the loader returns; the load keeps no reference to the function after.
    func take() -> (Result<LoadedFunction, Error>, UInt64) {
        condition.lock()
        defer { condition.unlock() }
        while result == nil { condition.wait() }
        let taken = result!
        result = .failure(SolitonError.runtime("a load taken twice"))
        return (taken, nanos)
    }
}

/// A load's time: the loader's, and the part the run waited for (all of it when the run loads the function itself).
struct LoadTime {
    let load: UInt64
    let wait: UInt64
}

/// The functions a runtime holds loaded (11-runtime.md's ModelHost), with ADR-035's, ADR-038's and ADR-041's
/// residency: a step program's run first releases every function but the eager ones it calls; an eager function stays
/// loaded until another program runs; an on-demand one is released when the run next calls another. A run may start
/// loads ahead on background threads (`load(ahead:)`); a function loading counts as resident from the start of its
/// load, and a release waits for its load to end. Before a loaded function is released, every session reads out the
/// states in the MLStates it made.
final class ModelHost {
    let bundle: BundleManifest
    let loader: FunctionLoader
    let policy: LoadPolicy
    private(set) var loaded: [String: LoadedFunction] = [:]
    /// Loads started on background threads that no run has taken yet.
    private(set) var pending: [String: PendingLoad] = [:]
    /// Increments with every load, so that a call site bound to a released function is never reused.
    private(set) var generation = 0
    private var generations: [String: Int] = [:]
    private var sessions: [WeakSession] = []
    private let queue = DispatchQueue(label: "soliton.runtime.load", qos: .userInitiated, attributes: .concurrent)
    /// The step executor's tests observe residency here: called on the run's thread as each load starts, with the
    /// functions then resident, the one starting included.
    var onLoad: ((Set<String>) -> Void)?

    struct WeakSession {
        weak var session: Session?
    }

    init(bundle: BundleManifest, loader: FunctionLoader, policy: LoadPolicy = .ahead) {
        self.bundle = bundle
        self.loader = loader
        self.policy = policy
    }

    func register(_ session: Session) {
        sessions.removeAll { $0.session == nil }
        sessions.append(WeakSession(session: session))
    }

    /// The functions loaded or loading.
    var resident: Set<String> { Set(loaded.keys).union(pending.keys) }

    /// Loads in flight: started, the loader not yet returned.
    var inFlight: Int { pending.values.filter { !$0.finished }.count }

    func spec(_ key: String) throws -> FunctionSpec {
        guard let spec = bundle.functions[key] else {
            throw SolitonError.format("component \(bundle.component): no function \(key)")
        }
        return spec
    }

    /// Starts loading `key` on a background thread, unless it is loaded or loading.
    func load(ahead key: String) throws {
        guard loaded[key] == nil, pending[key] == nil else { return }
        let spec = try spec(key), loader = self.loader, url = bundle.url, load = PendingLoad()
        pending[key] = load
        onLoad?(resident)
        queue.async {
            let start = Clock.now()
            load.finish(Result { try loader.load(spec, bundle: url) }, start: start)
        }
    }

    /// The function `key`: loaded already, its load ahead waited for, or loaded now on this thread. A load ahead that
    /// failed (one of several at once under memory pressure, say) is made again here, on the run's thread, and no new
    /// load starts beside it (`Session.loadAhead`): only a load made when the function is called fails the run, and
    /// its error is the one reported. Returns the function, its load's generation, and the load's time if this call
    /// took the load (nil if it was loaded): the time of the load that gave the function, and all the run waited.
    func function(_ key: String) throws -> (LoadedFunction, Int, LoadTime?) {
        if let f = loaded[key] { return (f, generations[key]!, nil) }
        let f: LoadedFunction, time: LoadTime
        if let load = pending.removeValue(forKey: key) {
            let start = Clock.now()
            let (result, nanos) = load.take()
            if case .success(let taken) = result {
                f = taken
                time = LoadTime(load: nanos, wait: Clock.now() - start)
            } else {
                let (again, retried) = try loadNow(key)
                f = again
                time = LoadTime(load: retried, wait: Clock.now() - start)
            }
        } else {
            let (now, nanos) = try loadNow(key)
            f = now
            time = LoadTime(load: nanos, wait: nanos)
        }
        generation += 1
        loaded[key] = f
        generations[key] = generation
        return (f, generation, time)
    }

    /// The function `key` loaded on this thread, and the load's time.
    private func loadNow(_ key: String) throws -> (LoadedFunction, UInt64) {
        let spec = try spec(key)
        onLoad?(resident.union([key]))
        let start = Clock.now()
        let f = try loader.load(spec, bundle: bundle.url)
        return (f, Clock.now() - start)
    }

    /// Release every function but `keep`, loaded or loading.
    func hold(_ keep: Set<String>) throws {
        try release(resident.subtracting(keep))
    }

    /// Release the functions `keys`, giving back the memory their weights wired: a load in flight is waited for and
    /// dropped; before a loaded function is released, each session reads out the states in the MLStates it made.
    func release(_ keys: Set<String>) throws {
        for key in keys {
            if let load = pending.removeValue(forKey: key) { _ = load.take() }
        }
        let released = Set(loaded.keys).intersection(keys)
        guard !released.isEmpty else { return }
        for weak in sessions {
            try weak.session?.readOut(released)
        }
        for key in released {                               // freed here unless a call site still holds the model
            loaded[key] = nil
            generations[key] = nil
        }
    }
}

enum Clock {
    static func now() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
}
