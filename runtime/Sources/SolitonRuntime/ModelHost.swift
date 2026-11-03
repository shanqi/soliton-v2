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

public protocol FunctionLoader {
    func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction
}

/// The memory of a session's KV caches: IOSurface-backed pixel buffers where their layout allows (the default:
/// Core ML need not copy them at each call [E:EXP-0044]), or page-aligned host memory.
public enum KVBuffers: Sendable {
    case surface, host
}

/// Core ML's units, as the C ABI names them.
public enum ComputeUnits: Sendable {
    case cpuAndNeuralEngine, cpuOnly

    var coreML: MLComputeUnits { self == .cpuOnly ? .cpuOnly : .cpuAndNeuralEngine }
}

/// Loads each function with `MLModelConfiguration`: its units, its `functionName` and its manifest display name for
/// placement attribution, from the package's compiled model at its stable path.
public struct CoreMLLoader: FunctionLoader {
    public let units: ComputeUnits

    public init(units: ComputeUnits) { self.units = units }

    public func load(_ spec: FunctionSpec, bundle: URL) throws -> LoadedFunction {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units.coreML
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
        var features: [String: MLFeatureValue] = [:], conversions: [(Tensor, Tensor)] = []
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
        }
        let options = MLPredictionOptions()
        var written: [(String, Tensor)] = []
        for (port, tensor) in backings {
            guard let (dtype, shape) = outputs[port] else { throw SolitonError.runtime("\(key): no output \(port)") }
            guard tensor.dtype == dtype, tensor.shape == shape else {
                throw SolitonError.runtime("\(key): output \(port) is \(dtype) \(shape), not \(tensor.dtype) \(tensor.shape)")
            }
            written.append((port, tensor))
        }
        options.outputBackings = Dictionary(uniqueKeysWithValues: try written.map { ($0.0, try $0.1.multiArray) })
        var surfaces: [Tensor] = []
        for tensor in bound.values where tensor.isSurface && !surfaces.contains(where: { $0 === tensor }) {
            surfaces.append(tensor)
        }
        return CoreMLCallSite(function: self, provider: try MLDictionaryFeatureProvider(dictionary: features),
                              options: options, conversions: conversions, outputs: written, surfaces: surfaces)
    }
}

final class CoreMLCallSite: CallSite {
    let function: CoreMLFunction
    let provider: MLDictionaryFeatureProvider
    let options: MLPredictionOptions
    let conversions: [(Tensor, Tensor)]
    let outputs: [(String, Tensor)]
    /// The IOSurface-backed inputs, handed to the device for the call.
    let surfaces: [Tensor]
    private(set) var handOvers = 0

    init(function: CoreMLFunction, provider: MLDictionaryFeatureProvider, options: MLPredictionOptions,
         conversions: [(Tensor, Tensor)], outputs: [(String, Tensor)], surfaces: [Tensor]) {
        self.function = function
        self.provider = provider
        self.options = options
        self.conversions = conversions
        self.outputs = outputs
        self.surfaces = surfaces
    }

    func run(state: FunctionState?) throws {
        for (source, converted) in conversions {
            for i in 0..<source.count { HostOps.store(converted, i, source.float(at: i)) }
        }
        let result: MLFeatureProvider = try Tensor.handedToDevice(surfaces, released: &handOvers) {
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
        for (port, tensor) in outputs {                 // an output Core ML did not write to its backing
            guard let array = result.featureValue(for: port)?.multiArrayValue else {
                throw SolitonError.runtime("\(function.key): no output \(port)")
            }
            let same = array.withUnsafeBytes { $0.baseAddress == UnsafeRawPointer(tensor.pointer) }
            if !same { try StridedCopy.copy(array, into: tensor) }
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

/// The functions a runtime holds loaded (11-runtime.md's ModelHost), with ADR-035's and ADR-038's residency: a step
/// program's run first releases every function but the eager ones it calls; an eager function stays loaded until
/// another program runs; an on-demand one is released when the run next calls another. Before a function is
/// released, every session reads out the states in the MLStates it made.
final class ModelHost {
    let bundle: BundleManifest
    let loader: FunctionLoader
    private(set) var loaded: [String: LoadedFunction] = [:]
    /// Increments with every load, so that a call site bound to a released function is never reused.
    private(set) var generation = 0
    private var generations: [String: Int] = [:]
    private var sessions: [WeakSession] = []

    struct WeakSession {
        weak var session: Session?
    }

    init(bundle: BundleManifest, loader: FunctionLoader) {
        self.bundle = bundle
        self.loader = loader
    }

    func register(_ session: Session) {
        sessions.removeAll { $0.session == nil }
        sessions.append(WeakSession(session: session))
    }

    /// The function `key`, loaded if it is not: (the function, its load's generation, the load's time in ns or nil).
    func function(_ key: String) throws -> (LoadedFunction, Int, UInt64?) {
        if let f = loaded[key] { return (f, generations[key]!, nil) }
        guard let spec = bundle.functions[key] else {
            throw SolitonError.format("component \(bundle.component): no function \(key)")
        }
        let start = Clock.now()
        let f = try loader.load(spec, bundle: bundle.url)
        generation += 1
        loaded[key] = f
        generations[key] = generation
        return (f, generation, Clock.now() - start)
    }

    /// Release every loaded function but `keep`, giving back the memory its weights wired; each session first reads
    /// out the states in the MLStates the released functions made.
    func hold(_ keep: Set<String>) throws {
        let released = Set(loaded.keys).subtracting(keep)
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
