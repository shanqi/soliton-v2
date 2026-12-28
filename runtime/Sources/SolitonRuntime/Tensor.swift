import CoreML
import CoreVideo
import Foundation

/// The element types the runtime holds: fp16 for everything a function sees (ADR-032), float32 logits, int32 tokens
/// and positions.
public enum DType: Sendable, Equatable {
    case float16, float32, int32

    public var size: Int { self == .float16 ? 2 : 4 }

    /// A manifest or host-op dtype (`fp16`, `fp32`; nil means fp32, as the interpreter's default).
    public init(manifest name: String?) throws {
        switch name {
        case "fp16": self = .float16
        case nil, "fp32": self = .float32
        case "int32": self = .int32
        default: throw SolitonError.format("dtype \(name!) is not one the runtime holds")
        }
    }

    init(_ type: MLMultiArrayDataType) throws {
        switch type {
        case .float16: self = .float16
        case .float32: self = .float32
        case .int32: self = .int32
        default: throw SolitonError.runtime("Core ML data type \(type.rawValue) is not one the runtime holds")
        }
    }

    var multiArrayType: MLMultiArrayDataType {
        switch self {
        case .float16: .float16
        case .float32: .float32
        case .int32: .int32
        }
    }
}

/// A contiguous host tensor (the buffer pool's unit, 11-runtime.md), on page-aligned memory or, for an fp16 tensor
/// the Neural Engine reads (a KV cache), on an IOSurface-backed pixel buffer, which Core ML need not copy at each call
/// [E:EXP-0044]. Its `multiArray` shares the memory, so a function reads its inputs from, and writes its outputs to,
/// the tensors the session keeps, step after step, with nothing allocated or copied per call. A surface tensor's
/// pixel buffer stays locked for the host, which reaches it through `pointer`, except while a call reads it.
public final class Tensor {
    public let dtype: DType
    public let shape: [Int]
    public let count: Int
    /// Elements from one row (of the last dimension) to the next: as many as a row has, or more where a call's result
    /// lies on a surface whose rows are padded (`surface(_:padded:)`). `float(at:)` counts the elements alone.
    let rowStride: Int
    public private(set) var pointer: UnsafeMutableRawPointer
    let array: MLMultiArray?
    let surface: CVPixelBuffer?
    private var lockedForHost = false

    static let alignment = 16384

    /// A zeroed tensor. A tensor of rank 0 or with no elements is host-only (it has no `multiArray`).
    public init(_ dtype: DType, _ shape: [Int]) throws {
        var elements = 1
        for d in shape {
            let (product, overflow) = elements.multipliedReportingOverflow(by: d)
            guard d >= 0, !overflow else { throw SolitonError.invalid("a tensor of shape \(shape)") }
            elements = product
        }
        let (size, overflow) = elements.multipliedReportingOverflow(by: dtype.size)
        guard !overflow, size <= Int.max - Tensor.alignment else {
            throw SolitonError(.memory, "a tensor of shape \(shape) is too large")
        }
        self.dtype = dtype
        self.shape = shape
        count = elements
        rowStride = shape.last ?? 1
        let bytes = max(size, 1)
        let rounded = (bytes + Tensor.alignment - 1) / Tensor.alignment * Tensor.alignment
        var memory: UnsafeMutableRawPointer?
        guard posix_memalign(&memory, Tensor.alignment, rounded) == 0, let memory else {
            throw SolitonError(.memory, "cannot allocate \(rounded) bytes for a tensor of shape \(shape)")
        }
        memset(memory, 0, rounded)
        pointer = memory
        surface = nil
        if shape.isEmpty || count == 0 {
            array = nil
        } else {
            // The array owns the memory: it frees it once neither the tensor nor Core ML holds it.
            do {
                array = try MLMultiArray(dataPointer: memory, shape: shape.map { NSNumber(value: $0) },
                                         dataType: dtype.multiArrayType,
                                         strides: Tensor.strides(shape).map { NSNumber(value: $0) },
                                         deallocator: { free($0) })
            } catch {
                free(memory)
                throw SolitonError(.memory, "no Core ML view of a tensor of shape \(shape): \(error.localizedDescription)")
            }
        }
    }

    /// A zeroed fp16 tensor on an IOSurface-backed pixel buffer (OneComponent16Half, the last dimension its width),
    /// or nil where the buffer would not hold the tensor contiguously (a padded row, a rank below 2). With `padded`, a
    /// row may be: that is how the Neural Engine lays out narrow rows, so it can write a result there itself.
    public static func surface(_ shape: [Int], padded: Bool = false) -> Tensor? {
        guard shape.count >= 2, let width = shape.last, width > 0, shape.allSatisfy({ $0 > 0 }) else { return nil }
        var elements = 1
        for d in shape {
            let (product, overflow) = elements.multipliedReportingOverflow(by: d)
            if overflow { return nil }                      // the page-aligned init refuses the shape
            elements = product
        }
        let height = elements / width
        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half, attributes,
                                  &buffer) == kCVReturnSuccess, let buffer,
              case let bytes = CVPixelBufferGetBytesPerRow(buffer), bytes == width * 2 || padded && bytes % 2 == 0 else {
            return nil
        }
        let array = MLMultiArray(pixelBuffer: buffer, shape: shape.map { NSNumber(value: $0) }), row = bytes / 2
        guard array.strides.map(\.intValue) == strides(shape.dropLast() + [row]), array.dataType == .float16 else {
            return nil
        }
        return Tensor(surface: buffer, array: array, shape: shape, rowStride: row)
    }

    private init?(surface: CVPixelBuffer, array: MLMultiArray, shape: [Int], rowStride: Int) {
        guard CVPixelBufferLockBaseAddress(surface, []) == kCVReturnSuccess else { return nil }
        guard let base = CVPixelBufferGetBaseAddress(surface) else {
            CVPixelBufferUnlockBaseAddress(surface, [])
            return nil
        }
        dtype = .float16
        self.shape = shape
        count = shape.reduce(1, *)
        self.rowStride = rowStride
        pointer = base
        self.array = array
        self.surface = surface
        lockedForHost = true
        memset(base, 0, extent * 2)
    }

    deinit {
        if let surface {
            if lockedForHost { CVPixelBufferUnlockBaseAddress(surface, []) }
        } else if array == nil {
            free(pointer)
        }
    }

    var isSurface: Bool { surface != nil }
    /// Whether it holds a conv or recurrent state, which calls take and return. No host step touches one, so a surface
    /// stays with the device from call to call, and whatever does touch it (a snapshot, a reset) takes it back first
    /// (`ensureHostAccess`); a KV cache is taken back after every call, for the host's store.
    var isCarriedState = false
    /// Whether it holds a KV cache, which a call that takes it on a surface is handed without a copy (`kvHandOvers`).
    var isCache = false

    /// Hands a surface tensor to the device for a call: the host lock released, so that the call sees the host's
    /// writes. A page-aligned tensor needs nothing. Returns whether it released the lock.
    @discardableResult
    func releaseToDevice() -> Bool {
        guard let surface, lockedForHost else { return false }
        CVPixelBufferUnlockBaseAddress(surface, [])
        lockedForHost = false
        return true
    }

    /// Takes a surface tensor back for the host after a call.
    func reclaimForHost() throws {
        guard let surface, !lockedForHost else { return }
        guard CVPixelBufferLockBaseAddress(surface, []) == kCVReturnSuccess else {
            throw SolitonError.runtime("cannot lock a tensor's pixel buffer for the host")
        }
        guard let base = CVPixelBufferGetBaseAddress(surface) else {
            CVPixelBufferUnlockBaseAddress(surface, [])
            throw SolitonError.runtime("a tensor's pixel buffer has no base address")
        }
        pointer = base
        lockedForHost = true
    }

    /// Whether the host may touch the tensor's memory now (always, for page-aligned memory).
    var isLockedForHost: Bool { surface == nil || lockedForHost }

    /// Before host code writes the tensor: a surface whose taking back failed after a call is locked again, or the
    /// write is refused.
    func ensureHostAccess() throws {
        if !isLockedForHost { try reclaimForHost() }
    }

    /// Runs `body` (a call) with `tensors` handed to the device, then takes every one back for the host, even when
    /// `body` or one of the locks fails; the body's error wins, then the first lock's. `released` counts the tensors
    /// whose lock the call released.
    static func handedToDevice<R>(_ tensors: [Tensor], released: inout Int, _ body: () throws -> R) throws -> R {
        released = 0
        for tensor in tensors where tensor.releaseToDevice() { released += 1 }
        let result = Result { try body() }
        var failure: Error?
        for tensor in tensors {
            do { try tensor.reclaimForHost() } catch { failure = failure ?? error }
        }
        let value = try result.get()
        if let failure { throw failure }
        return value
    }

    /// The Core ML view of this tensor's memory.
    public var multiArray: MLMultiArray {
        get throws {
            guard let array else { throw SolitonError.runtime("a tensor of shape \(shape) has no Core ML view") }
            return array
        }
    }

    public var byteCount: Int { count * dtype.size }

    /// Whether the elements lie one after another.
    var isContiguous: Bool { shape.isEmpty || rowStride == shape[shape.count - 1] }

    /// How many elements the memory holds, the padding of its rows among them.
    private var extent: Int { isContiguous ? count : count / shape[shape.count - 1] * rowStride }

    /// Where element `i` lies in the memory.
    @inline(__always)
    func place(of i: Int) -> Int {
        guard let width = shape.last, rowStride != width else { return i }
        return i / width * rowStride + i % width
    }

    static func strides(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        for i in stride(from: shape.count - 2, through: 0, by: -1) { strides[i] = strides[i + 1] * shape[i + 1] }
        return strides
    }

    public func floats() -> UnsafeMutableBufferPointer<Float> {
        UnsafeMutableBufferPointer(start: pointer.assumingMemoryBound(to: Float.self), count: count)
    }

    /// The memory's halves, the padding of its rows among them where it is not contiguous.
    public func halves() -> UnsafeMutableBufferPointer<Float16> {
        UnsafeMutableBufferPointer(start: pointer.assumingMemoryBound(to: Float16.self), count: extent)
    }

    public func ints() -> UnsafeMutableBufferPointer<Int32> {
        UnsafeMutableBufferPointer(start: pointer.assumingMemoryBound(to: Int32.self), count: count)
    }

    /// The tensor's first element as an integer (a position, a length).
    public func scalar() throws -> Int {
        guard count > 0 else { throw SolitonError.runtime("an empty tensor where a scalar is expected") }
        return try integer(at: 0)
    }

    /// Element `i` as an integer; a value that is not one (NaN, infinite, fractional) is refused.
    public func integer(at i: Int) throws -> Int {
        if dtype == .int32 { return Int(ints()[i]) }
        let v = float(at: i)
        guard let n = Int(exactly: v) else { throw SolitonError.runtime("\(v) where an integer is expected") }
        return n
    }

    public func zero() { memset(pointer, 0, extent * dtype.size) }

    /// Element `i` as a Float, whatever the dtype.
    func float(at element: Int) -> Float {
        let i = place(of: element)
        return switch dtype {
        case .float16: Float(halves()[i])
        case .float32: floats()[i]
        case .int32: Float(ints()[i])
        }
    }
}

/// A float as an int32, truncated toward zero and saturated, NaN as 0 (a conversion that never traps).
func saturating(_ v: Float) -> Int32 {
    v.isNaN ? 0 : v >= 0x1p31 ? .max : v <= -0x1p31 ? .min : Int32(v)
}

/// Copies between tensors and Core ML arrays of the same shape whose strides may be padded (a state's buffer, an
/// output without a backing), converting between fp16 and float32 where they differ.
enum StridedCopy {
    static func copy(_ array: MLMultiArray, into tensor: Tensor) throws {
        try check(array, tensor)
        let type = try DType(array.dataType)
        let strides = array.strides.map(\.intValue)
        array.withUnsafeBytes { raw in
            if type == tensor.dtype, tensor.isContiguous, let runs = runs(tensor.shape, strides) {
                for (dst, src, n) in runs {
                    memcpy(tensor.pointer + dst * type.size, raw.baseAddress! + src * type.size, n * type.size)
                }
                return
            }
            walk(tensor.shape, strides) { i, src in
                convert(from: raw.baseAddress!, type, src, to: tensor.pointer, tensor.dtype, tensor.place(of: i))
            }
        }
    }

    static func copy(_ tensor: Tensor, into array: MLMultiArray) throws {
        try check(array, tensor)
        let type = try DType(array.dataType)
        let strides = array.strides.map(\.intValue)
        array.withUnsafeMutableBytes { raw, _ in
            if type == tensor.dtype, tensor.isContiguous, let runs = runs(tensor.shape, strides) {
                for (src, dst, n) in runs {
                    memcpy(raw.baseAddress! + dst * type.size, tensor.pointer + src * type.size, n * type.size)
                }
                return
            }
            walk(tensor.shape, strides) { i, dst in
                convert(from: tensor.pointer, tensor.dtype, tensor.place(of: i), to: raw.baseAddress!, type, dst)
            }
        }
    }

    /// The runs of `shape` laid out with `strides` whose last stride is 1, as (contiguous index, strided index,
    /// elements): one run for a contiguous layout, one per row of the last dimension otherwise; nil for any other
    /// layout. A copy between equal dtypes is then a few `memcpy`s (the 27B's DeltaNet states, 79.4 MB, in about
    /// 2.5 ms [E:EXP-0057]) where `walk` takes an element at a time.
    static func runs(_ shape: [Int], _ strides: [Int]) -> [(Int, Int, Int)]? {
        let count = shape.reduce(1, *)
        if count == 0 { return [] }
        if shape.isEmpty { return [(0, 0, 1)] }
        if strides == Tensor.strides(shape) { return [(0, 0, count)] }
        guard strides.count == shape.count, strides.last == 1, let inner = shape.last else { return nil }
        var out: [(Int, Int, Int)] = [], index = [Int](repeating: 0, count: shape.count - 1)
        out.reserveCapacity(count / inner)
        for row in 0..<(count / inner) {
            var offset = 0
            for k in index.indices { offset += index[k] * strides[k] }
            out.append((row * inner, offset, inner))
            var k = index.count - 1
            while k >= 0 {
                index[k] += 1
                if index[k] < shape[k] { break }
                index[k] = 0
                k -= 1
            }
        }
        return out
    }

    static func check(_ array: MLMultiArray, _ tensor: Tensor) throws {
        let shape = array.shape.map(\.intValue)
        guard shape == tensor.shape else {
            throw SolitonError.runtime("an array of shape \(shape) where \(tensor.shape) is expected")
        }
    }

    /// Calls `body(contiguous index, strided index)` for every element of `shape`, in order.
    static func walk(_ shape: [Int], _ strides: [Int], _ body: (Int, Int) -> Void) {
        let count = shape.reduce(1, *)
        guard count > 0 else { return }
        let rank = shape.count
        if rank == 0 {
            body(0, 0)
            return
        }
        var index = [Int](repeating: 0, count: rank)
        var offset = 0
        for i in 0..<count {
            body(i, offset)
            var d = rank - 1
            while d >= 0 {
                index[d] += 1
                offset += strides[d]
                if index[d] < shape[d] { break }
                offset -= strides[d] * shape[d]
                index[d] = 0
                d -= 1
            }
        }
    }

    @inline(__always)
    static func convert(from src: UnsafeRawPointer, _ srcType: DType, _ i: Int, to dst: UnsafeMutableRawPointer,
                        _ dstType: DType, _ j: Int) {
        switch (srcType, dstType) {
        case (.float16, .float16):
            dst.assumingMemoryBound(to: UInt16.self)[j] = src.assumingMemoryBound(to: UInt16.self)[i]
        case (.float32, .float32), (.int32, .int32):
            dst.assumingMemoryBound(to: UInt32.self)[j] = src.assumingMemoryBound(to: UInt32.self)[i]
        case (.float16, .float32):
            dst.assumingMemoryBound(to: Float.self)[j] = Float(src.assumingMemoryBound(to: Float16.self)[i])
        case (.float32, .float16):
            dst.assumingMemoryBound(to: Float16.self)[j] = Float16(src.assumingMemoryBound(to: Float.self)[i])
        case (.int32, .float16):
            dst.assumingMemoryBound(to: Float16.self)[j] = Float16(Float(src.assumingMemoryBound(to: Int32.self)[i]))
        case (.int32, .float32):
            dst.assumingMemoryBound(to: Float.self)[j] = Float(src.assumingMemoryBound(to: Int32.self)[i])
        case (.float16, .int32):
            dst.assumingMemoryBound(to: Int32.self)[j] = saturating(Float(src.assumingMemoryBound(to: Float16.self)[i]))
        case (.float32, .int32):
            dst.assumingMemoryBound(to: Int32.self)[j] = saturating(src.assumingMemoryBound(to: Float.self)[i])
        }
    }
}
