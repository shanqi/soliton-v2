import CoreML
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

/// A contiguous host tensor on page-aligned memory (the buffer pool's unit, 11-runtime.md). Its `multiArray`
/// shares the memory, so a function reads its inputs from, and writes its outputs to, the tensors the session
/// keeps, step after step, with nothing allocated or copied per call.
public final class Tensor {
    public let dtype: DType
    public let shape: [Int]
    public let count: Int
    public let pointer: UnsafeMutableRawPointer
    let array: MLMultiArray?

    static let alignment = 16384

    /// A zeroed tensor. A tensor of rank 0 or with no elements is host-only (it has no `multiArray`).
    public init(_ dtype: DType, _ shape: [Int]) throws {
        guard shape.allSatisfy({ $0 >= 0 }) else { throw SolitonError.invalid("a tensor of shape \(shape)") }
        self.dtype = dtype
        self.shape = shape
        count = shape.reduce(1, *)
        let bytes = max(count * dtype.size, 1)
        let rounded = (bytes + Tensor.alignment - 1) / Tensor.alignment * Tensor.alignment
        var memory: UnsafeMutableRawPointer?
        guard posix_memalign(&memory, Tensor.alignment, rounded) == 0, let memory else {
            throw SolitonError(.memory, "cannot allocate \(rounded) bytes for a tensor of shape \(shape)")
        }
        memset(memory, 0, rounded)
        pointer = memory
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

    deinit {
        if array == nil { free(pointer) }
    }

    /// The Core ML view of this tensor's memory.
    public var multiArray: MLMultiArray {
        get throws {
            guard let array else { throw SolitonError.runtime("a tensor of shape \(shape) has no Core ML view") }
            return array
        }
    }

    public var byteCount: Int { count * dtype.size }

    static func strides(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        for i in stride(from: shape.count - 2, through: 0, by: -1) { strides[i] = strides[i + 1] * shape[i + 1] }
        return strides
    }

    public func floats() -> UnsafeMutableBufferPointer<Float> {
        UnsafeMutableBufferPointer(start: pointer.assumingMemoryBound(to: Float.self), count: count)
    }

    public func halves() -> UnsafeMutableBufferPointer<Float16> {
        UnsafeMutableBufferPointer(start: pointer.assumingMemoryBound(to: Float16.self), count: count)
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

    public func zero() { memset(pointer, 0, byteCount) }

    /// Element `i` as a Float, whatever the dtype.
    func float(at i: Int) -> Float {
        switch dtype {
        case .float16: Float(halves()[i])
        case .float32: floats()[i]
        case .int32: Float(ints()[i])
        }
    }
}

/// A float as an int32, truncated toward zero and saturated, NaN as 0 (a conversion that never traps).
func saturating(_ v: Float) -> Int32 {
    v.isNaN ? 0 : v >= 2_147_483_647 ? .max : v <= -2_147_483_648 ? .min : Int32(v)
}

/// Copies between tensors and Core ML arrays of the same shape whose strides may be padded (a state's buffer, an
/// output without a backing), converting between fp16 and float32 where they differ.
enum StridedCopy {
    static func copy(_ array: MLMultiArray, into tensor: Tensor) throws {
        try check(array, tensor)
        let type = try DType(array.dataType)
        let strides = array.strides.map(\.intValue)
        array.withUnsafeBytes { raw in
            walk(tensor.shape, strides) { dst, src in
                convert(from: raw.baseAddress!, type, src, to: tensor.pointer, tensor.dtype, dst)
            }
        }
    }

    static func copy(_ tensor: Tensor, into array: MLMultiArray) throws {
        try check(array, tensor)
        let type = try DType(array.dataType)
        let strides = array.strides.map(\.intValue)
        array.withUnsafeMutableBytes { raw, _ in
            walk(tensor.shape, strides) { src, dst in
                convert(from: tensor.pointer, tensor.dtype, src, to: raw.baseAddress!, type, dst)
            }
        }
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
