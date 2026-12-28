import Foundation

/// A table of the bundle's token rows (`host/embedding`, or one a lookup names), memory-mapped and dequantized one
/// row, or some of its groups of columns, at a time, as the prototype's `EmbeddingTable`: MLX's affine codes,
/// LSB-first in uint32 words, times their group's scale plus its bias, in float32; or a float table as stored.
final class EmbeddingTable {
    struct Stored {
        let dtype: String
        let shape: [Int]
        let offset: Int
    }

    let data: Data
    let tensors: [String: Stored]
    let names: [String]
    /// The token ids of the table's clusters, one cluster's after another's, where the bundle keeps them beside it.
    let ordering: Stored?
    let kind: String
    let bits: Int
    let groupSize: Int
    /// The table's rows (the vocabulary) and their width.
    let rows: Int
    let width: Int
    /// The tables of a rank 3, one for each axis: its first dimension. 1 for a table of rank 2.
    let axes: Int

    /// The table in `directory`; one of `rank` 3 (a table for each of several axes) has the rows of its first two
    /// dimensions, one axis's after another's.
    init(directory: URL, rank: Int = 2) throws {
        let describedURL = directory.appendingPathComponent("embedding.json")
        let described: JSON
        do {
            described = try JSON.parse(Array(try Data(contentsOf: describedURL)))
        } catch let e as SolitonError {
            throw e.within(describedURL.path)
        } catch {
            throw SolitonError.io("\(describedURL.path): cannot be read (\(error.localizedDescription))")
        }
        let url = directory.appendingPathComponent("embedding.safetensors")
        do {
            data = try Data(contentsOf: url, options: .alwaysMapped)
        } catch {
            throw SolitonError.io("\(url.path): cannot be read (\(error.localizedDescription))")
        }
        guard data.count >= 8 else { throw SolitonError.format("\(url.path): not a safetensors file") }
        let length = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard let n = Int(exactly: length), n <= data.count - 8,
              case .object(let header) = try JSON.parse(Array(data[8..<8 + n])) else {
            throw SolitonError.format("\(url.path): not a safetensors file")
        }
        var tensors: [String: Stored] = [:]
        for (name, h) in header where name != "__metadata__" {
            guard let dtype = h["dtype"]?.string, let shapeValues = h["shape"]?.array,
                  let offsetValues = h["data_offsets"]?.array, offsetValues.count == 2 else {
                throw SolitonError.format("\(url.path): tensor \(name) has no dtype, shape or offsets")
            }
            let shape = shapeValues.compactMap(\.int), offsets = offsetValues.compactMap(\.int)
            guard shape.count == shapeValues.count, offsets.count == 2 else {
                throw SolitonError.format("\(url.path): tensor \(name) has a shape or offsets that are not integers")
            }
            let size = ["U32": 4, "I32": 4, "F32": 4, "F16": 2, "BF16": 2][dtype]
            var bytes = size ?? 0
            for d in shape {
                let (product, overflow) = bytes.multipliedReportingOverflow(by: d)
                guard d >= 0, !overflow else { bytes = -1; break }
                bytes = product
            }
            guard size != nil, bytes >= 0, offsets[0] >= 0, offsets[1] >= offsets[0], offsets[1] - offsets[0] == bytes,
                  offsets[1] <= data.count - 8 - n else {
                throw SolitonError.format("\(url.path): tensor \(name) (\(dtype), \(shape)) does not fit its bytes")
            }
            tensors[name] = Stored(dtype: dtype, shape: shape, offset: 8 + n + offsets[0])
        }
        self.tensors = tensors
        let listed = described["tensors"]?.array ?? []
        names = listed.compactMap(\.string)
        guard names.count == listed.count else {
            throw SolitonError.format("\(directory.path): its tensors are not all named by strings")
        }
        ordering = try (described["beside"]?.array?.first?.string).map { name in
            guard let t = tensors[name], t.dtype == "I32", t.shape.count == 1 else {
                throw SolitonError.format("\(directory.path): no int32 list of token ids \(name) beside the table")
            }
            return t
        }
        kind = described["format"]?["kind"]?.string ?? ""
        bits = described["format"]?["bits"]?.int ?? 0
        groupSize = described["format"]?["group_size"]?.int ?? 0
        guard let first = names.first, let table = tensors[first], table.shape.count == rank,
              table.shape.allSatisfy({ $0 > 0 }), rank == 2 || kind != "affine" else {
            throw SolitonError.format("\(directory.path): no \(rank)-dimensional table with rows")
        }
        rows = table.shape.dropLast().reduce(1, *)          // its bytes fit the file, so this does not overflow
        axes = rank == 3 ? table.shape[0] : 1
        if kind == "affine" {
            guard names.count == 3, names.allSatisfy({ tensors[$0] != nil }), [2, 4, 8].contains(bits), groupSize > 0,
                  groupSize % (32 / bits) == 0, table.dtype == "U32",
                  tensors[names[1]]!.shape == tensors[names[2]]!.shape,
                  names.dropFirst().allSatisfy({ ["F16", "BF16", "F32"].contains(tensors[$0]!.dtype) }) else {
                throw SolitonError.format("\(directory.path): an affine table needs uint32 codes, scales and biases")
            }
            let (scaled, overflow) = table.shape[1].multipliedReportingOverflow(by: 32 / bits)
            guard !overflow else { throw SolitonError.format("\(directory.path): a table of \(table.shape[1]) words") }
            width = scaled
            guard width % groupSize == 0, tensors[names[1]]!.shape == [rows, width / groupSize] else {
                throw SolitonError.format("\(directory.path): the scales do not match \(width / groupSize) groups")
            }
        } else {
            guard ["F16", "F32", "BF16"].contains(table.dtype) else {
                throw SolitonError.format("\(directory.path): a \(table.dtype) table is not one the runtime reads")
            }
            width = table.shape[rank - 1]
        }
    }

    /// The columns a row is read by: an affine table's groups, else single columns.
    var unit: Int { kind == "affine" ? groupSize : 1 }

    /// The groups of `unit` columns that hold `columns`.
    func groups(covering columns: Range<Int>) -> Range<Int> {
        columns.lowerBound / unit..<(columns.upperBound + unit - 1) / unit
    }

    /// The row of `id` over the groups `taken` as float32, into `out` (as many times `unit` values).
    func row(_ id: Int, groups taken: Range<Int>, into out: UnsafeMutablePointer<Float>) throws {
        guard id >= 0 && id < rows else {
            throw SolitonError.invalid("token \(id) is outside the embedding table's \(rows) rows")
        }
        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!
            if kind != "affine" {
                let t = tensors[names[0]]!
                for d in taken { out[d - taken.lowerBound] = EmbeddingTable.float(base, t, id * width + d) }
                return
            }
            let codes = tensors[names[0]]!, scales = tensors[names[1]]!, biases = tensors[names[2]]!
            let perWord = 32 / bits, mask = UInt32((1 << bits) - 1), groups = width / groupSize
            let words = base + codes.offset + 4 * id * (width / perWord), first = taken.lowerBound * groupSize
            for g in taken {
                let scale = EmbeddingTable.float(base, scales, id * groups + g)
                let bias = EmbeddingTable.float(base, biases, id * groups + g)
                for w in g * groupSize / perWord..<(g + 1) * groupSize / perWord {
                    let word = UInt32(littleEndian: words.loadUnaligned(fromByteOffset: 4 * w, as: UInt32.self))
                    for k in 0..<perWord {
                        let q = (word >> UInt32(k * bits)) & mask
                        let scaled = Float(q) * scale         // two roundings, as NumPy's product, then its sum
                        out[w * perWord + k - first] = scaled + bias
                    }
                }
            }
        }
    }

    /// The token, of those of the `clusters` (of `count` of one size), whose row has the highest product with `h`; the
    /// first of several.
    func likeliest(of clusters: [Int], among count: Int, given h: [Float]) throws -> Int32 {
        guard let ordering, h.count == width, count > 0, ordering.shape[0] % count == 0, ordering.shape[0] > 0,
              clusters.allSatisfy({ $0 >= 0 && $0 < count }) else {
            throw SolitonError.format("a table with no token ids of \(count) clusters beside it")
        }
        let size = ordering.shape[0] / count, nibbles = kind == "affine" && bits == 4 && groupSize % 32 == 0
        let even = stride(from: 0, to: width, by: 2).map { h[$0] }, odd = stride(from: 1, to: width, by: 2).map { h[$0] }
        let groups = width / unit, sums = (0..<groups).map { g in h[g * unit..<(g + 1) * unit].reduce(0, +) }
        var best: (score: Float, token: Int32)?, row = [Float](repeating: 0, count: width)
        try data.withUnsafeBytes { raw in
            let base = raw.baseAddress!, ids = base + ordering.offset
            for c in clusters {
                for i in c * size..<(c + 1) * size {
                    let token = Int32(littleEndian: ids.loadUnaligned(fromByteOffset: 4 * i, as: Int32.self))
                    guard token >= 0, Int(token) < rows else {
                        throw SolitonError.format("a cluster's token \(token) is outside the table's \(rows) rows")
                    }
                    var score: Float = 0
                    if nibbles {
                        score = product(base, Int(token), even, odd, sums)
                    } else {
                        try row.withUnsafeMutableBufferPointer {
                            try self.row(Int(token), groups: 0..<groups, into: $0.baseAddress!)
                        }
                        for d in 0..<width { score += row[d] * h[d] }
                    }
                    if best == nil || score > best!.score { best = (score, token) }
                }
            }
        }
        guard let best else { throw SolitonError.format("no cluster to pick a token from") }
        return best.token
    }

    /// The product of a 4-bit row with a row of floats, given as its even and its odd values and each group's sum: a
    /// byte holds two codes, the even one low, and a group's codes share their scale and bias.
    @inline(__always)
    private func product(_ base: UnsafeRawPointer, _ id: Int, _ even: [Float], _ odd: [Float], _ sums: [Float]) -> Float {
        let scales = tensors[names[1]]!, biases = tensors[names[2]]!, groups = sums.count, bytes = groupSize / 2
        let codes = base + tensors[names[0]]!.offset + id * width / 2
        var total: Float = 0
        even.withUnsafeBytes { even in
            odd.withUnsafeBytes { odd in
                for g in 0..<groups {
                    var sum = SIMD16<Float>.zero
                    for b in stride(from: g * bytes, to: (g + 1) * bytes, by: 16) {
                        let pair = codes.loadUnaligned(fromByteOffset: b, as: SIMD16<UInt8>.self)
                        let low = SIMD16<Float>(pair & 15), high = SIMD16<Float>(pair &>> 4)
                        sum += low * even.loadUnaligned(fromByteOffset: 4 * b, as: SIMD16<Float>.self)
                        sum += high * odd.loadUnaligned(fromByteOffset: 4 * b, as: SIMD16<Float>.self)
                    }
                    total += sum.sum() * EmbeddingTable.float(base, scales, id * groups + g)
                        + sums[g] * EmbeddingTable.float(base, biases, id * groups + g)
                }
            }
        }
        return total
    }

    /// Element `i` of a stored float tensor as float32 (bf16 by its bit pattern).
    static func float(_ base: UnsafeRawPointer, _ t: Stored, _ i: Int) -> Float {
        switch t.dtype {
        case "BF16": Float(bitPattern: UInt32(UInt16(littleEndian: (base + t.offset).loadUnaligned(fromByteOffset: 2 * i,
                                                                                                    as: UInt16.self))) << 16)
        case "F16": Float(Float16(bitPattern: UInt16(littleEndian: (base + t.offset).loadUnaligned(fromByteOffset: 2 * i,
                                                                                                  as: UInt16.self))))
        default: Float(bitPattern: UInt32(littleEndian: (base + t.offset).loadUnaligned(fromByteOffset: 4 * i,
                                                                                      as: UInt32.self)))
        }
    }
}
