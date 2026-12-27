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
