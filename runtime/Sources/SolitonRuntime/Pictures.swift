import Foundation

/// A picture in the caller's memory: 8 bits each of red, green and blue, row by row from the top, `rowBytes` from the
/// start of one row to the start of the next.
public struct Picture {
    public let pixels: UnsafePointer<UInt8>
    public let width: Int
    public let height: Int
    public let rowBytes: Int

    /// The longest side the runtime takes, in pixels.
    static let longest = 1 << 16

    public init(pixels: UnsafePointer<UInt8>, width: Int, height: Int, rowBytes: Int) throws {
        try Picture.check(width: width, height: height)
        guard rowBytes >= 3 * width, rowBytes <= 1 << 32 else {
            throw SolitonError.invalid("a picture \(width) pixels wide with rows of \(rowBytes) bytes")
        }
        self.pixels = pixels
        self.width = width
        self.height = height
        self.rowBytes = rowBytes
    }

    static func check(width: Int, height: Int) throws {
        guard width > 0, height > 0, width <= longest, height <= longest else {
            throw SolitonError.invalid("a picture of \(width) x \(height) pixels")
        }
    }
}

/// `host.image_patches`: what the host makes of a picture for an encoder of its patches, value for value as the
/// compiler's interpreter (`soliton.interp.pictures`, which describes it). The picture is resized to whole pooling
/// cells, cut into patches and laid out cell by cell with the padding last; beside the patches come their learned
/// position rows, their rotary embedding's cosines and sines, and the mask that hides the padding.
struct ImagePatches {
    static let op = "host.image_patches"
    /// The fixed point of the resize filter's weights: 32 bits less the pixel's 8 and 2 of headroom.
    static let bits = 22

    let patch: Int, cell: Int, patches: Int, dims: Int
    let base: Double
    let dtype: DType

    init(_ attrs: [String: JSON]) throws {
        patch = try HostOps.int(attrs["patch"], "patch")
        cell = try HostOps.int(attrs["cell"], "cell")
        patches = try HostOps.int(attrs["patches"], "patches")
        dims = try HostOps.int(attrs["dims"], "dims")
        base = try HostOps.double(attrs["base"], "base")
        dtype = try DType(manifest: attrs["dtype"]?.string ?? "fp16")
        guard (1...4096).contains(patch), (1...4096).contains(cell), (1...1 << 20).contains(patches),
              patches % (cell * cell) == 0, (4...1 << 16).contains(dims), dims % 4 == 0, base > 0, dtype != .int32 else {
            throw SolitonError.format("\(ImagePatches.op) of \(patches) patches of \(patch) pixels in cells of \(cell), "
                                      + "\(dims) rotary dims of base \(base)")
        }
    }

    /// The patches a picture is cut into: `rows` by `columns`, each a whole number of cells.
    struct Grid: Equatable {
        let rows: Int
        let columns: Int
        var count: Int { rows * columns }
    }

    /// The grid a picture is resized to: its proportions kept, each side a whole number of cells, rounded down, and
    /// at most `patches` patches; a picture too narrow for one cell takes one.
    func grid(width: Int, height: Int) throws -> Grid {
        try Picture.check(width: width, height: height)
        let side = patch * cell
        let factor = (Double(patches * patch * patch) / Double(height * width)).squareRoot()
        let h = Int((factor * Double(height) / Double(side)).rounded(.down))
        let w = Int((factor * Double(width) / Double(side)).rounded(.down))
        let longest = patches / (cell * cell)
        switch (h, w) {
        case (0, 0):
            throw SolitonError.invalid("a picture of \(width) x \(height) pixels does not make a cell of \(side) pixels")
        case (0, _): return Grid(rows: cell, columns: min(width / height, longest) * cell)
        case (_, 0): return Grid(rows: min(height / width, longest) * cell, columns: cell)
        default: return Grid(rows: h * cell, columns: w * cell)
        }
    }

    /// The step's outputs for a table of learned positions `width` wide: the patches, their position rows, the
    /// cosines, the sines and the mask.
    func outputs(width: Int) -> [(DType, [Int])] {
        [(dtype, [1, 3 * patch * patch, 1, patches]), (dtype, [1, width, 1, patches]), (dtype, [1, 1, dims, patches]),
         (dtype, [1, 1, dims, patches]), (dtype, [1, 1, 1, patches])]
    }

    /// The (column, row) of each patch, cell by cell: the cells row by row, and the patches of each row by row.
    func placed(_ grid: Grid) -> (columns: [Int], rows: [Int]) {
        var columns: [Int] = [], rows: [Int] = []
        columns.reserveCapacity(grid.count)
        rows.reserveCapacity(grid.count)
        for y in stride(from: 0, to: grid.rows, by: cell) {
            for x in stride(from: 0, to: grid.columns, by: cell) {
                for dy in 0..<cell {
                    for dx in 0..<cell {
                        columns.append(x + dx)
                        rows.append(y + dy)
                    }
                }
            }
        }
        return (columns, rows)
    }

    /// The pixels of each patch, row by row from -1 to 1, into (1, 3 · patch², 1, N), zeros after the real ones.
    func pixels(_ picture: Picture, _ grid: Grid, into out: Tensor) {
        let size = (width: grid.columns * patch, height: grid.rows * patch)
        let image = ImagePatches.resized(picture, width: size.width, height: size.height)
        let (columns, rows) = placed(grid)
        let first = zip(columns, rows).map { x, y in (y * patch * size.width + x * patch) * 3 }    // its first value
        let values = (0..<256).map { 2 * (Float($0) * Float(1.0 / 255) - 0.5) }
        fill(out, real: grid.count) { channel, row in
            let (line, along) = channel.quotientAndRemainder(dividingBy: 3 * patch)
            let offset = line * size.width * 3 + along
            image.withUnsafeBufferPointer { image in
                values.withUnsafeBufferPointer { values in
                    first.withUnsafeBufferPointer { first in
                        for i in 0..<first.count { row(i, values[Int(image[first[i] + offset])]) }
                    }
                }
            }
        }
    }

    /// What depends on the grid alone: the learned rows of each patch's column and row added (`table` holds the rows
    /// of the columns, then those of the rows), the rotary tables, and the mask.
    func positions(_ grid: Grid, table: EmbeddingTable, into out: [Tensor]) throws {
        let (columns, rows) = placed(grid), width = table.width, half = table.rows / 2
        guard max(grid.rows, grid.columns) <= half else {
            throw SolitonError.format("\(half) learned positions for a picture of \(grid.columns) x \(grid.rows) patches")
        }
        func learned(_ axis: Int, _ count: Int) throws -> [Float] {
            var values = [Float](repeating: 0, count: count * width)
            try values.withUnsafeMutableBufferPointer { values in
                for i in 0..<count {
                    try table.row(axis * half + i, groups: table.groups(covering: 0..<width),
                                  into: values.baseAddress! + i * width)
                }
            }
            return values
        }
        let byColumn = try learned(0, grid.columns), byRow = try learned(1, grid.rows)
        fill(out[0], real: grid.count) { channel, row in
            for i in 0..<columns.count {
                row(i, byColumn[columns[i] * width + channel] + byRow[rows[i] * width + channel])
            }
        }
        let quarter = dims / 4, n = patches, real = grid.count
        let powers = (0..<quarter).map { pow(base, -Double(2 * $0) / Double(dims / 2)) }
        for (tensor, function) in [(out[1], { (x: Double) in cos(x) }), (out[2], { (x: Double) in sin(x) })] {
            for d in 0..<dims {
                let at = d < dims / 2 ? columns : rows, power = powers[d % quarter]
                for i in 0..<n { HostOps.store(tensor, d * n + i, i < real ? Float(function(Double(at[i]) * power)) : 0) }
            }
        }
        for i in 0..<n { HostOps.store(out[3], i, i < real ? 0 : HostOps.masked) }
    }

    /// Fills (1, C, 1, N) channel by channel, on several threads: `body` gives a channel's first `real` values, and
    /// the rest are zeros.
    private func fill(_ out: Tensor, real: Int, _ body: (Int, (Int, Float) -> Void) -> Void) {
        let n = patches, channels = out.shape[1]
        if out.dtype == .float16 {
            let values = UnsafeSendable(out.halves().baseAddress!)
            withoutActuallyEscaping(body) { body in
                let body = UnsafeSendable(body)
                ImagePatches.concurrently(channels) { channel in
                    let row = values.value + channel * n
                    body.value(channel) { row[$0] = Float16($1) }
                    for i in real..<n { row[i] = 0 }
                }
            }
        } else {
            for channel in 0..<channels {
                body(channel) { HostOps.store(out, channel * n + $0, $1) }
                for i in real..<n { HostOps.store(out, channel * n + i, Float(0)) }
            }
        }
    }

    // The two-pass bicubic filter for 8-bit pictures, its weights in fixed point, each pass rounded and clipped to 8
    // bits: along the rows first and then the columns, each only where the size changes.

    /// Keys' cubic convolution kernel for a = -1/2.
    static func bicubic(_ x: Double) -> Double {
        let a = -0.5, x = abs(x)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        return x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0
    }

    /// The first source pixel of each of `target` pixels over `source` ones, and its weights.
    static func weights(_ source: Int, _ target: Int) -> [(first: Int, k: [Int32])] {
        let scale = Double(source) / Double(target), spread = max(scale, 1), support = 2 * spread
        return (0..<target).map { i in
            let center = (Double(i) + 0.5) * scale
            let first = max(Int(center - support + 0.5), 0), last = min(Int(center + support + 0.5), source)
            var k = (first..<last).map { bicubic((Double($0) - center + 0.5) * (1 / spread)) }
            let total = k.reduce(0, +)
            if total != 0 { k = k.map { $0 / total } }
            return (first, k.map { Int32($0 * Double(1 << bits) + ($0 >= 0 ? 0.5 : -0.5)) })
        }
    }

    @inline(__always)
    private static func rounded(_ total: Int32) -> UInt8 { UInt8(clamping: (total &+ 1 << (bits - 1)) >> bits) }

    /// The picture at `width` x `height`, its rows without gaps.
    static func resized(_ picture: Picture, width: Int, height: Int) -> [UInt8] {
        let line = width * 3
        var along = [UInt8](repeating: 0, count: picture.height * line)
        along.withUnsafeMutableBufferPointer { out in
            let out = UnsafeSendable(out.baseAddress!), source = UnsafeSendable(picture)
            let filter = width == picture.width ? [] : weights(picture.width, width)
            concurrently(picture.height) { y in
                let from = source.value.pixels + y * source.value.rowBytes, to = out.value + y * line
                if filter.isEmpty {
                    to.update(from: from, count: line)
                    return
                }
                for x in 0..<width {
                    var total = SIMD4<Int32>.zero
                    filter[x].k.withUnsafeBufferPointer { k in
                        var pixel = from + filter[x].first * 3
                        for w in k {
                            total &+= SIMD4(Int32(pixel[0]), Int32(pixel[1]), Int32(pixel[2]), 0) &* w
                            pixel += 3
                        }
                    }
                    for c in 0..<3 { to[x * 3 + c] = rounded(total[c]) }
                }
            }
        }
        if height == picture.height { return along }
        let filter = weights(picture.height, height)
        var out = [UInt8](repeating: 0, count: height * line)
        out.withUnsafeMutableBufferPointer { out in
            along.withUnsafeBufferPointer { along in
                let out = UnsafeSendable(out.baseAddress!), along = UnsafeSendable(along.baseAddress!)
                concurrently(height) { y in
                    withUnsafeTemporaryAllocation(of: Int32.self, capacity: line) { totals in
                        let totals = totals.baseAddress!, to = out.value + y * line
                        totals.initialize(repeating: 0, count: line)
                        for (j, w) in filter[y].k.enumerated() {
                            let from = along.value + (filter[y].first + j) * line
                            for i in 0..<line { totals[i] &+= Int32(from[i]) &* w }
                        }
                        for i in 0..<line { to[i] = rounded(totals[i]) }
                    }
                }
            }
        }
        return out
    }

    /// `body` for each index below `count`, in runs on several threads.
    static func concurrently(_ count: Int, _ body: @Sendable (Int) -> Void) {
        let runs = min(count, 32)
        DispatchQueue.concurrentPerform(iterations: runs) { r in
            for i in count * r / runs..<count * (r + 1) / runs { body(i) }
        }
    }
}

/// A value that threads working on separate parts of it share for the length of a call.
struct UnsafeSendable<T>: @unchecked Sendable {
    let value: T

    init(_ value: T) { self.value = value }
}

/// A bundle's picture encoder: its component of kind `encoder` whose programs begin with `host.image_patches`. A
/// picture goes through the host op and then the encoder's functions, on the units the component's compute policy asks
/// for, and comes out as one row a cell, which a prompt takes in place of its placeholder tokens' own
/// (`Session.prefill(_:rows:)`). The functions load at the first picture and stay loaded as long as the runtime. The
/// encoder has a lock of its own, so a picture may be encoded while a session runs. Of several programs, it runs the
/// one of the most patches.
public final class PictureEncoder: @unchecked Sendable {
    public let bundle: BundleManifest
    let patches: ImagePatches
    let table: EmbeddingTable
    let host: Step
    let calls: [Step]
    /// The rows of the encoder's output and their width.
    public let limit: Int
    public let width: Int
    private let loader: FunctionLoader
    private let lock = NSLock()
    private var sites: [CallSite] = []
    private var functions: [LoadedFunction] = []
    private var inputs: [Tensor] = []
    private var result: Tensor?
    /// The grid the kept position rows, rotary tables and mask are for: pictures of one size share them.
    private var grid: ImagePatches.Grid?

    /// Whether a component's step programs are a picture encoder's.
    static func encodes(_ component: JSON) -> Bool {
        component["kind"]?.string == "encoder" && (component["step_programs"]?.object ?? [:]).values.contains {
            $0.array?.first?["op"]?.string == ImagePatches.op
        }
    }

    init(bundle: BundleManifest, loader: FunctionLoader) throws {
        self.bundle = bundle
        self.loader = loader
        let programs = try bundle.programs.sorted { $0.key < $1.key }.compactMap { name, steps in
            try steps.first.flatMap { $0.op == ImagePatches.op ? (name, steps, try ImagePatches($0.attrs)) : nil }
        }
        guard let (name, steps, patches) = programs.max(by: { $0.2.patches < $1.2.patches }) else {
            throw SolitonError.format("component \(bundle.component) has no program that begins with \(ImagePatches.op)")
        }
        self.patches = patches
        let host = steps[0], calls = Array(steps.dropFirst())
        self.host = host
        self.calls = calls
        guard let path = host.table, let directory = bundle.tables[path], host.outputs.count == 5 else {
            throw SolitonError.format("\(name): \(ImagePatches.op) names no table of positions, or not five outputs")
        }
        table = try EmbeddingTable(directory: directory, rank: 3)
        guard table.axes == 2, table.rows / 2 >= patches.patches / patches.cell else {
            throw SolitonError.format("\(name): \(table.rows / table.axes) learned positions for each of \(table.axes) axes, "
                                      + "for up to \(patches.patches) patches")
        }
        guard calls.allSatisfy(\.isPredict), let last = calls.last, last.namedOutputs.count == 1,
              let ports = last.function.flatMap({ bundle.functions[$0]?.outputs }),
              let shape = ports.first(where: { $0.name == last.namedOutputs[0].port })?.shape, shape.count == 4,
              shape[0] == 1, shape[2] == 1, (1...1 << 20).contains(shape[1]),
              shape[3] == patches.patches / (patches.cell * patches.cell) else {
            throw SolitonError.format("\(name) does not end in a call that gives a row (1, D, 1, N) for each cell")
        }
        width = shape[1]
        limit = shape[3]
    }

    /// The rows a picture of `width` x `height` pixels gives.
    public func rows(width: Int, height: Int) throws -> Int {
        try patches.grid(width: width, height: height).count / (patches.cell * patches.cell)
    }

    /// Loads the encoder's functions, unless they are loaded.
    public func prepare() throws {
        lock.lock()
        defer { lock.unlock() }
        try load()
    }

    private func load() throws {
        guard sites.isEmpty else { return }
        let made = try zip(host.outputs, patches.outputs(width: table.width)).map { ($0, try Tensor($1.0, $1.1)) }
        var bindings = Dictionary(made, uniquingKeysWith: { $1 }), loaded: [LoadedFunction] = [], sites: [CallSite] = []
        for step in calls {
            guard let key = step.function, let spec = bundle.functions[key] else {
                throw SolitonError.format("a call of \(step.function ?? "no function"), which the component does not list")
            }
            let function = try loader.load(spec, bundle: bundle.url)
            var inputs: [String: Tensor] = [:], outputs: [String: Tensor] = [:]
            for p in step.namedInputs {
                guard let t = bindings[p.binding] else { throw SolitonError.format("\(key) reads \(p.binding), unbound") }
                inputs[p.port] = t
            }
            for p in step.namedOutputs {
                guard let (dtype, shape) = function.outputs[p.port] else {
                    throw SolitonError.format("\(key) has no output \(p.port)")
                }
                let tensor = try Tensor(dtype, shape)
                outputs[p.port] = tensor
                bindings[p.binding] = tensor
            }
            sites.append(try function.bind(inputs: inputs, outputs: outputs))
            loaded.append(function)
        }
        result = bindings[calls[calls.count - 1].namedOutputs[0].binding]
        inputs = made.map(\.1)
        grid = nil
        functions = loaded
        self.sites = sites
    }

    /// The rows of `picture`, one after another, into `rows`, which has room for them; returns their number.
    public func encode(_ picture: Picture, into rows: UnsafeMutableBufferPointer<Float>) throws -> Int {
        let grid = try patches.grid(width: picture.width, height: picture.height)
        let count = grid.count / (patches.cell * patches.cell)
        guard rows.count >= count * width else {
            throw SolitonError.invalid("room for \(rows.count / width) rows; the picture gives \(count)")
        }
        lock.lock()
        defer { lock.unlock() }
        try load()
        guard let result, result.shape == [1, width, 1, limit] else {
            throw SolitonError.runtime("the encoder's rows are \(self.result?.shape ?? []), not [1, \(width), 1, \(limit)]")
        }
        if grid != self.grid {
            self.grid = nil
            try patches.positions(grid, table: table, into: Array(inputs.dropFirst()))
            self.grid = grid
        }
        patches.pixels(picture, grid, into: inputs[0])
        for site in sites { try site.run(state: nil) }
        for d in 0..<width {
            for i in 0..<count { rows[i * width + d] = Float(result.float(at: d * limit + i)) }
        }
        return count
    }
}
