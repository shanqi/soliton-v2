import CryptoKit
import Foundation

/// The bundle reader (12-bundle.md; 11-runtime.md's `Bundle`), as `soliton_runtime.bundle` reads a `.soliton`
/// directory: its manifest is refused when its format or version is not this reader's, when a step program holds an
/// op outside the vocabulary, a state has an unknown kind or a pipeline an unknown driver, when a state, step or
/// pipeline has a field the schema does not define for it, when the backend's minimum macOS is newer than this
/// one, or when a path it names leaves the bundle (an absolute path, a `..`, or a symbolic link on the way). The
/// content hash is computed as the bundle writer computes it, and refuses a bundle that holds a symbolic link or any
/// other kind of file but directories and regular files, which it could not cover.
public enum BundleSchema {
    public static let format = "soliton-bundle"
    public static let version = 1
    /// The fields schema v1 defines for each step op, state kind and pipeline.
    public static let stepFields: [String: Set<String>] = {
        var fields: [String: Set<String>] = [:]
        for op in ["host.kv_window", "host.row_mask", "host.conv_select", "host.decay_scale", "host.logits_merge",
                   "host.sample"] {
            fields[op] = ["op", "in", "out", "attrs"]
        }
        for op in ["host.embedding_lookup", ImagePatches.op, "host.cluster_sample"] {
            fields[op] = ["op", "table", "in", "out", "attrs"]
        }
        fields["predict"] = ["op", "function", "in", "out", "repeat", "states"]
        fields["host.rope_tables"] = ["op", "partial_dims", "in", "out", "attrs"]
        fields["host.make_mask"] = ["op", "kind", "in", "out", "attrs"]
        fields["host.kv_store"] = ["op", "pattern", "in", "out", "attrs"]
        return fields
    }()
    public static let stateFields: [String: Set<String>] = [
        "kv": ["kind", "layers", "shape_per_layer", "dtype", "buckets", "pattern", "names", "owner"],
        "conv": ["kind", "layers", "shape_per_layer", "dtype", "update", "names"],
        "recurrent": ["kind", "layers", "shape_per_layer", "dtype", "update", "decay", "scale", "names"],
    ]
    public static let pipelineFields: Set<String> = ["name", "driver", "components", "host"]
    public static let hostFields: Set<String> = ["embedding", "rope"]
    public static let ropeFields: Set<String> = ["partial_dims", "theta"]
    /// ABI 1's `autoregressive`, and ABI 2's `speculative`, whose pipeline names a target component and its drafter.
    public static let drivers: Set<String> = ["autoregressive", "speculative"]
    static let unhashed = ["reports/verification.json"]

    /// Why this reader refuses a manifest, as messages (none when it reads it); `osVersion` is the running macOS.
    public static func refusals(_ manifest: JSON, osVersion: String) -> [String] {
        var out: [String] = []
        guard manifest["format"]?.string == format, manifest["format_version"]?.int == version else {
            return ["format \(python(manifest["format"])) \(python(manifest["format_version"])), not \(format) \(version)"]
        }
        if let needed = manifest["backend"]?["min_os"]?["macOS"]?.string, !needed.isEmpty, !osVersion.isEmpty,
           versionTuple(osVersion).lexicographicallyPrecedes(versionTuple(needed)) {
            out.append("the bundle needs macOS \(needed); this is \(osVersion)")
        }
        for c in manifest["components"]?.array ?? [] {
            let name = python(c["name"])
            for s in c["states"]?.array ?? [] {
                let kind = s["kind"]?.string ?? ""
                if let fields = stateFields[kind] {
                    if let extra = unknown(s, fields) {
                        out.append("component \(name): a \(kind) state has unknown fields \(extra)")
                    }
                } else {
                    out.append("component \(name): unknown state kind \(python(s["kind"]))")
                }
            }
            for (program, steps) in (c["step_programs"]?.object ?? [:]).sorted(by: { $0.key < $1.key }) {
                for step in steps.array ?? [] {
                    let op = step["op"]?.string ?? ""
                    if let fields = stepFields[op] {
                        if let extra = unknown(step, fields) {
                            out.append("component \(name): step program \(program) has a \(op) step with unknown "
                                       + "fields \(extra)")
                        }
                    } else {
                        out.append("component \(name): step program \(program) has unknown op \(python(step["op"]))")
                    }
                }
            }
        }
        for p in manifest["pipelines"]?.array ?? [] {
            let name = python(p["name"])
            if !drivers.contains(p["driver"]?.string ?? "") {
                out.append("pipeline \(name): unknown driver \(python(p["driver"]))")
            }
            let host = p["host"] ?? .object([:])
            for (place, value, fields) in [("", p, pipelineFields), (" host", host, hostFields),
                                           (" host rope", host["rope"] ?? .object([:]), ropeFields)] {
                if let extra = unknown(value, fields) {
                    out.append("pipeline \(name)\(place): unknown fields \(extra)")
                }
            }
        }
        return out
    }

    /// The fields of `value` outside `known`, sorted and joined, or nil.
    static func unknown(_ value: JSON, _ known: Set<String>) -> String? {
        let extra = (value.object ?? [:]).keys.filter { !known.contains($0) }.sorted()
        return extra.isEmpty ? nil : extra.joined(separator: ", ")
    }

    /// A value as Python's f-strings print it: a string bare, a missing value `None`.
    static func python(_ value: JSON?) -> String {
        switch value {
        case nil, .null?: "None"
        case .string(let s)?: s
        case .number(let t)?: t
        case .bool(let b)?: b ? "True" : "False"
        case let other?: other.pythonDumps()
        }
    }

    static func versionTuple(_ text: String) -> [Int] {
        var parts: [Int] = []
        var digits = ""
        for c in text + " " {
            if c.isASCII && c.isNumber {
                digits.append(c)
            } else if !digits.isEmpty {
                parts.append(Int(digits) ?? 0)
                digits = ""
            }
        }
        return parts.isEmpty ? [0] : parts
    }

    /// The running macOS as Python's `platform.mac_ver()` prints it.
    public static var runningOS: String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion)" + (v.patchVersion > 0 ? ".\(v.patchVersion)" : "")
    }

    /// The bundle's content hash, as the bundle writer computes it: every file but `reports/bench/`,
    /// `reports/verification.json` and Finder's `.DS_Store`, each relative path and digest in path order, the
    /// manifest's digest that of its JSON with the hash blanked.
    public static func contentHash(_ root: URL) throws -> String {
        var files: [([String], URL)] = []
        try walk(root, [], root: root.path, into: &files)
        files.sort { $0.0.lexicographicallyPrecedes($1.0) { a, b in
            a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars) { $0.value < $1.value }
        } }
        var lines = ""
        for (parts, url) in files {
            let rel = parts.joined(separator: "/")
            if unhashed.contains(rel) || rel.hasPrefix("reports/bench/") { continue }
            let digest: String
            if rel == "manifest.json" {
                guard case .object(var fields) = try JSON.parse(Array(try Data(contentsOf: url))) else {
                    throw SolitonError.format("\(url.path): the manifest is not a JSON object")
                }
                fields["content_hash"] = .string("")
                digest = hex(SHA256.hash(data: Data(JSON.object(fields).pythonDumps().utf8)))
            } else {
                digest = try fileDigest(url)
            }
            lines += "\(rel)\t\(digest)\n"
        }
        return "sha256:" + hex(SHA256.hash(data: Data(lines.utf8)))
    }

    /// Every file under `dir`, without Finder's `.DS_Store`. A symbolic link, to a file or a directory, and anything
    /// else that is neither a directory nor a regular file is refused, as the bundle writer's hash refuses it: a hash
    /// of the bundle's files would not cover what a reader finds there. `root` names the bundle in the message.
    static func walk(_ dir: URL, _ rel: [String], root: String, into files: inout [([String], URL)]) throws {
        let fm = FileManager.default
        for name in try fm.contentsOfDirectory(atPath: dir.path) {
            let url = dir.appendingPathComponent(name)
            let here = (rel + [name]).joined(separator: "/")
            // attributesOfItem describes a link itself, never what it points to
            let type = try fm.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType
            if type == .typeSymbolicLink {
                throw SolitonError.format("\(root): \(here) is a symbolic link; a bundle holds only directories and "
                                          + "regular files")
            } else if type == .typeDirectory {
                try walk(url, rel + [name], root: root, into: &files)
            } else if type != .typeRegular {
                throw SolitonError.format("\(root): \(here) is neither a directory nor a regular file")
            } else if name != ".DS_Store" {
                files.append((rel + [name], url))
            }
        }
    }

    /// The path `rel` of the bundle at `root`, as the manifest names it for `what`: refused unless it stays inside
    /// the bundle (a relative path without `..`, no part of it a symbolic link), as `soliton_runtime.bundle.inside`
    /// refuses it.
    public static func inside(_ root: URL, _ rel: String?, what: String) throws -> URL {
        guard let rel, !rel.isEmpty else {
            throw SolitonError.format("\(root.path): \(what) names no path")
        }
        let parts = rel.split(separator: "/", omittingEmptySubsequences: true).map(String.init).filter { $0 != "." }
        if rel.hasPrefix("/") || parts.contains("..") || rel.unicodeScalars.contains(where: { $0.value == 0 }) {
            throw SolitonError.format("\(root.path): \(what) names \(rel), which leaves the bundle")
        }
        let fm = FileManager.default
        var url = root
        var walked: [String] = []
        for part in parts {
            url = url.appendingPathComponent(part)
            walked.append(part)
            if let type = try? fm.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType,
               type == .typeSymbolicLink {
                throw SolitonError.format("\(root.path): \(what) names \(rel), which passes the symbolic link "
                                          + walked.joined(separator: "/"))
            }
        }
        return url      // no `..` and no link on the way: under the bundle, wherever the bundle itself resolves to
    }

    /// Every path a manifest names, as (what names it, the path): each function's package, each table its lookups
    /// name, each pipeline's host embedding and the fidelity's encodings.
    static func namedPaths(_ manifest: JSON) -> [(String, String?)] {
        var out: [(String, String?)] = []
        if let encodings = manifest["fidelity"]?["encodings"] {
            out.append(("the fidelity's encodings", encodings.string))
        }
        for c in manifest["components"]?.array ?? [] {
            for f in c["functions"]?.array ?? [] {
                out.append(("component \(python(c["name"])): function \(python(f["name"]))", f["package"]?.string))
            }
            var tables: [JSON] = []
            for (_, steps) in (c["step_programs"]?.object ?? [:]).sorted(by: { $0.key < $1.key }) {
                for table in (steps.array ?? []).compactMap({ $0["table"] }) where !tables.contains(table) {
                    tables.append(table)
                }
            }
            out += tables.map { ("component \(python(c["name"])): a lookup", $0.string) }
        }
        for p in manifest["pipelines"]?.array ?? [] {
            if let embedding = p["host"]?["embedding"] {
                out.append(("pipeline \(python(p["name"]))", embedding.string))
            }
        }
        return out
    }

    /// A file's SHA-256, read 16 MB at a time. Each chunk is read and hashed inside an autorelease pool of its own:
    /// a caller through the C ABI (Python's ctypes) has no pool that drains during the call, so without one every
    /// chunk stayed alive until the call returned, and verifying a 15 GB bundle held 15 GB of memory.
    static func fileDigest(_ url: URL) throws -> String {
        guard let handle = FileHandle(forReadingAtPath: url.path) else {
            throw SolitonError.io("\(url.path): cannot be read")
        }
        defer { try? handle.close() }
        var hasher = SHA256()
        var done = false
        while !done {
            try autoreleasepool {
                if let chunk = try handle.read(upToCount: 1 << 24), !chunk.isEmpty {
                    hasher.update(data: chunk)
                } else {
                    done = true
                }
            }
        }
        return hex(hasher.finalize())
    }

    static func hex<D: Sequence>(_ digest: D) -> String where D.Element == UInt8 {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}

/// One tensor a function takes, returns or keeps as a state.
public struct TensorPort: Sendable, Equatable {
    public let name: String
    public let shape: [Int]
    public let dtype: String
}

/// A function of a component, by its key `<package stem>.<function>` (`sb00.decode_t8192`).
public struct FunctionSpec: Sendable {
    public enum Load: String, Sendable { case eager, onDemand = "on_demand" }

    public let key: String
    /// The package's path in the bundle (`components/text/sb00.mlpackage`); its compiled form is beside it.
    public let package: String
    public let name: String
    public let displayName: String?
    public let load: Load
    public let inputs: [TensorPort]
    public let outputs: [TensorPort]
    public let states: [TensorPort]
    public let plannedResidency: [String: Double]
    /// Its component's compute policy: `ne`, `gpu` or `cpu`.
    public var computePolicy = "ne"

    /// The compiled model's path in the bundle, beside the package (`components/text/compiled/sb00.mlmodelc`).
    public var compiled: String {
        var parts = package.split(separator: "/", omittingEmptySubsequences: true).map(String.init)
        let stem = URL(fileURLWithPath: parts.popLast() ?? "").deletingPathExtension().lastPathComponent
        return (parts + ["compiled", stem + ".mlmodelc"]).joined(separator: "/")
    }

    /// The package's compiled model, at the stable path the specialization cache is keyed by.
    public func compiledURL(in bundle: URL) -> URL {
        let package = bundle.appendingPathComponent(self.package)
        return package.deletingLastPathComponent().appendingPathComponent("compiled")
            .appendingPathComponent(package.deletingPathExtension().lastPathComponent + ".mlmodelc")
    }
}

/// One step of a step program: a `predict` call or a host op, with its bindings.
public struct Step: Sendable {
    public struct Port: Sendable, Equatable {
        public let port: String
        public let binding: String
    }

    public let index: Int
    public let op: String
    /// A `predict` step's function key and bindings by port.
    public let function: String?
    public let namedInputs: [Port]
    public let namedOutputs: [Port]
    /// A host step's bindings, in order; `names` is false for a step without `out` (a KV store may name none).
    public let inputs: [String]
    public let outputs: [String]
    public let namesOutputs: Bool
    /// The states a `predict` step's function keeps in its package's MLState, by binding.
    public let states: [String]
    public let attrs: [String: JSON]
    /// The table an embedding lookup reads, by its path in the bundle; nil for the pipeline's embedding. A lookup that
    /// scales its rows or takes some of their columns names its table, so that a reader that knows neither refuses it.
    public var table: String?
    public let pattern: String?
    public let repeatCount: Int

    public var isPredict: Bool { op == "predict" }

    /// The bindings the step reads and those it writes, as the prototype's `_footprint` has them.
    public var footprint: (reads: Set<String>, writes: Set<String>) {
        if isPredict {
            let states = Set(states)
            return (Set(namedInputs.map(\.binding)).union(states), Set(namedOutputs.map(\.binding)).union(states))
        }
        var reads = Set(inputs), writes = Set(outputs)
        writes.formUnion(stored)                       // written in place, named as its outputs or not
        if op == "host.sample" {
            reads.insert(Stages.sampler)
            writes.insert(Stages.sampler)
        }
        if !placeholders.isEmpty { reads.insert(Stages.given) }
        return (reads, writes)
    }

    /// The KV caches a `host.kv_store` step writes: its first input, or as many as its `caches`.
    var stored: [String] { op == "host.kv_store" ? Array(inputs.prefix(max(1, attrs["caches"]?.int ?? 1))) : [] }

    /// The tokens whose rows a lookup takes from the caller.
    var placeholders: Set<Int> {
        guard op == "host.embedding_lookup", let listed = attrs["placeholders"]?.array else { return [] }
        return Set(listed.filter { $0["reads"] == nil }.compactMap { $0["token"]?.int })
    }
}

/// A state declaration: its kind, the layers it holds, its shape per layer (`nil` for the KV capacity `T`).
public struct StateSpec: Sendable {
    public let kind: String
    public let layers: [Int]
    public let shapePerLayer: [Int?]
    public let dtype: String
    public let names: [String]
    public let buckets: [Int]
    public let pattern: String?
    /// The component that holds these KV caches and writes them, when another one does: this component's programs only
    /// read them, in the buffers of a session of the owner's (`Session.lender`).
    public var owner: String?

    /// The bindings of this declaration's states (`kv_k[3]`), in declaration order.
    public var bindings: [String] { names.flatMap { name in layers.map { "\(name)[\($0)]" } } }

    public func shape(capacity: Int?) -> [Int] { shapePerLayer.map { $0 ?? (capacity ?? 0) } }
}

/// A bundle on disk: its manifest read and checked, the component to run parsed.
public struct BundleManifest: Sendable {
    public let url: URL
    public let manifest: JSON
    public let component: String
    /// The component's kind (`decoder`, `draft` for a drafter, ADR-045, or `encoder` for a picture encoder).
    public let kind: String
    /// The drafter component a `speculative` pipeline names after this one (ADR-042), if any.
    public let drafter: String?
    public let states: [StateSpec]
    public let functions: [String: FunctionSpec]
    public let programs: [String: [Step]]
    /// The embedding table's directory, from the pipeline that runs the component; the bundle's own for an encoder,
    /// which no pipeline runs and which reads no token.
    public let embedding: URL
    /// The directories of the tables the component's lookups name, by the path they name.
    public let tables: [String: URL]
    public let eosTokenIDs: [Int]

    /// Reads the bundle at `url` for `component`; every path the manifest names must stay inside the bundle. With
    /// `checkHash`, every file is re-hashed against the manifest's content hash, and a bundle that holds a symbolic
    /// link is refused.
    public init(url: URL, component: String = "text", checkHash: Bool = false,
                osVersion: String = BundleSchema.runningOS) throws {
        self.url = url
        self.component = component
        let manifestURL = url.appendingPathComponent("manifest.json")
        let data: Data
        do {
            data = try Data(contentsOf: manifestURL)
        } catch {
            throw SolitonError.io("\(url.path): no readable manifest (\(error.localizedDescription))")
        }
        do {
            manifest = try JSON.parse(Array(data))
        } catch let e as SolitonError {
            throw SolitonError.format("\(url.path): no readable manifest (\(e.message))")
        }
        let problems = BundleSchema.refusals(manifest, osVersion: osVersion)
        if !problems.isEmpty {
            let unsupportedOS = problems.contains { $0.hasPrefix("the bundle needs macOS") }
            throw SolitonError(problems.count == 1 && unsupportedOS ? .unsupportedOS : .format,
                               "\(url.path): " + problems.joined(separator: "; "))
        }
        for (what, rel) in BundleSchema.namedPaths(manifest) {
            _ = try BundleSchema.inside(url, rel, what: what)
        }
        if checkHash {
            let hash = try BundleSchema.contentHash(url)
            guard hash == manifest["content_hash"]?.string else {
                throw SolitonError.format("\(url.path): its files do not match its content hash")
            }
        }
        guard let c = (manifest["components"]?.array ?? []).first(where: { $0["name"]?.string == component }) else {
            throw SolitonError.format("\(url.path): no component \(component)")
        }
        let parse = Parse(bundle: url.path, component: component)
        kind = c["kind"]?.string ?? "decoder"
        drafter = (manifest["pipelines"]?.array ?? []).first { p in
            p["driver"]?.string == "speculative" && p["components"]?.array?.first?.string == component
        }?["components"]?.array?.dropFirst().first?.string
        states = try (c["states"]?.array ?? []).map(parse.state)
        var functions: [String: FunctionSpec] = [:]
        let policy = c["compute_policy"]?.string ?? "ne"
        guard ["ne", "gpu", "cpu"].contains(policy) else {
            throw SolitonError.format("\(url.path): component \(component) has the compute policy \(policy)")
        }
        for f in c["functions"]?.array ?? [] {
            var spec = try parse.function(f)
            spec.computePolicy = policy
            _ = try BundleSchema.inside(url, spec.compiled, what: "component \(component): function \(spec.name)")
            functions[spec.key] = spec
        }
        self.functions = functions
        var programs: [String: [Step]] = [:]
        for (name, steps) in c["step_programs"]?.object ?? [:] {
            programs[name] = try (steps.array ?? []).enumerated().map { try parse.step($1, index: $0, program: name) }
        }
        self.programs = programs
        var tables: [String: URL] = [:]
        for table in programs.values.joined().compactMap(\.table) where tables[table] == nil {
            tables[table] = try BundleSchema.inside(url, table, what: "component \(component): a lookup")
        }
        self.tables = tables
        eosTokenIDs = (manifest["eos_token_ids"]?.array ?? []).compactMap(\.int)
        if kind == "encoder" {
            embedding = url
            let problems = unsupported()
            guard problems.isEmpty else {
                throw SolitonError.format("the runtime cannot run \(url.path): " + problems.joined(separator: "; "))
            }
            return
        }
        guard let pipeline = (manifest["pipelines"]?.array ?? []).first(where: { p in
            (p["components"]?.array ?? []).contains { $0.string == component }
        }), let embedding = pipeline["host"]?["embedding"]?.string else {
            throw SolitonError.format("\(url.path): no pipeline with a host embedding runs component \(component)")
        }
        self.embedding = try BundleSchema.inside(url, embedding, what: "pipeline \(BundleSchema.python(pipeline["name"]))")
        let problemsHere = unsupported()
        if !problemsHere.isEmpty {
            throw SolitonError.format("the runtime cannot run \(url.path): " + problemsHere.joined(separator: "; "))
        }
    }

    /// A manifest's parts given directly, unchecked (the step executor's tests).
    init(url: URL, component: String, states: [StateSpec], functions: [String: FunctionSpec], programs: [String: [Step]],
         kind: String = "decoder", drafter: String? = nil) {
        self.url = url
        self.component = component
        self.kind = kind
        self.drafter = drafter
        manifest = .object([:])
        self.states = states
        self.functions = functions
        self.programs = programs
        embedding = url
        tables = [:]
        eosTokenIDs = []
    }

    /// The persistent bindings: every state of every declaration (`kv_k[3]`, `conv[0]`), which carry from chunk to
    /// chunk and from step to step.
    public var persistent: Set<String> { Set(states.flatMap(\.bindings)) }

    /// The persistent bindings that another component holds.
    var borrowed: Set<String> { Set(states.filter { $0.owner != nil }.flatMap(\.bindings)) }

    /// What the component asks that this runtime does not do, though the reader accepts it (as the prototype).
    func unsupported() -> [String] {
        var out = Set<String>()
        for s in states {
            if s.kind == "kv" && s.pattern != "readonly_io" { out.insert("KV pattern \(s.pattern ?? "None")") }
        }
        let component = (manifest["components"]?.array ?? []).first { $0["name"]?.string == self.component }
        for s in component?["states"]?.array ?? [] where s["kind"]?.string == "recurrent" {
            // two_part (ADR-052) is the device's alone: its low halves are ordinary recurrent bindings
            if !["plain", "two_part"].contains(s["decay"]?.string ?? "") {
                out.insert("\(BundleSchema.python(s["decay"])) decay")
            }
        }
        let raw = component?["step_programs"]?.object ?? [:], borrowed = borrowed
        for (name, steps) in programs {
            for step in steps {
                if !step.footprint.writes.isDisjoint(with: borrowed) {
                    out.insert("steps that write another component's states")
                }
                if step.isPredict {
                    if step.repeatCount != 1 { out.insert("predict steps with repeat") }
                    if step.function.flatMap({ functions[$0] }) == nil {
                        out.insert("predict steps of functions the component does not list (\(step.function ?? "None"))")
                    }
                    continue
                }
                if !(kind == "encoder" ? [ImagePatches.op] : HostOps.names).contains(step.op) {
                    out.insert("host op \(step.op)")
                }
                let source = raw[name]?.array?[step.index]
                if source?["in"]?.object != nil || source?["out"]?.object != nil {
                    out.insert("named host-step bindings")
                }
                if step.op == "host.kv_store" && step.pattern != "readonly_io" {
                    out.insert("\(step.op) pattern \(step.pattern ?? "None")")
                }
                if step.op == "host.make_mask" && !HostOps.masks(step.attrs) {
                    out.insert("\(step.op) pattern \(BundleSchema.python(step.attrs["pattern"]))")
                }
                if step.op == "host.kv_store" && !(step.outputs.isEmpty || step.outputs == step.stored) {
                    out.insert("host.kv_store results bound to another name than their cache")
                }
            }
        }
        return out.sorted()
    }
}

/// Manifest fields to typed values, refusing what the runtime cannot read.
private struct Parse {
    let bundle: String
    let component: String

    func fail(_ what: String) -> SolitonError { .format("\(bundle): component \(component): \(what)") }

    func ints(_ value: JSON?, _ what: String) throws -> [Int] {
        guard let items = value?.array else { throw fail("\(what) is not a list") }
        return try items.map { item in
            guard let n = item.int else { throw fail("\(what) holds \(item.pythonDumps()), not an integer") }
            return n
        }
    }

    func port(_ value: JSON, _ what: String) throws -> TensorPort {
        guard let name = value["name"]?.string else { throw fail("\(what) has no name") }
        return TensorPort(name: name, shape: try ints(value["shape"], "\(what) \(name)'s shape"),
                          dtype: value["dtype"]?.string ?? "fp16")
    }

    func state(_ s: JSON) throws -> StateSpec {
        let kind = s["kind"]?.string ?? ""
        guard let names = s["names"]?.array?.compactMap(\.string), !names.isEmpty else {
            throw fail("a \(kind) state names no bindings")
        }
        let shape: [Int?] = try (s["shape_per_layer"]?.array ?? []).map { d in
            if d.string == "T" { return nil }
            guard let n = d.int else { throw fail("a \(kind) state's shape holds \(d.pythonDumps())") }
            return n
        }
        return StateSpec(kind: kind, layers: try ints(s["layers"], "a \(kind) state's layers"), shapePerLayer: shape,
                         dtype: s["dtype"]?.string ?? "fp16", names: names,
                         buckets: s["buckets"] == nil ? [] : try ints(s["buckets"], "a \(kind) state's buckets"),
                         pattern: s["pattern"]?.string, owner: s["owner"]?.string)
    }

    func function(_ f: JSON) throws -> FunctionSpec {
        guard let package = f["package"]?.string, let name = f["name"]?.string else {
            throw fail("a function without a package or a name")
        }
        let stem = URL(fileURLWithPath: package).deletingPathExtension().lastPathComponent
        let key = "\(stem).\(name)"
        guard let load = FunctionSpec.Load(rawValue: f["load"]?.string ?? "eager") else {
            throw fail("\(key) loads \(BundleSchema.python(f["load"])), neither eager nor on_demand")
        }
        var residency: [String: Double] = [:]
        for (unit, share) in f["planned_residency"]?.object ?? [:] { residency[unit] = share.double ?? 0 }
        return FunctionSpec(key: key, package: package, name: name, displayName: f["display_name"]?.string, load: load,
                            inputs: try (f["inputs"]?.array ?? []).map { try port($0, "\(key)'s input") },
                            outputs: try (f["outputs"]?.array ?? []).map { try port($0, "\(key)'s output") },
                            states: try (f["states"]?.array ?? []).map { try port($0, "\(key)'s state") },
                            plannedResidency: residency)
    }

    func bindings(_ value: JSON?) -> [String] {
        switch value {
        case .string(let s)?: [s]
        case .array(let items)?: items.compactMap(\.string)
        default: []
        }
    }

    func named(_ value: JSON?, _ what: String) throws -> [Step.Port] {
        guard let fields = value?.object else { throw fail("\(what) is not a mapping of ports to bindings") }
        return try fields.keys.sorted().map { port in
            guard let binding = fields[port]?.string else { throw fail("\(what) binds port \(port) to no name") }
            return Step.Port(port: port, binding: binding)
        }
    }

    func step(_ s: JSON, index: Int, program: String) throws -> Step {
        let op = s["op"]?.string ?? ""
        let what = "step \(index) of \(program) (\(op))"
        let predict = op == "predict"
        return Step(index: index, op: op, function: s["function"]?.string,
                    namedInputs: predict ? try named(s["in"], "\(what)'s in") : [],
                    namedOutputs: predict ? try named(s["out"], "\(what)'s out") : [],
                    inputs: predict ? [] : bindings(s["in"]), outputs: predict ? [] : bindings(s["out"]),
                    namesOutputs: s["out"] != nil, states: bindings(s["states"]),
                    attrs: s["attrs"]?.object ?? [:], table: s["table"]?.string, pattern: s["pattern"]?.string,
                    repeatCount: s["repeat"]?.int ?? 1)
    }
}
