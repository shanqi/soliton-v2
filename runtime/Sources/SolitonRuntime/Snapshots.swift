import Foundation

/// A copy, on the host, of the states a session keeps that its KV caches are not: the conv and recurrent states of
/// the DeltaNet layers (79.4 MB on the 27B, copied in about 2.5 ms [E:EXP-0057]). A speculative driver takes one while
/// the states hold exactly the tokens it emitted and puts it back before a step that replays rows (rollback (iii),
/// ADR-047). The KV caches need none: a step's mask reads only the columns before its position, and its stores
/// overwrite the columns from there, so the columns rejected rows wrote are never read.
public final class StateSnapshot {
    /// The session's position when it was taken.
    public internal(set) var position = 0
    /// Each state's values by binding, its tensors reused from one snapshot to the next.
    var values: [String: Tensor] = [:]
    /// The state groups the session held, by group: the states of a group it did not hold yet were zero.
    var groups: Set<Session.Group> = []
    /// The snapshot's states held on the host as tensors (states a function takes as inputs), by binding.
    var host: Set<String> = []

    public init() {}

    /// The bytes it holds.
    public var bytes: Int { values.values.reduce(0) { $0 + $1.byteCount } }

    /// This snapshot's tensor for `binding`, made or reused for `dtype` and `shape`.
    func tensor(_ binding: String, _ dtype: DType, _ shape: [Int]) throws -> Tensor {
        if let t = values[binding], t.dtype == dtype, t.shape == shape { return t }
        let t = try Tensor(dtype, shape)
        values[binding] = t
        return t
    }
}

extension Session {
    /// The session's states but its KV caches, at its position, copied into `snapshot` (its tensors reused): from the
    /// MLStates the session's functions made, from the values held on the host after their release, and from the
    /// host tensors of states a function takes as inputs.
    func snapshot(into snapshot: StateSnapshot) throws {
        let covered = snapshotBindings
        snapshot.groups = []
        snapshot.host = []
        snapshot.position = position
        for (group, held) in groups where !covered.isDisjoint(with: group.bindings) {
            switch held {
            case .live(let maker, let state):
                for (port, b) in zip(bundle.functions[maker]?.states ?? [], group.bindings) where covered.contains(b) {
                    try state.read(port.name, into: try snapshot.tensor(b, DType(manifest: port.dtype), port.shape))
                }
            case .host(_, let values):
                for (b, v) in values where covered.contains(b) {
                    try snapshot.tensor(b, v.dtype, v.shape).copy(from: v)
                }
            }
            snapshot.groups.insert(group)
        }
        for (b, t) in persistent where covered.contains(b) {
            try t.ensureHostAccess()
            try snapshot.tensor(b, t.dtype, t.shape).copy(from: t)
            snapshot.host.insert(b)
        }
    }

    /// The states `snapshot` holds put back, and the session's position with them: into the MLStates the session's
    /// functions hold now, or as host values the next function to use them writes into an MLState of its own; a group
    /// the session did not hold when the snapshot was taken is dropped, so that it starts from zero again, as it did.
    func restore(_ snapshot: StateSnapshot) throws {
        let covered = snapshotBindings
        for group in groups.keys where !covered.isDisjoint(with: group.bindings) && !snapshot.groups.contains(group) {
            groups[group] = nil
        }
        for group in snapshot.groups {
            switch groups[group] {
            case .live(let maker, let state)?:
                for (port, b) in zip(bundle.functions[maker]?.states ?? [], group.bindings) where covered.contains(b) {
                    guard let t = snapshot.values[b] else { throw SolitonError.runtime("the snapshot holds no \(b)") }
                    try state.write(port.name, from: t)
                }
            case .host(let maker, let values)?:
                var restored = values
                for b in group.bindings where covered.contains(b) {
                    guard let t = snapshot.values[b] else { throw SolitonError.runtime("the snapshot holds no \(b)") }
                    restored[b] = try Tensor(t.dtype, t.shape).copy(from: t)
                }
                groups[group] = .host(maker: maker, values: restored)
            case nil:
                var restored: [String: Tensor] = [:]
                for b in group.bindings where covered.contains(b) {
                    guard let t = snapshot.values[b] else { throw SolitonError.runtime("the snapshot holds no \(b)") }
                    restored[b] = try Tensor(t.dtype, t.shape).copy(from: t)
                }
                groups[group] = .host(maker: "snapshot", values: restored)
            }
        }
        for b in snapshot.host {
            guard let t = snapshot.values[b], let target = persistent[b] else { continue }
            try target.ensureHostAccess()
            try target.copy(from: t)
        }
        for (b, t) in persistent where covered.contains(b) && !snapshot.host.contains(b) {
            try t.ensureHostAccess()
            t.zero()
        }
        position = snapshot.position
    }
}

extension Tensor {
    /// `other`'s values copied in (the same dtype and shape); returns self.
    @discardableResult
    func copy(from other: Tensor) throws -> Tensor {
        guard other.dtype == dtype, other.shape == shape else {
            throw SolitonError.runtime("a copy of a \(other.dtype) \(other.shape) tensor into a \(dtype) \(shape) one")
        }
        guard other !== self else { return self }
        guard isContiguous && other.isContiguous else {
            try other.ensureHostAccess()
            for i in 0..<count { HostOps.store(self, i, other.float(at: i)) }
            return self
        }
        pointer.copyMemory(from: other.pointer, byteCount: byteCount)
        return self
    }
}
