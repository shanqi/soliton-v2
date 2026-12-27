/// A step program's steps in stages (ADR-038), as the prototype's `stages`: each stage can run over all of a prompt's
/// chunks before the next stage runs. First come the host steps that need no call, then each `predict` step with the
/// later host steps that depend on it but on no later call.
/// - A step depends on an earlier one that writes a binding it reads or writes, or reads one it writes. Each step goes
///   in the earliest stage after every step it depends on, and a stage keeps the program's order, so each chunk's
///   steps see the bindings they would see in order.
/// - A persistent binding (a KV cache or a state) carries from chunk to chunk, as does the sampler. If the program
///   writes one that steps in two stages touch, a chunk's later stage would run after the next chunk's earlier one;
///   the program is then a single stage, run chunk by chunk.
/// - A KV cache that only KV stores write is the exception, as a call reads its columns before the chunk's position
///   alone (its mask hides the rest), which neither the chunk's own store nor a later chunk's writes. Its store goes
///   with the call that makes its columns, or the first that reads the cache, and a stage after that may read it too,
///   by when every chunk's columns are there; one before may not. A window of it (`host.kv_window`) is read with the
///   first call that takes it, not ahead of every call.
public enum Stages {
    /// The session's sampler, as a binding: each `host.sample` draw changes its state.
    public static let sampler = "<sampler>"

    /// The stages of `steps`, as lists of their indices into `steps`.
    public static func of(_ steps: [Step], persistent: Set<String>) -> [[Int]] {
        let footprints = steps.map(\.footprint)
        let caches = persistent.filter { b in
            let writers = zip(steps, footprints).filter { $0.1.writes.contains(b) }
            return !writers.isEmpty && writers.allSatisfy { $0.0.op == "host.kv_store" }
        }
        var stage: [Int] = [], calls = 0
        for (j, (reads, writes)) in footprints.enumerated() {
            if steps[j].isPredict {
                calls += 1                                  // after every earlier stage
                stage.append(calls)
                continue
            }
            var latest = 0, first: Int?
            for i in 0..<j {
                let (r, w) = footprints[i]
                if !w.isDisjoint(with: reads.union(writes)) || !r.isDisjoint(with: writes.subtracting(caches)) {
                    latest = max(latest, stage[i])
                }
                if !r.isDisjoint(with: writes.intersection(caches)) { first = min(first ?? stage[i], stage[i]) }
            }
            stage.append(max(latest, first ?? 0))
        }
        for (j, (reads, made)) in footprints.enumerated() where steps[j].op == "host.kv_window" {
            var allowed: Int?                               // as late as the later steps it must run before allow
            for i in j + 1..<steps.count {
                let (r, w) = footprints[i]
                if !made.isDisjoint(with: r.union(w)) || !w.isDisjoint(with: reads.subtracting(caches)) {
                    allowed = min(allowed ?? stage[i], stage[i])
                }
            }
            stage[j] = allowed ?? stage[j]
        }
        for binding in persistent.union([sampler]) {
            let touched = Set(zip(stage, footprints).filter { $0.1.reads.contains(binding) || $0.1.writes.contains(binding) }
                .map(\.0))
            let stored = Set(zip(stage, footprints).filter { $0.1.writes.contains(binding) }.map(\.0))
            if touched.count > 1 && !stored.isEmpty && !(caches.contains(binding) && stored == [touched.min()!]) {
                return [Array(steps.indices)]
            }
        }
        return (0...calls).map { n in steps.indices.filter { stage[$0] == n } }.filter { !$0.isEmpty }
    }
}
