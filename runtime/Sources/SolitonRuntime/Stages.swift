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
    /// The rows a caller gives for a chunk's placeholder tokens, as a binding.
    public static let given = "<given rows>"

    /// The steps of a program that a run must make when only the bindings in `kept` outlive it, as indices into
    /// `steps`: those that write one, or draw from the sampler, and those that write what such a step reads. A prefill
    /// keeps the persistent bindings alone (and a speculative driver's hidden rows), so a call that only makes hidden
    /// rows for calls like it (the blocks after a stack's last KV cache of its own, which read earlier blocks' caches)
    /// is not made, nor its function loaded.
    public static func needed(_ steps: [Step], kept: Set<String>) -> [Int] {
        var live = kept.union([sampler]), made: [Int] = []
        for j in steps.indices.reversed() {
            let (reads, writes) = steps[j].footprint
            guard !writes.isDisjoint(with: live) else { continue }
            live.formUnion(reads)
            made.append(j)
        }
        return made.reversed()
    }

    /// How many of `steps`, from the first on, are calls that may run at once: without states, writing no persistent
    /// binding, and none reading or writing what another writes (the shards of an LM head, say).
    static func together(_ steps: some Sequence<Step>, persistent: Set<String>) -> Int {
        var written = persistent, count = 0
        for step in steps {
            let (reads, writes) = step.footprint
            guard step.isPredict, step.states.isEmpty, writes.isDisjoint(with: written),
                  reads.isDisjoint(with: written.subtracting(persistent)) else { break }
            written.formUnion(writes)
            count += 1
        }
        return count
    }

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
