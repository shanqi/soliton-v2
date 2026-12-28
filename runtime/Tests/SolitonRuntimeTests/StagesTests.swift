@testable import SolitonRuntime
import Testing

/// A host step that needs no call runs first, and a KV store with the call that makes its columns, or with the first
/// that reads the cache it writes. A later stage may read the cache too, and a window of it is read with the first call
/// that takes it; a cache read in a stage before its store's (whether or not the store names it as its output), a state
/// group that two calls bind, or draws from the sampler in two stages leave the program a single stage, and draws in
/// one stage keep their order (the prototype's test of `stages`).
@Test func stagesKeepTheOrderEachChunkSees() {
    func host(_ op: String, _ inputs: [String], _ outputs: [String]?) -> Step {
        step(0, op: op, inputs: inputs, outputs: outputs)
    }
    func call(_ function: String, _ inputs: [(String, String)], _ outputs: [(String, String)],
              states: [String] = []) -> Step {
        step(0, op: "predict", function: function, named: inputs, out: outputs, states: states)
    }
    var program = [host("host.embedding_lookup", ["tokens"], ["h"]),
                   call("a.f", [("x", "h"), ("k", "kv[0]")], [("y", "h1"), ("n", "new0")], states: ["s[0]"]),
                   host("host.make_mask", ["position"], ["mask"]),
                   call("b.f", [("x", "h1"), ("m", "mask"), ("k", "kv[1]")], [("y", "h2"), ("n", "new1")]),
                   host("host.kv_store", ["kv[0]", "new0", "position"], ["kv[0]"]),
                   host("host.kv_store", ["kv[1]", "new1", "position"], ["kv[1]"])]
    func order() -> [[Int]] { Stages.of(program, persistent: ["kv[0]", "kv[1]", "s[0]"]) }

    #expect(order() == [[0, 2], [1, 4], [3, 5]])
    var two = program                                        // one store of two caches: both KV caches, written with b
    two[3] = call("b.f", [("x", "h1"), ("m", "mask"), ("k", "kv[1]"), ("k2", "kv[2]")], [("y", "h2"), ("n", "new1")])
    two[5] = step(0, op: "host.kv_store", inputs: ["kv[1]", "kv[2]", "new1", "position"], outputs: ["kv[1]", "kv[2]"],
                  attrs: ["caches": .number("2")])
    #expect(two[5].footprint.writes == ["kv[1]", "kv[2]"])
    #expect(Stages.of(two, persistent: ["kv[0]", "kv[1]", "kv[2]", "s[0]"]) == [[0, 2], [1, 4], [3, 5]])
    let b = program[3]
    program[3] = call("b.f", [("x", "h1"), ("m", "mask"), ("k", "kv[1]"), ("k0", "kv[0]")],
                      [("y", "h2"), ("n", "new1")])         // b reads the cache stored in a's stage
    #expect(order() == [[0, 2], [1, 4], [3, 5]])
    program[4] = host("host.kv_store", ["kv[0]", "new1", "position"], ["kv[0]"])
    #expect(order() == [Array(0..<6)])                      // b makes the columns: a's next chunk would miss them
    program[4] = host("host.kv_store", ["kv[0]", "new1", "position"], nil)    // in place all the same
    #expect(order() == [Array(0..<6)])
    program[3] = b
    program[4] = host("host.kv_store", ["kv[0]", "new0", "position"], ["kv[0]"])
    let (a, mask) = (program[1], program[2])
    program[2] = host("host.kv_window", ["kv[0]", "position"], ["mask"])      // b reads a window of a's cache
    #expect(order() == [[0], [1, 4], [2, 3, 5]])
    program[1] = program[2]                                                   // and a too: the window goes with a
    program[2] = call("a.f", [("x", "h"), ("k", "mask")], [("y", "h1"), ("n", "new0")], states: ["s[0]"])
    #expect(order() == [[0], [1, 2, 4], [3, 5]])
    (program[1], program[2]) = (a, mask)
    program[4] = host("host.kv_store", ["kv[0]", "mask", "position"], nil)    // columns no call made, after a reads
    #expect(order() == [[0, 2], [1, 4], [3, 5]])
    program[3] = call("b.f", [("x", "h1"), ("m", "mask"), ("k", "kv[1]")], [("y", "h2"), ("n", "new1")],
                      states: ["s[0]"])                     // b binds a's state group
    #expect(order() == [Array(0..<6)])
    program[3] = b
    program += [host("host.sample", ["h2"], ["t2"]), host("host.sample", ["h1"], ["t1"])]
    #expect(order() == [[0, 2], [1, 4], [3, 5, 6, 7]])
    program.swapAt(6, 7)                                     // a draw in a's stage, then one in b's
    #expect(order() == [Array(0..<8)])
}

@Test func aRunNeedsTheStepsThatMakeWhatItKeeps() {
    // The first call makes a cache's columns; the second reads the cache and makes hidden rows alone, from token rows
    // that only it reads. Keeping the cache needs neither those rows nor the call; keeping its rows needs every step,
    // as does a draw from the sampler that reads them.
    func host(_ op: String, _ inputs: [String], _ outputs: [String]?) -> Step {
        step(0, op: op, inputs: inputs, outputs: outputs)
    }
    func call(_ function: String, _ inputs: [(String, String)], _ outputs: [(String, String)]) -> Step {
        step(0, op: "predict", function: function, named: inputs, out: outputs)
    }
    var program = [host("host.embedding_lookup", ["tokens"], ["h"]), host("host.embedding_lookup", ["tokens"], ["r1"]),
                   call("a.f", [("x", "h"), ("k", "kv[0]")], [("y", "h1"), ("n", "new0")]),
                   call("b.f", [("x", "h1"), ("r", "r1"), ("k", "kv[0]")], [("y", "h_out")]),
                   host("host.kv_store", ["kv[0]", "new0", "position"], nil)]
    #expect(Stages.needed(program, kept: ["kv[0]"]) == [0, 2, 4])
    #expect(Stages.needed(program, kept: ["kv[0]", "h_out"]) == [0, 1, 2, 3, 4])
    #expect(Stages.needed(program, kept: []) == [])
    program.append(host("host.sample", ["h_out"], ["t"]))
    #expect(Stages.needed(program, kept: ["kv[0]"]) == [0, 1, 2, 3, 4, 5])
}

@Test func callsThatReadNothingOfOneAnotherRunTogether() {
    func call(_ function: String, _ inputs: [(String, String)], _ outputs: [(String, String)],
              states: [String] = []) -> Step {
        step(0, op: "predict", function: function, named: inputs, out: outputs, states: states)
    }
    func together(_ steps: [Step]) -> Int { Stages.together(steps, persistent: ["kv[0]", "s[0]"]) }
    let heads = (0..<3).map { call("head_0\($0).f", [("x", "h"), ("k", "kv[0]")], [("y", "logits\($0)")]) }
    let merge = step(0, op: "host.logits_merge", inputs: ["logits0", "logits1", "logits2"], outputs: ["logits"])
    #expect(together(heads) == 3 && together(heads + [merge]) == 3 && together([merge] + heads) == 0)
    #expect(together([heads[0], call("b.f", [("x", "logits0")], [("y", "h1")]), heads[1]]) == 1)    // reads the first's
    #expect(together([heads[0], call("b.f", [("x", "h")], [("y", "logits0")])]) == 1)               // writes it again
    #expect(together([heads[0], heads[1], call("b.f", [("x", "h")], [("y", "s[0]")])]) == 2)        // writes a state
    #expect(together([call("b.f", [("x", "h")], [("y", "h1")], states: ["s[0]"]), heads[0]]) == 0)  // holds one
}
