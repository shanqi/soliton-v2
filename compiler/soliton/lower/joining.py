"""P10b `joining` (asked for with `--join-caches`): the KV cache windows a call reads as one argument, and the rows it
adds to its caches as one result.

Core ML's cost for a call grows with the ports it has, and a segment of many blocks has a port for each window and
for each cache's new rows: tens of them, a millisecond of the host's time a call and more once the processor has been
idle. After P10:

- the windows that every call of a function takes from `host.kv_window` steps of one position, length and pattern, and
  that nothing else reads, become one window of several caches, one cache's channels after another's: one argument of
  the function, which slices it;
- the results that every call of a function only gives to `host.kv_store` steps of one position and length become one
  result, their concatenation, which one store of several caches takes apart.

A window that another call reads too, and new rows that a later call reads, stay as they are. Nothing is computed
otherwise: the program's results are the same bits."""
import json
from collections import Counter

from soliton import ir

from .rewrite import prune, stamp

PASS = "P10b"
CHANNELS = 1


def _groups(keys):
    """The ports that go together: the indices of each key that two or more of `keys` share (None: a port that stays),
    in order."""
    found = {}
    for i, key in enumerate(keys):
        if key is not None:
            found.setdefault(key, []).append(i)
    return [members for members in found.values() if len(members) > 1]


def _shared(calls, key):
    """`key(call, i)` for every call of a function, as one key; None when any is."""
    def of(i):
        found = [key(call, i) for call in calls]
        return None if any(k is None for k in found) else tuple(found)
    return of


def _spans(widths):
    """[start, stop) of parts of these widths, one after another."""
    ends = [sum(widths[:i + 1]) for i in range(len(widths))]
    return list(zip([0, *ends[:-1]], ends, strict=True))


def _whole(values, members, name):
    """A value that holds the members' channels, one's after another's."""
    first = values[members[0]]
    shape = (first.shape[0], sum(values[m].shape[CHANNELS] for m in members), *first.shape[2:])
    return ir.Value(name, shape, first.dtype, first.layout)


def _ports(ports, groups, joined):
    """The ports with each group's first replaced by its joined one, and its others gone."""
    at = {members[0]: new for members, new in zip(groups, joined, strict=True)}
    gone = {i for members in groups for i in members}
    return [at.get(i, p) for i, p in enumerate(ports) if i in at or i not in gone]


def _function(f, windows, rows):
    """f with each group of arguments (`windows`) sliced from one, and each group of results (`rows`) made one."""
    values, new, before, after = f.value_map(), [], [], []
    for n, members in enumerate(windows):
        ids = [f.args[i].value for i in members]
        whole = _whole(values, ids, f"joined.window.{n}")
        new.append(whole)
        for k, (v, (a, b)) in enumerate(zip(ids, _spans([values[v].shape[CHANNELS] for v in ids]), strict=True)):
            attrs = {"begin": [0, a, 0, 0], "end": [whole.shape[0], b, *whole.shape[2:]]}
            before.append(stamp(ir.Op(f"{whole.id}.{k}", "ne.slice", [whole.id], [v], attrs), PASS))
    for n, members in enumerate(rows):
        ids = [f.results[i].value for i in members]
        whole = _whole(values, ids, f"joined.rows.{n}")
        new.append(whole)
        after.append(stamp(ir.Op(f"{whole.id}.op", "ne.concat", ids, [whole.id], {"axis": CHANNELS}), PASS))
    args = _ports(f.args, windows, [ir.Port(f"joined.window.{n}", "kv_windows") for n in range(len(windows))])
    results = _ports(f.results, rows, [ir.Port(f"joined.rows.{n}", "kv_new") for n in range(len(rows))])
    return ir.Function(f.name, f.entry, args, results, f.states, [*f.values, *new], [*before, *f.ops, *after],
                       f.regions)


def run(module):
    """The partitioned module (P10) with its calls' cache windows and new cache rows joined; itself where no function
    has two that go together."""
    program = next((f for f in module.functions if any(op.kind == "host.predict" for op in f.ops)), None)
    if program is None:
        raise ValueError("caches are joined after the partition: run P10 first")
    values, args = program.value_map(), {p.value for p in program.args}
    made, order = {r: op for op in program.ops for r in op.results}, {op.id: i for i, op in enumerate(program.ops)}
    reads = Counter([o for op in program.ops for o in op.operands] + [p.value for p in program.results])
    stores = {op.operands[1]: op for op in program.ops if op.kind == "host.kv_store" and op.operands[0] in args and
              "caches" not in op.attrs}

    def window(call, i):
        op = made.get(call.operands[i])
        if op is None or op.kind != "host.kv_window" or len(op.operands) != 2 or op.operands[0] not in args or \
                reads[call.operands[i]] != 1:
            return None
        cache = values[op.operands[0]]
        return op.operands[1], json.dumps(op.attrs, sort_keys=True), cache.shape[3], cache.dtype

    def added(call, i):
        op = stores.get(call.results[i])
        if op is None or reads[call.results[i]] != 1:
            return None
        cache = values[op.operands[0]]
        return tuple(op.operands[2:]), json.dumps(op.attrs, sort_keys=True), cache.shape[3], cache.dtype

    functions, groups = {}, {}
    for f in module.functions:
        calls = [op for op in program.ops if op.kind == "host.predict" and op.attrs["function"] == f.name]
        if calls:
            windows = _groups(map(_shared(calls, window), range(len(f.args))))
            rows = _groups(map(_shared(calls, added), range(len(f.results))))
            if windows or rows:
                functions[f.name], groups[f.name] = _function(f, windows, rows), (windows, rows)
    if not functions:
        return module

    place, dropped, calls, new = {}, set(), {}, []      # an op's id → the joined one in its place
    for call in program.ops:
        if call.kind != "host.predict" or call.attrs["function"] not in functions:
            continue
        operands, results = list(call.operands), list(call.results)
        for n, members in enumerate(groups[call.attrs["function"]][0]):
            ops = [made[operands[i]] for i in members]
            whole = _whole(values, [operands[i] for i in members], f"{call.id}.windows.{n}")
            new.append(whole)
            dropped.update(op.id for op in ops)
            at = min(ops, key=lambda op: order[op.id])
            place[at.id] = ir.Op(at.id, "host.kv_window", [op.operands[0] for op in ops] + at.operands[1:], [whole.id],
                                 at.attrs, at.provenance)
            operands[members[0]] = whole.id
        for n, members in enumerate(groups[call.attrs["function"]][1]):
            ops = [stores[results[i]] for i in members]
            whole = _whole(values, [results[i] for i in members], f"{call.id}.rows.{n}")
            new.append(whole)
            dropped.update(op.id for op in ops)
            at = max(ops, key=lambda op: order[op.id])      # it writes in place: not before a step that reads a cache
            place[at.id] = ir.Op(at.id, "host.kv_store", [*(op.operands[0] for op in ops), whole.id, *at.operands[2:]],
                                 [op.results[0] for op in ops], {**at.attrs, "caches": len(ops)}, at.provenance)
            results[members[0]] = whole.id
        gone = [{i for g in side for i in g[1:]} for side in groups[call.attrs["function"]]]
        calls[call.id] = ir.Op(call.id, call.kind, [o for i, o in enumerate(operands) if i not in gone[0]],
                               [r for i, r in enumerate(results) if i not in gone[1]], call.attrs, call.provenance)
    ops = [calls.get(op.id) or (stamp(place[op.id], PASS) if op.id in place else op) for op in program.ops
           if op.id in place or op.id not in dropped]
    joined = prune(ir.Function(program.name, program.entry, program.args, program.results, program.states,
                               [*program.values, *new], ops, program.regions))
    return ir.Module(module.stage, module.metadata,
                     [joined if f is program else functions.get(f.name, f) for f in module.functions], module.weights,
                     module.states, module.templates)
