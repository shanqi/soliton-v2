"""P10 `partition` (09-partitioning.md; ADR-018, ADR-033): a lowered block stack as segment functions of k schedule
periods and the step program that runs them.

- The schedule is each block's template in block order (instance `layer<i>` is block i); its period p is the shortest
  that repeats it. A schedule that nothing repeats is cut where one repeating schedule ends and another, of other
  templates, begins (phases()): blocks that own their KV caches, say, then blocks that share them. A segment is k·p
  consecutive blocks of one phase (its last one may be shorter), and each distinct run of block
  templates is one segment template: the blocks' functions inlined in order, each block's hidden result the next
  block's hidden argument, each block written with its own weights; its weight slots are the blocks' slots by
  position (`b<j>:<slot>`), a weight that several blocks read under the first, its instances `segment<s>`.
- Host work leaves the segments: the `host.*` ops, the step programs' fixed vocabulary (09-partitioning.md). A host op
  whose operands name the same values in every block (integer arguments by role, inline constants, such host results)
  is computed once per step and handed to every segment that reads it; one that reads a block's own state is computed
  for that block. A host op that reads device values (the KV store), or another such op's results, runs after the
  calls, and a segment returns the device values in its place. A segment takes a block's state only when its device
  ops read it or make its next value (a Core ML state is an input too); one that only host work touches, or that
  passes through unread, stays in the program. Refused, each with the reason: an `mlx.*` op over host values alone
  (work a host op should do, P3), a host op that reads the hidden rows (or another row input), a device op that reads
  an integer (a host value or a state), and a float argument that is neither the hidden, a row input nor a state.
- A row input besides the hidden (`embeddings`, the token rows the mtp drafter reads beside the main model's hidden
  rows; ADR-045; what the host makes of a picture's patches for an encoder: `position_rows`, `cos`, `sin`,
  `key_mask`) is an argument of the step program, handed to every segment whose blocks read it: unlike the hidden
  it does not pass from block to block. One that differs from block to block (`layer_embeddings`) is an argument of
  the program per block, `<role>_<L>` for block L.
- A state that a block reads but another block owns is one state wherever it is read: one argument of the program and
  of a segment, and host work over it is done once. The rows its owner adds in the same step (`kv_k_new`, `kv_v_new`)
  go from the owner's device ops to the reader's inside a segment, and from the owner's call to the later calls
  otherwise.
- The step program is a function of the module's entry kind: the stack's arguments (hidden, the row inputs, the
  position and lengths the host reads, every block's states) and results (hidden and every next state), its ops the
  host work before the calls, one `host.predict` call per segment in order, then the host work after them, so the
  calls are consecutive.
  A block's results that are neither its hidden nor a state (each row's states, P8b's `positions`) are its segment's
  results too, and the program's, by block: `<role>_<L>` for block L.
- A head module's function splits at P6's channel concat of the logits' projection shards: each shard is a function
  computing the head up to its rows (`<head>_shard_<j>`), and the head program calls them all and merges their logits
  on the host (`host.logits_merge`, (S, V) in float32).

The check is exact: the program reproduces the blocks run one after another."""
import hashlib
import json
from collections import Counter

from soliton import ir

from .rewrite import Graph, block_of, owns, stamp, state_of

PASS = "P10"
ROW_INPUTS = frozenset({"embeddings", "position_rows", "cos", "sin", "key_mask"})    # floats a block reads beside the
                                             # hidden, the same for every block
BLOCK_ROWS = frozenset({"layer_embeddings"})                     # and rows of the block's own
NEW_ROWS = {"kv_k_new": "kv_k", "kv_v_new": "kv_v"}              # what another block adds to the state of a role
INTEGERS = frozenset({"int8", "int16", "int32", "uint8", "uint32", "bool"})
HOST_ROLES = {"host.rope_tables": ("cos", "sin"), "host.make_mask": ("mask",), "host.row_mask": ("row_mask",),
              "host.conv_select": ("conv_select",), "host.kv_onehot": ("kv_write",),
              "host.kv_window": ("kv_window",)}


def period(kinds):
    """The shortest p with kinds[i] = kinds[i mod p] for every i."""
    return next(p for p in range(1, len(kinds) + 1) if all(k == kinds[i % p] for i, k in enumerate(kinds)))


def phases(kinds):
    """The schedule as [start, stop) runs to segment apart. One run when a period repeats it, or when no cut parts it
    into two schedules of different templates that both repeat; else those two, cut likewise."""
    if 2 * period(kinds) > len(kinds):
        for i in range(1, len(kinds)):
            first, rest = kinds[:i], kinds[i:]
            if not set(first) & set(rest) and all(2 * period(k) <= len(k) for k in (first, rest)):
                return phases(first) + [(i + a, i + b) for a, b in phases(rest)]
    return [(0, len(kinds))]


def _origin(pass_id=PASS):
    return {"params": [], "passes": [pass_id]}


class Block:
    """Block L's function split into the host's work and the device's. `keys` names each shared host value so that the
    same value has one key in every block: an integer argument by its role, a host result by its op's kind, attributes
    and operands' keys; a host value that depends on the block (on its states) has no key."""

    def __init__(self, module, template, L):
        self.L, self.template = L, template
        self.f = module.function(template.function)
        self.values = self.f.value_map()
        self.rebind = module.rebinding(template.function, f"layer{L}")
        where = f"block {L} ({template.function})"
        ints = {p.value for p in self.f.args if self.values[p.value].dtype in INTEGERS and p.state is None}
        for p in self.f.args:
            if p.value not in ints and p.role != "hidden" and p.role not in ROW_INPUTS | BLOCK_ROWS | NEW_ROWS.keys() \
                    and p.state is None:
                raise ValueError(f"{where}: argument {p.role} is neither the hidden, a row input "
                                 f"({', '.join(sorted(ROW_INPUTS | BLOCK_ROWS))}), a state nor an integer the host "
                                 "reads; P10 does not route it")
        rows = {p.value: p.role for p in self.f.args if p.value not in ints and p.state is None}
        self.held, self.keys = set(ints), {p.value: json.dumps(["arg", p.role]) for p in self.f.args if p.value in ints}
        self.states = {p.role: self.state(p.state) for p in self.f.args if p.state is not None}
        self.shared = {p.role for p in self.f.args if p.state is not None and not owns(template, p.state)}
        self.keys.update({p.value: json.dumps(["state", p.state]) for p in self.f.args if p.role in self.shared})
        for p in self.f.args:
            if p.role in NEW_ROWS and NEW_ROWS[p.role] not in self.shared:
                raise ValueError(f"{where}: argument {p.role} holds the rows another block adds to a state, and the "
                                 f"block reads no other block's {NEW_ROWS[p.role]}")
        self.host = []
        for op in self.f.ops:
            if op.kind.startswith("mlx.") and op.operands and \
                    all(o in self.held or self.inline(o) for o in op.operands):
                raise ValueError(f"{where}: {op.kind} (op {op.id}) over host values is outside the step programs' "
                                 "host ops; P3 should make a host op of it")
            if op.kind.startswith("host."):
                if read := [rows[o] for o in op.operands if o in rows]:
                    raise ValueError(f"{where}: host op {op.id} ({op.kind}) reads the {read[0]} rows; a segment "
                                     "cannot be split there")
                self.host.append(op)
                operands = [self.keys.get(o) or self.constant_key(o) for o in op.operands]
                for i, r in enumerate(op.results):
                    self.held.add(r)
                    if None not in operands:
                        self.keys[r] = json.dumps([op.kind, op.attrs, operands, i], sort_keys=True, default=str)
        ids = {op.id for op in self.host}
        self.device = [op for op in self.f.ops if op.id not in ids]
        made = {r for op in self.device for r in op.results}
        self.post, after = [], set()
        for op in self.host:                            # host work over device values, or over such work's results
            if any(o in made or o in after for o in op.operands):
                self.post.append(op)
                after.update(op.results)
        self.pre = [op for op in self.host if op not in self.post]
        states = {p.value for p in self.f.args if p.state is not None}
        for op in self.device:
            if any(o in after for o in op.operands):
                raise ValueError(f"{where}: host work between its device ops (op {op.id} reads it); a segment "
                                 "cannot hold it")
            if any((o in self.held or o in states) and self.values[o].dtype in INTEGERS for o in op.operands):
                raise ValueError(f"{where}: device op {op.id} ({op.kind}) reads an integer; the Neural Engine takes "
                                 "float inputs that host ops make")
        written = {p.state for p in self.f.results if p.state is not None and p.value in made}
        other = Counter(p.role for p in self.f.results if p.state is None and p.role != "hidden_out")
        if any(n > 1 for n in other.values()) or any(p.value not in made for p in self.f.results
                                                     if p.state is None and p.role != "hidden_out"):
            raise ValueError(f"{where}: a result that is neither the hidden nor a state ({', '.join(sorted(other))}) "
                             "must be a device value with a role of its own, which the program names by block")
        self.on_device = {o for op in self.device for o in op.operands} | \
            {p.value for p in self.f.args if p.state in written}       # the arguments a segment takes
        self.needs = list(dict.fromkeys(o for op in self.device for o in op.operands if o in self.held))
        self.exports = list(dict.fromkeys(o for op in self.post for o in op.operands if o in made))
        by_value = {p.value: p.role for p in self.f.args if p.state is not None}
        self.columns = {self.states[by_value[op.operands[0]]]: op.operands[1] for op in self.post
                        if op.kind == "host.kv_store" and op.operands[0] in by_value and op.operands[1] in made}

    def inline(self, vid):
        v = self.values[vid]
        return v.const is not None and v.weight is None

    def input_key(self, j, vid):
        """The key of a host value a device op reads: its own, or, for one that depends on the block, its place."""
        return self.keys.get(vid) or json.dumps(["block", j, vid])

    def constant_key(self, vid):
        v = self.values[vid]
        return json.dumps(["const", list(v.shape), v.dtype, v.const], sort_keys=True, default=str) if \
            self.inline(vid) else None

    def state(self, name):
        """A port's state name for this block (the template's function names its first instance's own)."""
        return None if name is None else state_of(self.template, name, self.L)

    def copy(self, vid, prefix):
        v = self.values[vid]
        const = {**v.const, "weight": self.rebind.get(v.weight, v.weight)} if v.weight is not None else v.const
        return ir.Value(f"{prefix}{vid}", tuple(v.shape), v.dtype, v.layout, v.role, const)


def _role(blocks, key):
    """The role of a host input: what its host op makes (`cos`, `mask`, …), or an integer argument's role."""
    parsed = json.loads(key)
    if parsed[0] == "block":                        # one block's own value: (block position, value id)
        b, vid = blocks[parsed[1]], parsed[2]
        candidates = [(op, op.results.index(vid)) for op in b.host if vid in op.results]
    else:
        candidates = [(op, i) for b in blocks for op in b.host for i, r in enumerate(op.results)
                      if b.keys.get(r) == key]
    if not candidates:
        return parsed[1]
    op, i = candidates[0]
    return HOST_ROLES.get(op.kind, (op.kind.removeprefix("host."),) * len(op.results))[i]


def wiring(group):
    """Where each block's shared states are owned: (state role, the owner's place in the group, or None for a block
    before it) per block. Groups of the same templates make one segment template only when wired alike."""
    owner = {state: j for j, b in enumerate(group) for role, state in b.states.items() if role not in b.shared}
    return tuple(tuple((role, owner.get(b.states[role])) for role in sorted(b.shared)) for b in group)


def segment(group, name):
    """The segment function of `group` (its Blocks, in order), written with the group's weights; with each argument's
    and result's source: ("hidden",), ("row", role), ("block_row", j, role), ("state", j, port role), ("new", j, port
    role), ("host", key) for an argument; ("hidden",), ("state", j, port role) or ("export", j, block value id) for a
    result."""
    values, ops, args, arg_src, results, result_src, inputs, exports = {}, [], [], [], [], [], {}, []
    hidden, rows, given, added, numbered = None, {}, {}, {}, Counter()

    def number(role):
        numbered[role] += 1
        return role if numbered[role] == 1 else f"{role}_{numbered[role] - 1}"
    for j, b in enumerate(group):
        prefix, m = f"b{j}.", {}

        def value(vid, b=b, prefix=prefix, m=m):
            if vid not in m:
                v = b.copy(vid, prefix)
                values[v.id] = v
                m[vid] = v.id
            return m[vid]
        for p in b.f.args:
            if p.role == "hidden":
                if hidden is None:
                    hidden = value(p.value)
                    args.append(ir.Port(hidden, "hidden"))
                    arg_src.append(("hidden",))
                m[p.value] = hidden
            elif p.role in ROW_INPUTS:
                if p.value in b.on_device and p.role not in rows:
                    rows[p.role] = value(p.value)
                    args.append(ir.Port(rows[p.role], p.role))
                    arg_src.append(("row", p.role))
                if p.role in rows:
                    m[p.value] = rows[p.role]
            elif p.role in BLOCK_ROWS:
                if p.value in b.on_device:
                    args.append(ir.Port(value(p.value), number(p.role)))
                    arg_src.append(("block_row", j, p.role))
            elif p.role in NEW_ROWS:
                state = b.states[NEW_ROWS[p.role]]
                if p.value in b.on_device and state not in added:
                    added[state] = value(p.value)
                    args.append(ir.Port(added[state], number(p.role)))
                    arg_src.append(("new", j, p.role))
                if state in added:
                    m[p.value] = added[state]
            elif p.value not in b.held and p.value in b.on_device:
                state = b.state(p.state)
                if state not in given:
                    given[state] = value(p.value)
                    args.append(ir.Port(given[state], p.role, state))
                    arg_src.append(("state", j, p.role))
                m[p.value] = given[state]
        for o in b.needs:
            key = b.input_key(j, o)
            if key not in inputs:
                v = ir.Value(f"host{len(inputs)}", tuple(b.values[o].shape), b.values[o].dtype, b.values[o].layout)
                values[v.id] = v
                inputs[key] = v.id
            m[o] = inputs[key]
        for op in b.device:
            operands = [value(o) for o in op.operands]
            ops.append(stamp(ir.Op(f"{prefix}{op.id}", op.kind, operands, [value(r) for r in op.results], op.attrs,
                                   op.provenance, op.composite), PASS))
        for p in b.f.results:
            if p.role == "hidden_out":
                hidden = m[p.value]
            elif p.value not in b.held and p.value in m:    # not a state passed through unread
                results.append(ir.Port(m[p.value], p.role, b.state(p.state)))
                result_src.append(("state", j, p.role))
        added.update({state: m[o] for state, o in b.columns.items()})
        for o in b.exports:                             # what the host's work after the calls reads
            reader = next(op for op in b.post if o in op.operands)
            cache = next((p for p in b.f.args if p.value in reader.operands and p.state is not None), None)
            exports.append((m[o], f"{cache.role}_new" if cache else f"{reader.kind.removeprefix('host.')}_in",
                            ("export", j, o)))
    roles = Counter()
    for key, vid in inputs.items():                   # a second port of one kind (another dtype, say) is numbered
        role = _role(group, key)
        args.append(ir.Port(vid, role if not roles[role] else f"{role}_{roles[role]}"))
        roles[role] += 1
        arg_src.append(("host", key))
    roles = Counter()
    for vid, role, src in exports:                    # after the states, in the order of their sources
        results.append(ir.Port(vid, role if not roles[role] else f"{role}_{roles[role]}"))
        result_src.append(src)
        roles[role] += 1
    results.insert(0, ir.Port(hidden, "hidden_out"))
    result_src.insert(0, ("hidden",))
    states = list(dict.fromkeys(p.state for p in (*args, *results) if p.state is not None))
    return ir.Function(name, "block", args, results, states, list(values.values()), ops), arg_src, result_src


class Program:
    """The step program being built for the module's entry kind."""

    def __init__(self, module):
        self.module, self.values, self.ops, self.computed, self.local, self.n = module, {}, [], {}, {}, 0
        self.made = {}                   # (kind, attrs, operands) of a host op: its results

    def new(self, like, hint, state=None):
        self.n += 1
        v = ir.Value(f"{hint}.{self.n}", tuple(like.shape), like.dtype, like.layout)
        self.values[v.id] = v
        return v.id

    def constant(self, b, vid):
        v = b.values[vid]
        out = ir.Value(f"c{len(self.values)}.{vid}", tuple(v.shape), v.dtype, v.layout, v.role, v.const)
        self.values[out.id] = out
        return out.id

    def host_op(self, b, op, operand):
        """op of block b in the program, its operands from operand(block value id); results with a key are recorded
        by it, for every block that computes the same, and the others for block b. An op over the same values as an
        earlier one (a cache's window, for its owner and for a block that shares it) takes that one's results."""
        operands = [operand(o) for o in op.operands]
        same = (op.kind, json.dumps(op.attrs, sort_keys=True), *operands)
        again = same in self.made
        if not again:
            self.made[same] = [self.new(b.values[r], r) for r in op.results]
        results = self.made[same]
        for r, v in zip(op.results, results, strict=True):
            if r in b.keys:
                self.computed[b.keys[r]] = v
            self.local[b.L, r] = v
        if not again:
            self.ops.append(stamp(ir.Op(f"b{b.L}.{op.id}", op.kind, operands, results, op.attrs, op.provenance), PASS))
        return results


MOVES = frozenset({"ne.reshape", "ne.transpose", "mlx.Reshape", "mlx.Transpose"})


def _numbered(role, L):
    """A role that differs from block to block, for block L."""
    return f"{role}_{L}"


def heads(module):
    """A head module as its shards (the operands of the channel concat that makes the logits, or the one projection
    when there is no concat) and the head program."""
    f = next(f for f in module.functions if f.entry == "head")
    g = Graph(f)
    v = next(p.value for p in f.results if p.role == "logits")
    while v in g.producer and g.producer[v].kind in MOVES:
        v = g.producer[v].operands[0]
    concat = g.producer.get(v)
    parts = concat.operands if concat is not None and concat.kind == "ne.concat" and concat.attrs["axis"] == 1 else [v]
    for part in parts:
        made = g.producer.get(part)
        if g.values[part].layout != "bc1s" or len(g.values[part].shape) != 4 or made is None or \
                not made.kind.startswith("ne."):
            raise ValueError(f"{f.name}: the logits are not made by a projection lowered to the Neural Engine (they "
                             f"come from {made.kind if made else 'an argument'}); the head cannot be partitioned")
    shards = []
    for j, part in enumerate(parts):
        needed, stack = set(), [part]
        while stack:
            op = g.producer.get(stack.pop())
            if op is not None and op.id not in needed:
                needed.add(op.id)
                stack.extend(op.operands)
        ops = [op for op in f.ops if op.id in needed]
        used = {p.value for p in f.args} | {o for op in ops for o in (*op.operands, *op.results)}
        shards.append(ir.Function(f"{f.name}_shard_{j}", "head", f.args, [ir.Port(part, "logits")], f.states,
                                  [x for x in f.values if x.id in used], ops))
    p = Program(module)
    fv = f.value_map()
    args = [ir.Port(p.new(fv[q.value], q.role), q.role, q.state) for q in f.args]
    outs = []
    for j, shard in enumerate(shards):
        outs.append(p.new(shard.value_map()[shard.results[0].value], f"shard{j}"))
        p.ops.append(stamp(ir.Op(f"call{j}", "host.predict", [a.value for a in args], [outs[-1]],
                                 {"function": shard.name}, _origin()), PASS))
    ((shape, dtype),) = ir.infer("host.logits_merge", [p.values[o] for o in outs], {})
    merged = ir.Value("logits", shape, dtype)
    p.values[merged.id] = merged
    p.ops.append(stamp(ir.Op("merge", "host.logits_merge", outs, [merged.id], {}, _origin()), PASS))
    program = ir.Function(f.name, "head", args, [ir.Port(merged.id, "logits")], f.states, list(p.values.values()),
                          p.ops)
    return ir.Module(module.stage, module.metadata, [program, *shards], module.weights, module.states,
                     module.templates)


def run(module, periods=1):
    """P10 over a stack module (segments of `periods` schedule periods, and the step program) or a head module (its
    shards and the head program)."""
    if not module.templates and any(f.entry == "head" for f in module.functions):
        return heads(module)
    order = sorted(((block_of(i), t) for t in module.templates for i in t.instances), key=lambda x: x[0])
    if not order or [L for L, _ in order] != list(range(len(order))):
        raise ValueError("partition needs a stack module whose instances layer0 … layerN−1 are its blocks")
    kinds = [t.name for _, t in order]
    groups = []
    for start, stop in phases(kinds):
        size = period(kinds[start:stop]) * periods
        groups += [[Block(module, t, L) for L, t in order[i:min(i + size, stop)]] for i in range(start, stop, size)]
    entry = module.metadata.get("trace", {}).get("entry", "decode")
    templates, functions, built = [], [], {}
    for s, group in enumerate(groups):
        shape = _shape(group)
        if shape not in built:                          # "segment", then "segment_b", …: no instance's name
            name = "segment" if not built else f"segment_{chr(ord('a') + len(built))}"
            f, arg_src, result_src = segment(group, name)
            built[shape] = (f, arg_src, result_src, [])
            functions.append(f)
        built[shape][3].append((s, group))
    for f, _, _, members in built.values():
        slots = [f"b{j}:{slot}" for j, b in enumerate(members[0][1]) for slot in b.template.weight_slots]
        instances = []
        for s, group in members:
            bindings = {}
            for j, b in enumerate(group):
                inst = next(i for i in b.template.instances if i.name == f"layer{b.L}")
                bindings.update({f"b{j}:{slot}": inst.bindings[slot] for slot in b.template.weight_slots})
            instances.append(ir.Instance(f"segment{s}", bindings))
        slots = _distinct(slots, instances)
        instances = [ir.Instance(i.name, {slot: i.bindings[slot] for slot in slots}) for i in instances]
        blocks_hash = "+".join(b.template.structural_hash for b in members[0][1])           # the blocks, in order
        if any(wired := wiring(members[0][1])):
            blocks_hash += json.dumps(wired)
        templates.append(ir.Template(f.name, "sha256:" + hashlib.sha256(blocks_hash.encode()).hexdigest(), f.name,
                                     slots, instances))
    program = _program(module, groups, built, entry)
    states = module.states
    return ir.Module(module.stage, module.metadata, [program, *functions], module.weights, states, templates)


def _distinct(slots, instances):
    """The slots without those that name an earlier one's weight in every instance: a parameter that several blocks
    read (a norm of the whole stack) is one constant of the segment."""
    kept, seen = [], {}
    for slot in slots:
        weights = tuple(i.bindings[slot] for i in instances)
        if seen.setdefault(weights[0], weights) != weights:
            raise ValueError(f"slot {slot}: {instances[0].name} binds it to the weight of another slot, and another "
                             "instance does not; one segment function cannot stand for both")
        if weights[0] not in {instances[0].bindings[k] for k in kept}:
            kept.append(slot)
    return kept


def _shape(group):
    return tuple(b.template.name for b in group), wiring(group)


def _program(module, groups, built, entry):
    p = Program(module)
    first = groups[0][0]
    args, results, by_role = [], [], {}
    hidden = next(q for q in first.f.args if q.role == "hidden")
    h = p.new(first.values[hidden.value], "hidden")
    args.append(ir.Port(h, "hidden"))
    rows = {}
    for b in (b for g in groups for b in g):                       # the other row inputs, once by role
        for q in b.f.args:
            if q.role in ROW_INPUTS and q.role not in rows:
                rows[q.role] = p.new(b.values[q.value], q.role)
                args.append(ir.Port(rows[q.role], q.role))
            if q.role in BLOCK_ROWS:
                rows[b.L, q.role] = p.new(b.values[q.value], q.role)
                args.append(ir.Port(rows[b.L, q.role], _numbered(q.role, b.L)))
    for b in (b for g in groups for b in g):                       # the host's arguments, once by role
        for q in b.f.args:
            if q.value in b.held and q.role not in by_role:
                by_role[q.role] = p.new(b.values[q.value], q.role)
                args.append(ir.Port(by_role[q.role], q.role))
    state_args, state_results, exported, added = {}, {}, {}, {}
    for b in (b for g in groups for b in g):
        for q in b.f.args:
            if q.state is not None and b.state(q.state) not in state_args:
                state_args[b.state(q.state)] = p.new(b.values[q.value], b.state(q.state))
                args.append(ir.Port(state_args[b.state(q.state)], q.role, b.state(q.state)))

    def operand(o, b):
        port = next((q for q in b.f.args if q.value == o), None)
        if port is not None:
            return by_role[port.role] if port.role in by_role and o in b.held else state_args[b.states[port.role]]
        if b.inline(o):
            return p.constant(b, o)
        if o in b.keys and b.keys[o] in p.computed:
            return p.computed[b.keys[o]]
        if (b.L, o) in p.local:
            return p.local[b.L, o]
        return exported[b.L, o]
    for b in (b for g in groups for b in g):            # before every call: the calls are consecutive
        for op in b.pre:
            if not all(r in b.keys and b.keys[r] in p.computed for r in op.results):
                p.host_op(b, op, lambda o, b=b: operand(o, b))
    for s, group in enumerate(groups):
        f, arg_src, result_src, _ = built[_shape(group)]
        operands = []
        for src in arg_src:
            if src[0] == "hidden":
                operands.append(h)
            elif src[0] == "row":
                operands.append(rows[src[1]])
            elif src[0] == "block_row":
                operands.append(rows[group[src[1]].L, src[2]])
            elif src[0] == "state":
                operands.append(state_args[group[src[1]].states[src[2]]])
            elif src[0] == "new":
                b = group[src[1]]
                state = b.states[NEW_ROWS[src[2]]]
                if state not in added:
                    raise ValueError(f"block {b.L} ({b.template.function}) reads the rows that a block adds to "
                                     f"{state}, and no block before it does")
                operands.append(added[state])
            else:
                parsed = json.loads(src[1])
                operands.append(p.local[group[parsed[1]].L, parsed[2]] if parsed[0] == "block" else
                                p.computed[src[1]])
        fv = f.value_map()
        outs = [p.new(fv[q.value], f"s{s}.{q.role}") for q in f.results]
        p.ops.append(stamp(ir.Op(f"call{s}", "host.predict", operands, outs, {"function": f.name,
                                                                               "instance": f"segment{s}"},
                                 _origin()), PASS))
        for src, out in zip(result_src, outs, strict=True):
            if src[0] == "hidden":
                h = out
            elif src[0] == "state":
                state_results[group[src[1]].L, src[2]] = out
            else:
                b = group[src[1]]
                exported[b.L, src[2]] = out
                added.update({state: out for state, o in b.columns.items() if o == src[2]})
    for b in (b for g in groups for b in g):            # after every call: the calls are consecutive
        for op in b.post:
            outs = p.host_op(b, op, lambda o, b=b: operand(o, b))
            for q in b.f.results:
                if q.value in op.results:
                    state_results[b.L, q.role] = outs[op.results.index(q.value)]
    results.append(ir.Port(h, "hidden_out"))
    for b in (b for g in groups for b in g):
        for q in b.f.results:
            if q.state is not None:                     # from a call, from host work after or before them, or as is
                arg = next((a for a in b.f.args if a.value == q.value), None)
                out = state_results.get((b.L, q.role)) or p.local.get((b.L, q.value)) or \
                    p.computed.get(b.keys.get(q.value)) or (state_args[b.states[arg.role]] if arg else None)
                results.append(ir.Port(out, q.role, b.state(q.state)))
    for b in (b for g in groups for b in g):            # a block's other results (each row's states, P8b): by block
        for q in b.f.results:
            if q.state is None and q.role != "hidden_out":
                results.append(ir.Port(state_results[b.L, q.role], _numbered(q.role, b.L)))
    states = list(dict.fromkeys(q.state for q in (*args, *results) if q.state is not None))
    return ir.Function(entry, entry, args, results, states, list(p.values.values()), p.ops)
