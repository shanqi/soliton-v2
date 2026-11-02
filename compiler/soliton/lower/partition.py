"""P10 `partition` (09-partitioning.md; ADR-018, ADR-033): a lowered block stack as segment functions of k schedule
periods and the step program that runs them.

- The schedule is each block's template in block order (instance `layer<i>` is block i); its period p is the shortest
  that repeats it. A segment is k·p consecutive blocks (the last one may be shorter), and each distinct run of block
  templates is one segment template: the blocks' functions inlined in order, each block's hidden result the next
  block's hidden argument, each block written with its own weights; its weight slots are the blocks' slots by
  position (`b<j>:<slot>`), its instances `segment<s>`.
- Host work leaves the segments. An op is the host's when it is a `host.*` op, or an `mlx.*` op over host values only
  (integer arguments, host results, constants). The program computes each distinct one once (the same kind, attributes
  and operands) and hands its results to every segment that reads them; a host op that reads device values (the KV
  store) runs after the call that returns them, and a segment returns those values in its place.
- The step program is a function of the module's entry kind: the stack's arguments (hidden, the position and lengths
  the host reads, every block's states) and results (hidden and every next state), its ops the host work and one
  `host.predict` call per segment, in order.
- A head module's function splits at P6's channel concat of the logits' projection shards: each shard is a function
  computing the head up to its rows (`<head>_shard_<j>`), and the head program calls them all and merges their logits
  on the host (`host.logits_merge`, (S, V) in float32).

The check is exact: the program reproduces the blocks run one after another."""
import hashlib
import json
from collections import Counter

from soliton import ir

from .rewrite import Graph, stamp

PASS = "P10"
INTEGERS = frozenset({"int8", "int16", "int32", "uint8", "uint32", "bool"})
HOST_ROLES = {"host.rope_tables": ("cos", "sin"), "host.make_mask": ("mask",), "host.row_mask": ("row_mask",),
              "host.conv_select": ("conv_select",), "host.kv_onehot": ("kv_write",)}


def period(kinds):
    """The shortest p with kinds[i] = kinds[i mod p] for every i."""
    return next(p for p in range(1, len(kinds) + 1) if all(k == kinds[i % p] for i, k in enumerate(kinds)))


def _origin(pass_id=PASS):
    return {"params": [], "passes": [pass_id]}


class Block:
    """Block L's function split into the host's work and the device's. `keys` names each host value so that the same
    value has one key in every block: an argument by its role, a host result by its op's kind, attributes and
    operands."""

    def __init__(self, module, template, L):
        self.L, self.template = L, template
        self.f = module.function(template.function)
        self.values = self.f.value_map()
        self.rebind = module.rebinding(template.function, f"layer{L}")
        self.held = {p.value for p in self.f.args if self.values[p.value].dtype in INTEGERS}
        self.host, self.keys = [], {p.value: json.dumps(["arg", p.role]) for p in self.f.args if p.value in self.held}
        for op in self.f.ops:
            if op.kind.startswith("host.") or (op.kind.startswith("mlx.") and all(
                    o in self.held or self.values[o].const is not None for o in op.operands)):
                self.host.append(op)
                operands = [self.keys.get(o) or self.constant_key(o) for o in op.operands]
                for i, r in enumerate(op.results):
                    self.held.add(r)
                    self.keys[r] = json.dumps([op.kind, op.attrs, operands, i], sort_keys=True, default=str)
        ids = {op.id for op in self.host}
        self.device = [op for op in self.f.ops if op.id not in ids]
        made = {r for op in self.device for r in op.results}
        self.post = [op for op in self.host if any(o in made for o in op.operands)]
        self.pre = [op for op in self.host if op not in self.post]
        later = {r for op in self.post for r in op.results}
        if any(o in later for op in self.device for o in op.operands):
            raise ValueError(f"block {L} ({template.function}): host work between its device ops; a segment cannot "
                             "hold it")
        self.needs = list(dict.fromkeys(o for op in self.device for o in op.operands if o in self.held))
        self.exports = list(dict.fromkeys(o for op in self.post for o in op.operands if o in made))

    def constant_key(self, vid):
        v = self.values[vid]
        return None if v.const is None else json.dumps(["const", list(v.shape), v.dtype, v.const], sort_keys=True,
                                                       default=str)

    def state(self, name):
        """A port's state name for this block (the template's function names its first instance's)."""
        return None if name is None else f"{name.split('[')[0]}[{self.L}]"

    def copy(self, vid, prefix):
        v = self.values[vid]
        const = {**v.const, "weight": self.rebind.get(v.weight, v.weight)} if v.weight is not None else v.const
        return ir.Value(f"{prefix}{vid}", tuple(v.shape), v.dtype, v.layout, v.role, const)


def _role(blocks, key):
    """The role of a host input: what its host op makes (`cos`, `mask`, …)."""
    for b in blocks:
        for op in b.host:
            for i, r in enumerate(op.results):
                if b.keys[r] == key:
                    names = HOST_ROLES.get(op.kind, (op.kind.removeprefix("host."),) * len(op.results))
                    return names[i]
    return json.loads(key)[1]


def segment(group, name):
    """The segment function of `group` (its Blocks, in order), written with the group's weights; with each argument's
    and result's source: ("hidden",), ("state", j, port role), ("host", key) for an argument; ("hidden",),
    ("state", j, port role) or ("export", j, block value id) for a result."""
    values, ops, args, arg_src, results, result_src, inputs = {}, [], [], [], [], [], {}
    hidden = None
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
            elif p.value not in b.held:
                args.append(ir.Port(value(p.value), p.role, b.state(p.state)))
                arg_src.append(("state", j, p.role))
        for o in b.needs:
            if b.keys[o] not in inputs:
                v = ir.Value(f"host{len(inputs)}", tuple(b.values[o].shape), b.values[o].dtype, b.values[o].layout)
                values[v.id] = v
                inputs[b.keys[o]] = v.id
            m[o] = inputs[b.keys[o]]
        for op in b.device:
            operands = [value(o) for o in op.operands]
            ops.append(stamp(ir.Op(f"{prefix}{op.id}", op.kind, operands, [value(r) for r in op.results], op.attrs,
                                   op.provenance, op.composite), PASS))
        for p in b.f.results:
            if p.role == "hidden_out":
                hidden = m[p.value]
            elif p.value not in b.held:
                results.append(ir.Port(m[p.value], p.role, b.state(p.state)))
                result_src.append(("state", j, p.role))
        for o in b.exports:
            cache = next((p for op in b.post if o in op.operands for p in b.f.args
                          if p.value in op.operands and p.state is not None), None)
            results.append(ir.Port(m[o], f"{cache.role}_new" if cache else f"{b.L}.{o}"))
            result_src.append(("export", j, o))
    roles = Counter()
    for key, vid in inputs.items():                   # a second input of one kind (another dtype, say) is numbered
        role = _role(group, key)
        args.append(ir.Port(vid, role if not roles[role] else f"{role}_{roles[role]}"))
        roles[role] += 1
        arg_src.append(("host", key))
    results.insert(0, ir.Port(hidden, "hidden_out"))
    result_src.insert(0, ("hidden",))
    states = list(dict.fromkeys(p.state for p in (*args, *results) if p.state is not None))
    return ir.Function(name, "block", args, results, states, list(values.values()), ops), arg_src, result_src


class Program:
    """The step program being built for the module's entry kind."""

    def __init__(self, module):
        self.module, self.values, self.ops, self.computed, self.n = module, {}, [], {}, 0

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

    def host_op(self, b, op, operand, shared):
        """op of block b in the program, its operands from operand(block value id); a `shared` op's results are
        recorded by key, for every block that computes the same."""
        results = [self.new(b.values[r], r) for r in op.results]
        if shared:
            self.computed.update({b.keys[r]: v for r, v in zip(op.results, results, strict=True)})
        self.ops.append(stamp(ir.Op(f"b{b.L}.{op.id}", op.kind, [operand(o) for o in op.operands], results, op.attrs,
                                    op.provenance), PASS))
        return results


MOVES = frozenset({"ne.reshape", "ne.transpose", "mlx.Reshape", "mlx.Transpose"})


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
    order = sorted(((int(i.name.removeprefix("layer")), t) for t in module.templates for i in t.instances),
                   key=lambda x: x[0])
    if not order or [L for L, _ in order] != list(range(len(order))):
        raise ValueError("partition needs a stack module whose instances layer0 … layerN−1 are its blocks")
    kinds = [t.name for _, t in order]
    size = period(kinds) * periods
    groups = [[Block(module, t, L) for L, t in order[i:i + size]] for i in range(0, len(order), size)]
    entry = module.metadata.get("trace", {}).get("entry", "decode")
    templates, functions, built = [], [], {}
    for s, group in enumerate(groups):
        shape = tuple(b.template.name for b in group)
        if shape not in built:
            name = f"segment{len(built)}" if len({tuple(b.template.name for b in g) for g in groups}) > 1 else "segment"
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
        blocks_hash = "+".join(b.template.structural_hash for b in members[0][1])           # the blocks, in order
        templates.append(ir.Template(f.name, "sha256:" + hashlib.sha256(blocks_hash.encode()).hexdigest(), f.name,
                                     slots, instances))
    program = _program(module, groups, built, entry)
    states = module.states
    return ir.Module(module.stage, module.metadata, [program, *functions], module.weights, states, templates)


def _program(module, groups, built, entry):
    p = Program(module)
    first = groups[0][0]
    args, results, by_role = [], [], {}
    hidden = next(q for q in first.f.args if q.role == "hidden")
    h = p.new(first.values[hidden.value], "hidden")
    args.append(ir.Port(h, "hidden"))
    for b in (b for g in groups for b in g):                       # the host's arguments, once by role
        for q in b.f.args:
            if q.value in b.held and q.role not in by_role:
                by_role[q.role] = p.new(b.values[q.value], q.role)
                args.append(ir.Port(by_role[q.role], q.role))
    state_args, state_results = {}, {}
    for b in (b for g in groups for b in g):
        for q in b.f.args:
            if q.state is not None:
                state_args[b.L, q.role] = p.new(b.values[q.value], b.state(q.state))
                args.append(ir.Port(state_args[b.L, q.role], q.role, b.state(q.state)))
    for s, group in enumerate(groups):
        f, arg_src, result_src, _ = built[tuple(b.template.name for b in group)]
        exported = {}

        def operand(o, b, exported=exported):
            port = next((q for q in b.f.args if q.value == o), None)
            if port is not None:
                return by_role[port.role] if o in b.held else state_args[b.L, port.role]
            if b.values[o].const is not None:
                return p.constant(b, o)
            if o in b.held:
                return p.computed[b.keys[o]]
            return exported[b.L, o]
        for b in group:
            for op in b.pre:
                if not all(b.keys[r] in p.computed for r in op.results):
                    p.host_op(b, op, lambda o, b=b: operand(o, b), shared=True)
        operands = []
        for src in arg_src:
            if src[0] == "hidden":
                operands.append(h)
            elif src[0] == "state":
                operands.append(state_args[group[src[1]].L, src[2]])
            else:
                operands.append(p.computed[src[1]])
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
                exported[group[src[1]].L, src[2]] = out
        for b in group:
            for op in b.post:
                (out,) = p.host_op(b, op, lambda o, b=b: operand(o, b), shared=False)
                port = next(q for q in b.f.results if q.value in op.results)
                state_results[b.L, port.role] = out
    results.append(ir.Port(h, "hidden_out"))
    for b in (b for g in groups for b in g):
        for q in b.f.results:
            if q.state is not None:
                results.append(ir.Port(state_results[b.L, q.role], q.role, b.state(q.state)))
    states = list(dict.fromkeys(q.state for q in (*args, *results) if q.state is not None))
    return ir.Function(entry, entry, args, results, states, list(p.values.values()), p.ops)
