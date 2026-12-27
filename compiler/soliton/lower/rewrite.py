"""Rewriting helpers for the passes (05-ir-and-passes.md): a function's ops rebuilt with values replaced, dead ops and
values dropped, and a module's templates and weights kept consistent with the weight constants its functions still
read. Passes build new functions; they never edit the ones they were given."""
import copy
import dataclasses

from soliton import ir

POINTWISE = frozenset(f"mlx.{k}" for k in ("Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum", "Tanh",
                                           "Sigmoid"))


def stamp(op, pass_id):
    """The op, its provenance recording that pass `pass_id` made or changed it."""
    passes = op.provenance.get("passes", [])
    if pass_id not in passes:
        op = copy.copy(op)
        op.provenance = {**op.provenance, "passes": [*passes, pass_id]}
    return op


def substitute(f, ops, replaced):
    """f with `ops` as its body, every read of a value in `replaced` ({old: new}) redirected (chains followed), and
    every value no op, argument or result needs dropped."""
    def final(v):
        while v in replaced:
            v = replaced[v]
        return v

    body = [op if not any(o in replaced for o in op.operands) else
            ir.Op(op.id, op.kind, [final(o) for o in op.operands], op.results, op.attrs, op.provenance, op.composite)
            for op in ops]
    results = [ir.Port(final(p.value), p.role, p.state) for p in f.results]
    return prune(ir.Function(f.name, f.entry, f.args, results, f.states, f.values, body, f.regions))


def prune(f):
    """f without the ops none of whose results are read (by a later op or a result) and without the values nothing
    defines or reads; ops in no region are dropped from the regions too."""
    live = {p.value for p in f.results}
    kept = []
    for op in reversed(f.ops):
        if live.intersection(op.results):
            kept.append(op)
            live.update(op.operands)
    kept.reverse()
    needed = live | {p.value for p in f.args} | {r for op in kept for r in op.results}
    regions = None if f.regions is None else [
        ir.Region(r.device, [i for i in r.ops if i in {op.id for op in kept}], r.declaration) for r in f.regions]
    return ir.Function(f.name, f.entry, f.args, f.results, f.states, [v for v in f.values if v.id in needed], kept,
                       regions)


def weights_read(f):
    return {v.weight for v in f.values if v.weight is not None}


def consistent(module, functions):
    """The module with `functions` (by name) in place of its own; each template's slots narrowed to the weight
    constants its function still reads, and the weights to those any function or instance binding still names."""
    by_name = {f.name: f for f in functions}
    out = [by_name.get(f.name, f) for f in module.functions]
    templates = []
    for t in module.templates:
        f = next(g for g in out if g.name == t.function)
        read = weights_read(f)
        kept = [slot for slot in t.weight_slots if t.instances and t.instances[0].bindings.get(slot) in read]
        templates.append(ir.Template(t.name, t.structural_hash, t.function, kept,
                                     [ir.Instance(i.name, {s: w for s, w in i.bindings.items() if s in kept})
                                      for i in t.instances]))
    named = set().union(*(weights_read(f) for f in out)) | {w for t in templates for i in t.instances
                                                            for w in i.bindings.values()}
    return ir.Module(module.stage, module.metadata, out, [w for w in module.weights if w.id in named], module.states,
                     templates)


class Graph:
    """A function's values, producers and readers."""

    def __init__(self, f):
        self.f, self.values = f, f.value_map()
        self.producer = {r: op for op in f.ops for r in op.results}
        self.readers = {}
        for op in f.ops:
            for o in op.operands:
                self.readers.setdefault(o, []).append(op)
        self.state_role = {p.value: p.role for p in f.args if p.state is not None}

    def made_by(self, v, kind):
        op = self.producer.get(v)
        return op if op is not None and op.kind == kind and op.composite is None else None

    def weight(self, v):
        value = self.values.get(v)
        return value is not None and value.weight is not None

    def scalar(self, v):
        """The number an inline scalar constant holds, or None."""
        value = self.values.get(v)
        if value is None or value.const is None or "inline" not in value.const or value.shape:
            return None
        return float(value.const["inline"])


def logits_of(g):
    """[(the op whose rows make a function's logits, the ops from it to them)]: the logits' own producer, or, where
    they are a chain of ops on every value alone (scalar constants aside, each value read once: a softcap), the op
    the chain starts from. A traced scalar may be broadcast first."""
    def constant(v):
        b = g.made_by(v, "mlx.Broadcast")
        return g.scalar(b.operands[0] if b is not None else v) is not None
    out = []
    for p in g.f.results:
        v, tail = p.value, []
        while p.role == "logits" and v in g.producer:
            op = g.producer[v]
            rows = [o for o in op.operands if not constant(o)]
            if op.kind not in POINTWISE or op.composite is not None or len(rows) != 1 or \
                    g.readers.get(rows[0]) != [op] or rows[0] not in g.producer:
                out.append((op, tail))
                break
            tail.insert(0, op)
            v = rows[0]
    return out


def subgraph(g, v, inputs):
    """The ops computing v from `inputs` and inline constants, as a function of them; None when v reads anything
    else (another argument, a weight or a composite)."""
    needed, stack = set(), [v]
    while stack:
        u = stack.pop()
        value = g.values[u]
        if u in inputs or (value.const is not None and value.weight is None):
            continue
        op = g.producer.get(u)
        if op is None or op.composite is not None:
            return None
        if op.id not in needed:
            needed.add(op.id)
            stack.extend(op.operands)
    ops = [op for op in g.f.ops if op.id in needed]
    used = {o for op in ops for o in (*op.operands, *op.results)} | set(inputs)
    return ir.Function("index", "block", [ir.Port(i) for i in inputs], [ir.Port(v)], [],
                       [g.values[u] for u in sorted(used)], ops)


def block_of(instance):
    """The block an instance `layer<i>` is, i."""
    return int(instance.name.removeprefix("layer"))


def owns(template, state):
    """Whether a state a template function's port names is each block's own. The function is its first instance's: the
    state of that block, `<kind>[i]` for block i, stands for every instance's own; another block's is that one state
    for all of them (a KV cache that several blocks read)."""
    return state.endswith(f"[{block_of(template.instances[0])}]")


def state_of(template, state, block):
    """The state that a template function's port names, for its instance `layer<block>`."""
    return f"{state.split('[')[0]}[{block}]" if owns(template, state) else state


def restated(module, changed):
    """The module's StateDecls with new shapes: `changed` maps a function name to {state name: shape} for the states
    its ports name, which each instance of a template reads as state_of says."""
    shapes = {}
    for name, states in changed.items():
        template = next((t for t in module.templates if t.function == name), None)
        for state, shape in states.items():
            for i in template.instances if template else [None]:
                shapes[state if i is None else state_of(template, state, block_of(i))] = tuple(shape)
    missing = sorted(set(shapes) - {s.name for s in module.states})
    if missing:
        raise ValueError(f"no state declarations for {', '.join(missing)}: a template's instances name blocks whose "
                         "states the module does not declare")
    return [dataclasses.replace(s, shape=shapes.get(s.name, tuple(s.shape))) for s in module.states]
