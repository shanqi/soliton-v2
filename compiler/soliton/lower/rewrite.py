"""Rewriting helpers for the passes (05-ir-and-passes.md): a function's ops rebuilt with values replaced, dead ops and
values dropped, and a module's templates and weights kept consistent with the weight constants its functions still
read. Passes build new functions; they never edit the ones they were given."""
import copy

from soliton import ir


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
