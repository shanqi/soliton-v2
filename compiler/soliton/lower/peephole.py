"""Layout clean-up after the lowering passes (05-ir-and-passes.md: zero transposes inside regions): a chain of
transposes and reshapes (`ne.*` or `mlx.*`) whose net effect keeps the elements in order is one `ne.reshape`, and
one that ends where it started is nothing. P6, P7 and P8b leave such chains where a value crosses from one layout to
another and back (a bridge out for an op a later pass owned, and in again for its readers). Casts in a chain (the
model's own `AsType`, or a pass's `soliton.cast`) move no element, so they go first, in their order, and the moves
collapse after them.

A chain is tracked as a strided view of its source: (size, stride) per axis over the source's elements in order. A
transpose permutes the axes; a reshape splits axes, or merges adjacent ones when the view is contiguous across them;
a merge the view cannot express ends the chain. The chain's end keeps the elements in order when its non-unit axes
have row-major strides. The check is exact."""
from soliton import ir

from .rewrite import consistent, stamp, substitute

PASS = "P6"
MOVES = {"ne.transpose", "mlx.Transpose", "ne.reshape", "mlx.Reshape"}
CASTS = {"mlx.AsType", "soliton.cast"}


def _contiguous(shape):
    strides, step = [], 1
    for d in reversed(shape):
        strides.append(step)
        step *= d
    return list(reversed(strides))


def _reshape(view, shape):
    """The strided view after a reshape to `shape`, or None when the view cannot express it without a copy."""
    axes = [(n, s) for n, s in view if n != 1]
    out = []
    for d in shape:
        if d == 1:
            out.append((1, 0))
            continue
        need = d
        parts = []
        while need > 1:
            if not axes:
                return None
            n, s = axes.pop(0)
            if n <= need:
                if need % n:
                    return None
                parts.append((n, s))
                need //= n
            else:
                if n % need:
                    return None
                parts.append((need, s * (n // need)))
                axes.insert(0, (n // need, s))
                need = 1
        for (_, s1), (n2, s2) in zip(parts, parts[1:], strict=False):
            if s1 != n2 * s2:
                return None
        out.append((d, parts[-1][1]) if parts else (d, 0))
    return out if not axes else None


def _step(view, op):
    if op.kind in ("ne.transpose", "mlx.Transpose"):
        perm = op.attrs.get("perm", op.attrs.get("axes"))
        return [view[p] for p in perm]
    return view


def _in_order(values, chain):
    """Whether the chain of moves keeps its source's elements in order (None when the view cannot follow it)."""
    shape = tuple(values[chain[0].operands[0]].shape)
    view = [(n, st) for n, st in zip(shape, _contiguous(shape), strict=True)]
    for step in chain:
        if step.kind in CASTS:
            continue
        view = _reshape(view, values[step.results[0]].shape) if step.kind in ("ne.reshape", "mlx.Reshape") else \
            _step(view, step)
        if view is None:
            return False
    live = [(n, st) for n, st in view if n != 1]
    return [st for _, st in live] == _contiguous([n for n, _ in live])


def _gains(chain):
    """Whether collapsing the chain removes a move: it holds a transpose, or more than one move."""
    moves = [step for step in chain if step.kind in MOVES]
    return len(moves) > 1 or any("ranspose" in step.kind for step in moves)


def run_function(f):
    values = f.value_map()
    producer = {r: op for op in f.ops for r in op.results}
    readers = {}
    for op in f.ops:
        for o in op.operands:
            readers.setdefault(o, []).append(op)
    replaced, ops, added = {}, [], []
    for op in f.ops:
        if op.kind not in MOVES | CASTS or len(op.operands) != 1:
            ops.append(op)
            continue
        chain, source = [op], op.operands[0]          # the moves and casts back to the first value read elsewhere too
        while source in producer and producer[source].kind in MOVES | CASTS and len(readers.get(source, [])) == 1:
            chain.insert(0, producer[source])
            source = producer[source].operands[0]
        start = next((i for i in range(len(chain)) if _gains(chain[i:]) and _in_order(values, chain[i:])), None)
        if start is None:
            ops.append(op)
            continue
        source, out = chain[start].operands[0], values[op.results[0]]
        casts = [step for step in chain[start:] if step.kind in CASTS]
        shape, layout = tuple(values[source].shape), values[source].layout
        reshape = tuple(out.shape) != shape
        for k, step in enumerate(casts):              # on the source's shape, in the chain's order
            last = k == len(casts) - 1 and not reshape
            result = op.results[0] if last else f"{op.id}.cast{k}"
            if not last:
                added.append(ir.Value(result, shape, step.attrs["dtype"], layout))
            ops.append(stamp(ir.Op(op.id if last else f"{op.id}.cast{k}", step.kind, [source], [result], step.attrs,
                                   step.provenance), PASS))
            source = result
        if reshape:
            ops.append(stamp(ir.Op(op.id, "ne.reshape", [source], op.results, {"shape": list(out.shape)},
                                   op.provenance), PASS))
        elif not casts:
            replaced[op.results[0]] = source
    return substitute(ir.Function(f.name, f.entry, f.args, f.results, f.states, [*f.values, *added], f.ops,
                                  f.regions), ops, replaced)


def run(module):
    """The clean-up over every function of the module but the composites' reference functions."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    return consistent(module, [f if f.name in references else run_function(f) for f in module.functions])
