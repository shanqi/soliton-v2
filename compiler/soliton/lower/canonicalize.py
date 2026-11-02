"""P1 `canonicalize` (05-ir-and-passes.md): exact clean-ups of a traced function, repeated until nothing changes.

- Ops that change nothing go: a reshape, broadcast, cast or materializing `Full` to the shape and dtype it already
  has, and a transpose by the identity permutation.
- A broadcast read only by elementwise ops goes when they broadcast it themselves to the same result.
- A cast of a cast collapses when the first one widens exactly (bf16 or fp16 to fp32): rounding once at the second
  is what the pair did.
- A reshape of a reshape becomes one reshape.
- Common subexpressions merge: equal ops over equal operands.
- Dead ops and values go; a template keeps only the weight slots its function still reads.

Every rewrite computes the same values in MLX's arithmetic, so the check is exact. One caveat: the interpreter holds a
bfloat16- or fp16-declared value in float32 until a cast rounds it, so it sees a removed same-dtype cast, or a
collapsed bf16 → fp32 → bf16 round trip of a value no cast produced, as a lost rounding. MLX traces neither, and
every traced entry point (float32 and bfloat16) is exact under the pass."""
import json

from soliton import ir

from .rewrite import consistent, stamp, substitute

PASS = "P1"
ELEMENTWISE = {f"mlx.{k}" for k in ("Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum", "LogAddExp",
                                     "Power", "Equal", "NotEqual", "Greater", "GreaterEqual", "Less", "LessEqual",
                                     "Select")}
EXACT_WIDENING = {("bf16", "fp32"), ("fp16", "fp32")}


def _identity(op, values):
    """The operand an op passes through unchanged, or None."""
    if not op.operands or op.composite is not None or len(op.results) != 1:
        return None
    x, out = values[op.operands[0]], values[op.results[0]]
    same = tuple(x.shape) == tuple(out.shape) and x.dtype == out.dtype
    if op.kind in ("mlx.Reshape", "mlx.Broadcast", "mlx.AsType", "mlx.Full", "mlx.Squeeze", "mlx.ExpandDims",
                   "mlx.Flatten", "mlx.Unflatten") and same and len(op.operands) == 1:
        return op.operands[0]
    if op.kind == "mlx.Transpose" and same and list(op.attrs["axes"]) == list(range(len(x.shape))):
        return op.operands[0]
    return None


def _shape_with(consumer, operand, replacement, values):
    """The consumer's result type with `operand` read as `replacement`, or None when its rule refuses it."""
    operands = [values[replacement] if o == operand else values[o] for o in consumer.operands]
    try:
        return ir.infer(consumer.kind, operands, consumer.attrs)
    except ir.TypeRuleError:
        return None


def _rewrite(f):
    """One sweep of the rewrites; returns the new function and whether anything changed."""
    values, replaced, ops, changed = f.value_map(), {}, [], False
    readers = {}
    for op in f.ops:
        for o in op.operands:
            readers.setdefault(o, []).append(op)
    outputs = {p.value for p in f.results}
    producer = {r: op for op in f.ops for r in op.results}
    seen, widened = {}, set()          # widened: consumers already reading a broadcast's input in this sweep

    def read(v):
        while v in replaced:
            v = replaced[v]
        return v

    for op in f.ops:
        op = op if not any(o in replaced for o in op.operands) else ir.Op(
            op.id, op.kind, [read(o) for o in op.operands], op.results, op.attrs, op.provenance, op.composite)
        through = _identity(op, values)
        if through is not None:
            replaced[op.results[0]] = through
            changed = True
            continue
        if op.kind == "mlx.Broadcast" and op.results[0] not in outputs:
            users = readers.get(op.results[0], [])
            if users and not widened.intersection(u.id for u in users) and all(
                    u.kind in ELEMENTWISE and _shape_with(u, op.results[0], op.operands[0], values) ==
                    [(tuple(values[r].shape), values[r].dtype) for r in u.results] for u in users):
                replaced[op.results[0]] = op.operands[0]
                widened.update(u.id for u in users)
                changed = True
                continue
        if op.kind == "mlx.AsType":
            inner = producer.get(op.operands[0])
            if inner is not None and inner.kind == "mlx.AsType" and inner.composite is None:
                source = values[inner.operands[0]]
                if (source.dtype, values[op.operands[0]].dtype) in EXACT_WIDENING:
                    op = stamp(ir.Op(op.id, op.kind, [inner.operands[0]], op.results, op.attrs, op.provenance), PASS)
                    changed = True
                    if source.dtype == values[op.results[0]].dtype:
                        replaced[op.results[0]] = inner.operands[0]
                        continue
        if op.kind == "mlx.Reshape":
            inner = producer.get(op.operands[0])
            if inner is not None and inner.kind == "mlx.Reshape":
                op = stamp(ir.Op(op.id, op.kind, [inner.operands[0]], op.results, op.attrs, op.provenance), PASS)
                changed = True
        key = json.dumps([op.kind, op.operands, op.attrs, op.composite], sort_keys=True, default=str)
        if key in seen and len(seen[key].results) == len(op.results):
            for mine, theirs in zip(op.results, seen[key].results, strict=True):
                replaced[mine] = theirs
            changed = True
            continue
        seen[key] = op
        ops.append(op)
        producer.update({r: op for r in op.results})
    new = substitute(f, ops, replaced)
    return new, changed or len(new.ops) != len(f.ops)


def canonicalize_function(f):
    while True:
        f, changed = _rewrite(f)
        if not changed:
            return f


def run(module):
    """P1 over every function of the module."""
    return consistent(module, [canonicalize_function(f) for f in module.functions])
