"""P4 `numerics` (05-ir-and-passes.md; ADR-026): rewrites that keep a function's values in fp16's normal range before it
is lowered, without changing what it computes.

A Gated DeltaNet recurrence whose output feeds nothing but a gated RMSNorm (through moves) takes its v times a power
of two c, 2^8 unless asked otherwise, and the norm's ε times c². The recurrence is linear in (v, state), so its output
and its next state scale by c, and the norm returns the same values; the recurrent state then holds c·S. The Neural
Engine flushes fp16 subnormals (below 2^-14) to zero, where fast-decaying heads' states and outputs otherwise sit
(EXP-0017, EXP-0021). Powers of two scale exactly, so the check is exact up to float32 rounding, the states compared
through c."""
from soliton import ir

from .rewrite import Graph, consistent, stamp, substitute

PASS = "P4"
V_SCALE = 2.0 ** 8
MOVES = frozenset({"mlx.Reshape", "mlx.Transpose", "mlx.Flatten", "mlx.Unflatten", "mlx.ExpandDims", "mlx.Squeeze"})


def _norm_of(g, v):
    """The gated RMSNorm that takes v as its input through moves alone, each value read once; None otherwise."""
    while True:
        readers = g.readers.get(v, [])
        if len(readers) != 1 or v in {p.value for p in g.f.results}:
            return None
        op = readers[0]
        if op.kind == "soliton.gated_rms_norm" and op.operands[0] == v:
            return op
        if op.kind not in MOVES:
            return None
        v = op.results[0]


def run_function(f, scale):
    g = Graph(f)
    states = {p.value for p in f.args if p.state is not None}
    values, ops, norms = list(f.values), [], {}
    for op in f.ops:
        if op.kind == "soliton.gated_delta" and scale != 1.0 and op.operands[7] in states:
            norm = _norm_of(g, op.results[0])
            if norm is not None:
                v = g.values[op.operands[2]]
                c = ir.Value(f"{op.id}:v_scale", (), v.dtype, const={"inline": scale})
                scaled = ir.Value(f"{op.id}:v_scaled", tuple(v.shape), v.dtype, v.layout)
                values += [c, scaled]
                ops.append(stamp(ir.Op(f"{op.id}:v_scale.op", "mlx.Multiply", [v.id, c.id], [scaled.id], {},
                                       {"params": [], "passes": []}), PASS))
                operands = list(op.operands)
                operands[2] = scaled.id
                op = stamp(ir.Op(op.id, op.kind, operands, op.results, op.attrs, op.provenance, op.composite), PASS)
                norms[norm.id] = scale * scale
        elif op.id in norms:
            attrs = {**op.attrs, "eps": op.attrs["eps"] * norms[op.id]}
            op = stamp(ir.Op(op.id, op.kind, op.operands, op.results, attrs, op.provenance, op.composite), PASS)
        ops.append(op)
    return substitute(ir.Function(f.name, f.entry, f.args, f.results, f.states, values, ops, f.regions), ops, {})


def run(module, v_scale=V_SCALE):
    """P4 over every function of the module but the composites' reference functions."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    return consistent(module, [f if f.name in references else run_function(f, v_scale) for f in module.functions])
