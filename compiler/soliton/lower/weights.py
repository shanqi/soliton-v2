"""P5 `weights` (05-ir-and-passes.md, 08-weights.md): each weight's target encoding, by fidelity mode.

- `exact`: an MLX affine weight keeps its codes, scales and biases (target `exact`); the projections compute it
  through the grouped-conv decomposition when P6 lowers them. Every other weight is fp16.
- `fp16`: every weight is fp16. An affine weight's constant becomes the dense (O, I) matrix it stands for, so the
  projections reading it drop their bits and group size.

bind() gives the interpreter each weight's data in its encoding. `exact` keeps the affine weights as stored and
rounds the others to fp16, which holds a bfloat16 value exactly unless it is below fp16's normal range or above its
largest (65504); `fp16` also rounds the decoded projections. Both are judged by a budget. Only projections read an
affine weight once fp16 makes it dense: anything else (an embedding table, say) is refused."""
from soliton import ir, quant

from .rewrite import consistent, stamp

PASS = "P5"
MODES = ("exact", "fp16")
PROJECTIONS = ("soliton.linear", "soliton.lm_head", "soliton.glu_mlp")


def _target(ref, mode):
    return "exact" if mode == "exact" and ref.source_format["kind"] == "affine" else "fp16"


def _dense(f, refs):
    """f with each affine weight constant (target fp16) declared as the dense fp16 matrix it stands for, and the
    projections that read them without their bits and group size."""
    decoded = {}
    values = []
    for v in f.values:
        ref = refs.get(v.weight)
        if ref is not None and ref.source_format["kind"] == "affine" and ref.target_encoding == "fp16":
            o, words = v.shape
            v = ir.Value(v.id, (o, words * 32 // ref.source_format["bits"]), "fp16", v.layout, v.role, v.const)
            decoded[v.id] = ref
        values.append(v)
    ops = []
    for op in f.ops:
        if decoded.keys() & set(op.operands):
            if op.kind not in PROJECTIONS:
                raise ValueError(f"{f.name}: op {op.id} ({op.kind}) reads affine weight {op.operands} that only a "
                                 "projection can read once it is dense; raise the module (P2) first")
            op = stamp(ir.Op(op.id, op.kind, op.operands, op.results,
                             {k: v for k, v in op.attrs.items() if k not in ("bits", "group_size")}, op.provenance,
                             op.composite), PASS)
        ops.append(op)
    return ir.Function(f.name, f.entry, f.args, f.results, f.states, values, ops, f.regions)


def run(module, mode="exact"):
    """P5 over the module for fidelity mode `mode`; ValueError for a mode, or an MLX affine bit width (MLX also has 2,
    3, 5 and 6 bits), the pass does not encode."""
    if mode not in MODES:
        raise ValueError(f"fidelity mode {mode!r} has no weights pass yet (M1 has {', '.join(MODES)})")
    odd = sorted({w.source_format["bits"] for w in module.weights if w.source_format["kind"] == "affine"} -
                 set(quant.AFFINE_BITS))
    if odd:
        raise ValueError(f"MLX affine weights of {', '.join(map(str, odd))} bits: the {mode} encoding takes "
                         f"{' and '.join(map(str, quant.AFFINE_BITS))}")
    weights = [ir.WeightRef(w.id, w.path, w.shape, w.source_format, _target(w, mode), w.content_hash)
               for w in module.weights]
    refs = {w.id: w for w in weights}
    out = ir.Module(module.stage, module.metadata, module.functions, weights, module.states, module.templates)
    return consistent(out, [_dense(f, refs) for f in module.functions])


def bind(module, store):
    """{weight id: data} in each weight's target encoding, for the interpreter."""
    return {w.id: quant.encode(store.load(w.path), w.source_format, w.target_encoding) for w in module.weights}
