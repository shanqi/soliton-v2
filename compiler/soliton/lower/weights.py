"""P5 `weights` (05-ir-and-passes.md, 08-weights.md): each weight's target encoding, by fidelity mode.

- `exact`: an MLX affine weight keeps its codes, scales and biases (target `exact`); the projections compute it
  through the grouped-conv decomposition when P6 lowers them. Every other weight is fp16.
- `fp16`: every weight is fp16. An affine weight's constant becomes the dense (O, I) matrix it stands for, so the
  projections reading them drop their bits and group size.
- `lut4-gN` (N = 8, 16 or 32): an MLX affine weight of at least MIN_ROWS output channels that split into tables of N
  is palettized (target `lut4-gN`): its constant becomes the (O, I) uint4 indices of its decoded matrix into one
  16-entry fp16 table per N output channels, which P6 lowers as a plain 1×1 conv's kernel. Every other weight is fp16
  (an affine one decoded to its dense matrix), such as a DeltaNet's gate projections, one row per value head (48 in
  the 27B, 16 in the 0.8B): a negligible share of the bytes.

bind() gives the interpreter each weight's data in its encoding. `exact` keeps the affine weights as stored and
rounds the others to fp16, which holds a bfloat16 value exactly unless it is below fp16's normal range or above its
largest (65504); `fp16` also rounds the decoded projections; `lut4-gN` palettizes them (soliton.quant.palettize),
weighted by calibration statistics when given. Each is judged by a budget. Only projections read an affine weight
once it is decoded: anything else (an embedding table, say) is refused."""
from soliton import ir, quant
from soliton.ir import views

from .rewrite import consistent, stamp

PASS = "P5"
LUTS = ("lut4-g8", "lut4-g16", "lut4-g32")
MODES = ("exact", "fp16", *LUTS)
MIN_ROWS = 64                   # a projection of fewer output channels stays fp16 in the lut modes
PROJECTIONS = ("soliton.linear", "soliton.lm_head", "soliton.glu_mlp")


def _target(ref, mode):
    affine = ref.source_format["kind"] == "affine"
    if mode == "exact" and affine:
        return "exact"
    if mode in LUTS and affine and ref.shape[0] >= MIN_ROWS and ref.shape[0] % views.lut_encoding(mode)[1] == 0:
        return mode
    return "fp16"


def _decoded(f, refs):
    """f with each affine weight constant that is not `exact` declared as the (O, I) matrix it stands for (fp16, or a
    palettized one's uint4 indices), and the projections that read them without their bits and group size."""
    decoded = {}
    values = []
    for v in f.values:
        ref = refs.get(v.weight)
        if ref is not None and ref.source_format["kind"] == "affine" and ref.target_encoding != "exact":
            o, words = v.shape
            lut = views.lut_encoding(ref.target_encoding)
            v = ir.Value(v.id, (o, words * 32 // ref.source_format["bits"]), f"uint{lut[0]}" if lut else "fp16",
                         v.layout, v.role, v.const)
            decoded[v.id] = ref
        values.append(v)
    ops = []
    for op in f.ops:
        if decoded.keys() & set(op.operands):
            if op.kind not in PROJECTIONS:
                raise ValueError(f"{f.name}: op {op.id} ({op.kind}) reads affine weight {op.operands} that only a "
                                 "projection can read once it is decoded; raise the module (P2) first")
            op = stamp(ir.Op(op.id, op.kind, op.operands, op.results,
                             {k: v for k, v in op.attrs.items() if k not in ("bits", "group_size")}, op.provenance,
                             op.composite), PASS)
        ops.append(op)
    return ir.Function(f.name, f.entry, f.args, f.results, f.states, values, ops, f.regions)


def run(module, mode="exact"):
    """P5 over the module for fidelity mode `mode`; ValueError for a mode, or an MLX affine bit width (MLX also has 2,
    3, 5 and 6 bits), the pass does not encode."""
    if mode not in MODES:
        raise ValueError(f"fidelity mode {mode!r} has no weights pass (Soliton has {', '.join(MODES)})")
    odd = sorted({w.source_format["bits"] for w in module.weights if w.source_format["kind"] == "affine"} -
                 set(quant.AFFINE_BITS))
    if odd:
        raise ValueError(f"MLX affine weights of {', '.join(map(str, odd))} bits: the {mode} encoding takes "
                         f"{' and '.join(map(str, quant.AFFINE_BITS))}")
    weights = [ir.WeightRef(w.id, w.path, w.shape, w.source_format, _target(w, mode), w.content_hash)
               for w in module.weights]
    refs = {w.id: w for w in weights}
    out = ir.Module(module.stage, module.metadata, module.functions, weights, module.states, module.templates)
    return consistent(out, [_decoded(f, refs) for f in module.functions])


def bind(module, store, importance=None):
    """{weight id: data} in each weight's target encoding, for the interpreter, a palettized weight as
    views.Palettized. `importance` maps weight paths to the mean squares of their input channels over calibration
    inputs, which a palettized weight's tables are weighted by (soliton.quant.palettize); without it the tables weigh
    every value alike. ValueError when it has no entry for a palettized weight."""
    out = {}
    for w in module.weights:
        lut = views.lut_encoding(w.target_encoding)
        if lut and importance is not None and w.path not in importance:
            raise ValueError(f"the calibration statistics have no entry for {w.path}, which {w.target_encoding} "
                             "palettizes")
        data = quant.encode(store.load(w.path), w.source_format, w.target_encoding,
                            importance[w.path] if lut and importance is not None else None)
        out[w.id] = views.Palettized(*data) if lut else data
    return out
