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
- `int8-pc`: an MLX affine weight of at least MIN_ROWS output channels is scaled per row (target `int8-pc`): its
  constant becomes the (O, I) int8 codes of its decoded matrix, one fp16 scale per output channel, which P6 lowers as
  a plain 1×1 conv's kernel. Every other weight is fp16, as in the lut modes.
- `lut4-g16-pc`: as `lut4-g16`, with an fp16 scale per output channel (target `lut4-g16-pc`), which P6 multiplies the
  conv's rows by. Each weight keeps the bits it is stored with: an MLX affine weight of 2 bits takes tables of 4 entries
  (target `lut2-g16-pc`, uint2 indices), and one of 8 bits is scaled per row (target `int8-pc`). A weight stored with a
  scale per output channel, as quantization-aware training per channel leaves it, keeps its values. `most` caps the
  bits: at 4 an MLX affine weight of 8 bits is palettized too.

`int8` selectors make the weights they choose `int8-pc` in any mode, whatever their size; the module is then `mixed`,
which the bundle reads from its weights' encodings. INT8_SELECTORS: `lm_head`, the weight of the projection that makes
a function's logits (the one P6 shards). A chosen weight must be an MLX affine one.

bind() gives the interpreter each weight's data in its encoding. `exact` keeps the affine weights as stored and
rounds the others to fp16, which holds a bfloat16 value exactly unless it is below fp16's normal range or above its
largest (65504); `fp16` also rounds the decoded projections; `lut4-gN` palettizes them (soliton.quant.palettize),
weighted by calibration statistics when given; `int8-pc` scales their rows (soliton.quant.scale_rows). Each is judged
by a budget. Only projections read an affine weight once it is decoded: anything else (an embedding table, say) is
refused."""
from soliton import ir, quant
from soliton.ir import views

from .rewrite import Graph, consistent, logits_of, stamp

PASS = "P5"
LUTS = ("lut4-g8", "lut4-g16", "lut4-g32", "lut4-g16-pc")
BY_BITS = {2: "lut2-g16-pc", 4: "lut4-g16-pc", 8: views.SCALED}   # lut4-g16-pc's encodings, by a weight's own bits
SCALED = views.SCALED           # int8-pc
MODES = ("exact", "fp16", *LUTS, SCALED)
MIN_ROWS = 64                   # a projection of fewer output channels stays fp16 in the lut and int8-pc modes
PROJECTIONS = ("soliton.linear", "soliton.lm_head", "soliton.glu_mlp")
HEAD = "lm_head"
INT8_SELECTORS = (HEAD,)


def _target(ref, mode, most=8):
    affine = ref.source_format["kind"] == "affine"
    if mode == "exact" and affine:
        return "exact"
    if views.lut_scaled(mode) and affine:
        mode = BY_BITS[min(ref.source_format["bits"], most)]
    lut = views.lut_encoding(mode)
    if lut and affine and ref.shape[0] >= MIN_ROWS and ref.shape[0] % lut[1] == 0:
        return mode
    if mode == SCALED and affine and ref.shape[0] >= MIN_ROWS:
        return SCALED
    return "fp16"


def selected(module, selectors):
    """{weight id: the selector that chose it} in the module, traced or raised: `lm_head` chooses each weight that
    the op making a function's logits (before any softcap) reads. A selector may choose nothing in a module (the head
    is a module of its own).
    ValueError for a selector that is not one of INT8_SELECTORS."""
    unknown = [s for s in selectors if s not in INT8_SELECTORS]
    if unknown:
        raise ValueError(f"no int8 selector {unknown[0]!r} (Soliton has {', '.join(INT8_SELECTORS)})")
    chosen = {}
    if HEAD in selectors:
        for f in module.functions:
            g = Graph(f)
            for op, _ in logits_of(g):
                for o in op.operands:
                    if g.weight(o):
                        chosen.setdefault(g.values[o].weight, HEAD)
    return chosen


def _decoded(f, refs):
    """f with each affine weight constant that is not `exact` declared as the (O, I) matrix it stands for (fp16, a
    palettized one's uint4 or uint2 indices or a scaled one's int8 codes), and the projections that read them
    without their bits and group size."""
    decoded = {}
    values = []
    for v in f.values:
        ref = refs.get(v.weight)
        if ref is not None and ref.source_format["kind"] == "affine" and ref.target_encoding != "exact":
            o, words = v.shape
            lut = views.lut_encoding(ref.target_encoding)
            dtype = f"uint{lut[0]}" if lut else "int8" if ref.target_encoding == SCALED else "fp16"
            v = ir.Value(v.id, (o, words * 32 // ref.source_format["bits"]), dtype, v.layout, v.role, v.const)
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


def run(module, mode="exact", int8=(), most=8):
    """P5 over the module for fidelity mode `mode`, the weights the `int8` selectors choose (selected()) int8-pc,
    those of `lut4-g16-pc` in at most `most` bits (2, 4 or 8); ValueError for a mode, a selector, or an MLX affine
    bit width (MLX also has 3, 5 and 6 bits) the pass does not encode, or a chosen weight that is not an MLX
    affine one."""
    if mode not in MODES:
        raise ValueError(f"fidelity mode {mode!r} has no weights pass (Soliton has {', '.join(MODES)})")
    odd = sorted({w.source_format["bits"] for w in module.weights if w.source_format["kind"] == "affine"} -
                 set(quant.AFFINE_BITS))
    if odd:
        raise ValueError(f"MLX affine weights of {', '.join(map(str, odd))} bits: the {mode} encoding takes "
                         f"{', '.join(map(str, quant.AFFINE_BITS))}")
    chosen = selected(module, int8)
    for w in module.weights:
        if w.id in chosen and w.source_format["kind"] != "affine":
            raise ValueError(f"{chosen[w.id]} chooses {w.path}, which is {w.source_format['kind']}: int8-pc "
                             "re-encodes MLX affine weights")
    weights = [ir.WeightRef(w.id, w.path, w.shape, w.source_format, SCALED if w.id in chosen else
                            _target(w, mode, most), w.content_hash) for w in module.weights]
    refs = {w.id: w for w in weights}
    out = ir.Module(module.stage, module.metadata, module.functions, weights, module.states, module.templates)
    return consistent(out, [_decoded(f, refs) for f in module.functions])


def bind(module, store, importance=None):
    """{weight id: data} in each weight's target encoding, for the interpreter, a palettized weight as
    views.Palettized and a scaled one as views.Scaled. `importance` maps weight paths to the mean squares of their
    input channels over calibration inputs, which a palettized weight's tables are weighted by
    (soliton.quant.palettize); without it the tables weigh every value alike. ValueError when it has no entry for a
    palettized weight."""
    out = {}
    for w in module.weights:
        lut = views.lut_encoding(w.target_encoding)
        if lut and importance is not None and w.path not in importance:
            raise ValueError(f"the calibration statistics have no entry for {w.path}, which {w.target_encoding} "
                             "palettizes")
        data = quant.encode(store.load(w.path), w.source_format, w.target_encoding,
                            importance[w.path] if lut and importance is not None else None)
        out[w.id] = views.Palettized(*data) if lut else views.Scaled(*data) if w.target_encoding == SCALED else data
    return out
