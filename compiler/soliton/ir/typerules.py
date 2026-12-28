"""Type rules of the IR's ops (05-ir-and-passes.md: every op has a type rule and a reference implementation). A rule
maps the operands' shapes and dtypes and the op's attrs to the results' shapes and dtypes, and raises TypeRuleError for
operands the op does not take. Shapes may hold symbols ("T"); a dimension a rule cannot know, such as the sum of a
symbol and an integer, is None and matches any declared dimension.

Conventions: an MLX affine weight is one operand, its packed codes (uint32, LSB first; scales and biases travel with
the weight), so its input width is the last dimension times 32 / bits; Neural Engine ops (`ne.*`) take BC1S values
(B, C, 1, S) and dense or compressed constants whose storage dtype does not set the result's dtype."""
import math
import re

from .module import DTYPES

RULES = {}
FLOATS = ("fp16", "bf16", "fp32")
PACKED = "uint32"
PALETTIZED = ("uint2", "uint4")
SCALED = "int8"
MASKED = -40000.0          # the additive mask value of host-built masks (kb/neural-engine/attention.md)


class TypeRuleError(ValueError):
    """Operands or attrs that an op's type rule does not take."""


def rule(*kinds):
    def register(fn):
        for kind in kinds:
            RULES[kind] = fn
        return fn
    return register


def infer(kind, operands, attrs):
    """The results of an op of `kind` over `operands` (anything with `shape` and `dtype`, such as Values) and `attrs`,
    as a list of (shape, dtype)."""
    if kind not in RULES:
        raise TypeRuleError(f"{kind} has no type rule")
    return [(tuple(shape), dtype) for shape, dtype in RULES[kind](list(operands), attrs)]


def matches(declared, inferred):
    """Whether a declared shape agrees with an inferred one; None matches any dimension."""
    return len(declared) == len(inferred) and all(i is None or d == i for d, i in zip(declared, inferred, strict=True))


# ---------------------------------------------------------------------------------------------- helpers
def need(ok, message):
    if not ok:
        raise TypeRuleError(message)


def required(attrs, *names):
    missing = [n for n in names if n not in attrs]
    need(not missing, f"needs the {', '.join(missing)} attr{'s' if len(missing) > 1 else ''}")


def arity(xs, *counts):
    need(len(xs) in counts, f"takes {' or '.join(map(str, counts))} operands, not {len(xs)}")
    return xs


def axis_of(axis, rank):
    need(-rank <= axis < rank, f"axis {axis} is out of range for rank {rank}")
    return axis % rank


def rank_of(x, *ranks):
    need(len(x.shape) in ranks, f"needs rank {' or '.join(map(str, ranks))}, not shape {list(x.shape)}")


def known(*dims):
    return all(isinstance(d, int) for d in dims)


def size(dims):
    return math.prod(dims) if known(*dims) else None


def same(a, b, what):
    need(a is None or b is None or a == b, f"{what}: {a} against {b}")


def broadcast(*shapes):
    rank = max(map(len, shapes))
    out = []
    for dims in zip(*((1,) * (rank - len(s)) + tuple(s) for s in shapes), strict=True):
        sizes = {d for d in dims if d != 1}
        need(len(sizes) <= 1, "shapes " + " and ".join(str(list(s)) for s in shapes) + " do not broadcast")
        out.append(sizes.pop() if sizes else 1)
    return tuple(out)


def promote(*dtypes):
    """MLX's promotion: bool yields to every type and integers to floats; fp16 with bf16 gives fp32."""
    kinds = set(dtypes) - {"bool"} or {"bool"}
    floats = kinds & set(FLOATS)
    if floats:
        return floats.pop() if len(floats) == 1 else "fp32"
    if len(kinds) == 1:
        return kinds.pop()
    if all(d.startswith("uint") for d in kinds):
        return max(kinds, key=lambda d: int(d[4:]))
    return f"int{min(32, max(2 * int(d[4:]) if d.startswith('uint') else int(d[3:]) for d in kinds))}"


def is_float(x):
    return x.dtype in FLOATS


def scalar(x, what):
    need(size(x.shape) == 1 and not is_float(x), f"{what} must be one integer, not {x.dtype} {list(x.shape)}")


def matrix(w, attrs, what="weight"):
    """(out, in) of a projection weight: dense (O, I), MLX affine codes (O, I * bits / 32) uint32, a palettized
    weight's indices (O, I) uint4 or uint2, each standing for its row's table entry (P5's lut modes), or a scaled
    weight's codes (O, I) int8, each standing for itself times its row's scale (P5's int8-pc)."""
    rank_of(w, 2)
    if w.dtype == PACKED:
        need("bits" in attrs and "group_size" in attrs, f"an affine {what} needs the bits and group_size attrs")
        return w.shape[0], w.shape[1] * 32 // attrs["bits"] if known(w.shape[1]) else None
    need(is_float(w) or w.dtype in (*PALETTIZED, SCALED), f"{what} must be float, affine codes, palettized indices or "
                                                         f"scaled codes, not {w.dtype}")
    return tuple(w.shape)


def projected(shape, w, attrs, what="weight"):
    out, width = matrix(w, attrs, what)
    same(shape[-1], width, f"input width against {what}")
    return (*shape[:-1], out)


def reshaped(source, shape):
    shape = list(shape)
    if -1 in shape:
        need(shape.count(-1) == 1, f"shape {shape} has more than one -1")
        rest, total = size([d for d in shape if d != -1]), size(source)
        if rest is not None and total is not None:
            need(rest > 0 and total % rest == 0, f"cannot reshape {list(source)} to {shape}")
        shape[shape.index(-1)] = total // rest if rest is not None and total is not None else None
    elif known(*shape, *source):
        need(size(shape) == size(source), f"cannot reshape {list(source)} to {shape}")
    return tuple(shape)


def recorded_slice(a, b, s):
    """The Python slice of a start, stop and stride as MLX records them: MLX has normalized them once, so a
    negative start under a negative stride is past the start of the axis, an empty slice."""
    return slice(0, 0) if s < 0 and a < 0 else slice(a, b, s)


def sliced(shape, start, stop, strides, recorded=True):
    """Slice lengths of MLX's recorded arguments (or, not `recorded`, of Python's slices); over a symbolic axis only
    a forward slice with non-negative bounds has a known length."""
    need(len(start) == len(stop) == len(strides) == len(shape), "start, stop and strides need one entry per axis")
    out = []
    for d, a, b, s in zip(shape, start, stop, strides, strict=True):
        need(s != 0, "a slice stride is 0")
        if known(d, a, b, s):
            out.append(len(range(*(recorded_slice(a, b, s) if recorded else slice(a, b, s)).indices(d))))
        else:
            out.append(max(0, (b - a + s - 1) // s) if known(a, b, s) and a >= 0 and b >= 0 and s > 0 else None)
    return tuple(out)


def reduced(shape, axes, keepdims):
    axes = {axis_of(a, len(shape)) for a in axes}
    return tuple(1 if i in axes else d for i, d in enumerate(shape) if keepdims or i not in axes)


# ---------------------------------------------------------------------------------------------- mlx.* (traced)
BINARY = ("Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum", "LogAddExp", "Power")
COMPARE = ("Equal", "NotEqual", "Greater", "GreaterEqual", "Less", "LessEqual")
UNARY = ("Negative", "Abs", "Square", "Exp", "Log", "Sqrt", "Rsqrt", "Sigmoid", "Sin", "Cos", "Tanh")


@rule(*(f"mlx.{k}" for k in BINARY), "soliton.residual_add")
def binary(xs, attrs):
    a, b = arity(xs, 2)
    return [(broadcast(a.shape, b.shape), promote(a.dtype, b.dtype))]


def weak(x):
    """A scalar constant of the lowered tiers: like a Python scalar in MLX, it takes the other operand's dtype, so a
    pass states its constants at full precision and P4 picks the device's."""
    return not x.shape and getattr(x, "const", None) is not None and "inline" in x.const


@rule(*(f"ne.{k}" for k in ("add", "sub", "mul", "real_div", "maximum", "minimum")))
def ne_binary(xs, attrs):
    a, b = arity(xs, 2)
    dtypes = [x.dtype for x in (a, b) if not weak(x)] or [a.dtype, b.dtype]
    return [(broadcast(a.shape, b.shape), promote(*dtypes))]


@rule(*(f"mlx.{k}" for k in COMPARE))
def compare(xs, attrs):
    a, b = arity(xs, 2)
    return [(broadcast(a.shape, b.shape), "bool")]


@rule(*(f"mlx.{k}" for k in UNARY), *(f"ne.{k}" for k in ("exp", "log", "sqrt", "rsqrt", "sigmoid", "silu", "tanh")),
      "mlx.Softmax", "soliton.kv_read", "soliton.state_write", "ne.overwrite_state")
def unary(xs, attrs):
    (x,) = arity(xs, 1)
    return [(x.shape, x.dtype)]


@rule("soliton.l2_norm")
def l2_norm(xs, attrs):
    (x,) = arity(xs, 1)
    required(attrs, "eps")
    return [(x.shape, x.dtype)]


@rule("mlx.Select")
def select(xs, attrs):
    c, a, b = arity(xs, 3)
    return [(broadcast(c.shape, a.shape, b.shape), promote(a.dtype, b.dtype))]


@rule("mlx.AsType", "soliton.cast")
def as_type(xs, attrs):
    (x,) = arity(xs, 1)
    need(attrs["dtype"] in DTYPES, f"casts to unknown dtype {attrs['dtype']!r}")
    return [(x.shape, attrs["dtype"])]


@rule("mlx.Reshape", "ne.reshape")
def reshape(xs, attrs):
    (x,) = arity(xs, 1)
    return [(reshaped(x.shape, attrs["shape"]), x.dtype)]


def permuted(x, axes):
    need(sorted(axis_of(a, len(x.shape)) for a in axes) == list(range(len(x.shape))), f"{axes} is not a permutation")
    return [(tuple(x.shape[a] for a in axes), x.dtype)]


@rule("mlx.Transpose")
def transpose(xs, attrs):
    (x,) = arity(xs, 1)
    return permuted(x, attrs["axes"])


@rule("ne.transpose")
def ne_transpose(xs, attrs):
    (x,) = arity(xs, 1)
    return permuted(x, attrs["perm"])


@rule("mlx.Squeeze")
def squeeze(xs, attrs):
    (x,) = arity(xs, 1)
    axes = {axis_of(a, len(x.shape)) for a in attrs["axes"]}
    need(all(x.shape[a] == 1 for a in axes), f"squeezes axes {sorted(axes)} of {list(x.shape)}, not all 1")
    return [(tuple(d for i, d in enumerate(x.shape) if i not in axes), x.dtype)]


@rule("mlx.ExpandDims")
def expand_dims(xs, attrs):
    (x,) = arity(xs, 1)
    rank = len(x.shape) + len(attrs["axes"])
    axes = {axis_of(a, rank) for a in attrs["axes"]}
    need(len(axes) == len(attrs["axes"]), f"axes {attrs['axes']} repeat an axis")
    dims = iter(x.shape)
    return [(tuple(1 if i in axes else next(dims) for i in range(rank)), x.dtype)]


@rule("mlx.Broadcast")
def broadcast_to(xs, attrs):
    (x,) = arity(xs, 1)
    shape = tuple(attrs["shape"])
    need(broadcast(x.shape, shape) == shape, f"cannot broadcast {list(x.shape)} to {list(shape)}")
    return [(shape, x.dtype)]


@rule("mlx.Full")
def full(xs, attrs):
    (x,) = arity(xs, 1)
    shape = tuple(attrs["shape"])
    need(broadcast(x.shape, shape) == shape, f"cannot fill {list(shape)} from {list(x.shape)}")
    return [(shape, attrs.get("dtype", x.dtype))]


@rule("mlx.Arange")
def arange(xs, attrs):
    arity(xs, 0)
    start, stop, step = attrs["start"], attrs["stop"], attrs.get("step", 1)
    return [((max(0, math.ceil((stop - start) / step)),), attrs["dtype"])]


@rule("mlx.Flatten")
def flatten(xs, attrs):
    (x,) = arity(xs, 1)
    a, b = axis_of(attrs["start_axis"], len(x.shape)), axis_of(attrs["end_axis"], len(x.shape))
    return [((*x.shape[:a], size(x.shape[a:b + 1]), *x.shape[b + 1:]), x.dtype)]


@rule("mlx.Unflatten")
def unflatten(xs, attrs):
    (x,) = arity(xs, 1)
    a = axis_of(attrs["axis"], len(x.shape))
    return [((*x.shape[:a], *reshaped((x.shape[a],), attrs["shape"]), *x.shape[a + 1:]), x.dtype)]


@rule("mlx.Concatenate", "ne.concat")
def concatenate(xs, attrs):
    need(len(xs) >= 1, "takes at least one operand")
    rank = len(xs[0].shape)
    a = axis_of(attrs["axis"], rank)
    for x in xs:
        need(len(x.shape) == rank, "operands differ in rank")
        for i in range(rank):
            if i != a:
                same(x.shape[i], xs[0].shape[i], f"axis {i} of the operands")
    dims = [x.shape[a] for x in xs]
    total = dims[0] if len(dims) == 1 else sum(dims) if known(*dims) else None
    return [((*xs[0].shape[:a], total, *xs[0].shape[a + 1:]), promote(*(x.dtype for x in xs)))]


@rule("mlx.Slice")
def slice_(xs, attrs):
    (x,) = arity(xs, 1)
    return [(sliced(x.shape, attrs["start"], attrs["stop"], attrs["strides"]), x.dtype)]


@rule("ne.slice")
def ne_slice(xs, attrs):
    (x,) = arity(xs, 1)
    strides = attrs.get("stride", [1] * len(x.shape))
    return [(sliced(x.shape, attrs["begin"], attrs["end"], strides, recorded=False), x.dtype)]


@rule("mlx.Split")
def split(xs, attrs):
    (x,) = arity(xs, 1)
    a = axis_of(attrs["axis"], len(x.shape))
    need(known(x.shape[a]), "splits a symbolic axis")
    bounds = [0, *attrs["indices"], x.shape[a]]
    need(bounds == sorted(bounds), f"split indices {attrs['indices']} are not increasing within {x.shape[a]}")
    return [((*x.shape[:a], hi - lo, *x.shape[a + 1:]), x.dtype) for lo, hi in zip(bounds, bounds[1:], strict=False)]


@rule("mlx.SliceUpdate")
def slice_update(xs, attrs):
    src, upd = arity(xs, 2)
    region = sliced(src.shape, attrs["start"], attrs["stop"], attrs["strides"])
    need(matches(upd.shape, region), f"update {list(upd.shape)} does not fill the slice {list(region)}")
    return [(src.shape, src.dtype)]


@rule("mlx.DynamicSlice")
def dynamic_slice(xs, attrs):
    src, start = arity(xs, 2)
    need(not is_float(start), "the start must be integers")
    need(len(attrs["slice_size"]) == len(src.shape), "slice_size needs one entry per axis")
    return [(tuple(attrs["slice_size"]), src.dtype)]


@rule("mlx.DynamicSliceUpdate")
def dynamic_slice_update(xs, attrs):
    src, upd, start = arity(xs, 3)
    need(not is_float(start), "the start must be integers")
    need(len(upd.shape) == len(src.shape), "the update and the source differ in rank")
    axes = {axis_of(a, len(src.shape)) for a in attrs["axes"]}
    for i, (s, u) in enumerate(zip(src.shape, upd.shape, strict=True)):
        if i not in axes:
            same(u, s, f"axis {i} of the update")
    return [(src.shape, src.dtype)]


@rule("mlx.GatherAxis")
def gather_axis(xs, attrs):
    src, idx = arity(xs, 2)
    need(len(idx.shape) == len(src.shape) and not is_float(idx), "indices need the source's rank and integers")
    axis_of(attrs["axis"], len(src.shape))
    return [(idx.shape, src.dtype)]


@rule("mlx.Matmul")
def matmul(xs, attrs):
    a, b = arity(xs, 2)
    need(len(a.shape) >= 2 and len(b.shape) >= 2, "matmul needs rank 2 or more")
    same(a.shape[-1], b.shape[-2], "inner dimensions")
    return [((*broadcast(a.shape[:-2], b.shape[:-2]), a.shape[-2], b.shape[-1]), promote(a.dtype, b.dtype))]


@rule("mlx.QuantizedMatmul")
def quantized_matmul(xs, attrs):
    x, w = arity(xs, 2)
    need(w.dtype == PACKED, f"needs affine codes (uint32), not {w.dtype}")
    if attrs.get("transpose", True):
        return [(projected(x.shape, w, attrs), x.dtype)]
    rows, width = matrix(w, attrs)
    same(x.shape[-1], rows, "input width against the weight")
    return [((*x.shape[:-1], width), x.dtype)]


@rule("mlx.Reduce")
def reduce(xs, attrs):
    (x,) = arity(xs, 1)
    need(attrs.get("reduce_type") in ("sum", "max", "min", "prod"), f"reduces by {attrs.get('reduce_type')!r}")
    return [(reduced(x.shape, attrs["axes"], attrs.get("keepdims", True)), x.dtype)]


@rule("mlx.RMSNorm", "soliton.rms_norm")
def rms_norm(xs, attrs):
    """x, and optionally a weight: (D,), or the scalar MLX passes when the weight is None (normalize_qk)."""
    x, *w = arity(xs, 1, 2)
    required(attrs, "eps")
    if w:
        rank_of(w[0], 0, 1)
        if w[0].shape:
            same(w[0].shape[0], x.shape[-1], "norm weight against the input")
    return [(x.shape, x.dtype)]


def frequencies(attrs):
    """A rotary embedding's angles per position: `base`, for base^(-2i / dims), or `inverse_frequencies`, one number for
    each of the dims / 2 pairs (0 for a pair that does not rotate)."""
    given = attrs.get("inverse_frequencies")
    if given is None:
        required(attrs, "base")
    else:
        need("base" not in attrs, "has a base and inverse frequencies: one of the two gives the angles")
        need(len(given) * 2 == attrs["dims"], f"{len(given)} inverse frequencies for {attrs['dims']} dims")


@rule("mlx.RoPE")
def mlx_rope(xs, attrs):
    """MLX's op: with a third operand, the pairs' wavelengths over 2π (`freqs`) in place of the base."""
    x, offset, *freqs = arity(xs, 2, 3)
    required(attrs, "base")
    if freqs:
        need(matches(freqs[0].shape, (attrs["dims"] // 2,)), f"frequencies {list(freqs[0].shape)} for {attrs['dims']} "
                                                             "dims")
    return rope([x, offset], {"dims": attrs["dims"], "base": attrs["base"]})


@rule("soliton.rope")
def rope(xs, attrs):
    x, offset = arity(xs, 2)
    scalar(offset, "the offset")
    frequencies(attrs)
    need(attrs["dims"] % 2 == 0 and (not known(x.shape[-1]) or attrs["dims"] <= x.shape[-1]),
         f"rotates {attrs['dims']} of {x.shape[-1]} features")
    return [(x.shape, x.dtype)]


def attention_shape(q, k, v):
    rank_of(q, 4)
    rank_of(k, 4)
    rank_of(v, 4)
    same(q.shape[0], k.shape[0], "batch of queries and keys")
    same(q.shape[-1], k.shape[-1], "head dim of queries and keys")
    same(k.shape[1], v.shape[1], "heads of keys and values")
    same(k.shape[2], v.shape[2], "length of keys and values")
    need(not known(q.shape[1], k.shape[1]) or q.shape[1] % k.shape[1] == 0,
         "query heads are not a multiple of KV heads")
    return (q.shape[0], q.shape[1], q.shape[2], v.shape[3])


def check_mask(mask, out, keys):
    scores = (*out[:3], keys)
    need(broadcast(mask.shape, scores) == scores, f"the mask {list(mask.shape)} does not broadcast to {list(scores)}")


@rule("mlx.ScaledDotProductAttention")
def sdpa(xs, attrs):
    q, k, v, *mask = arity(xs, 3, 4)
    required(attrs, "scale")
    out = attention_shape(q, k, v)
    if mask:
        check_mask(mask[0], out, k.shape[2])
    return [(out, q.dtype)]


@rule("mlx.Convolution")
def convolution(xs, attrs):
    x, w = arity(xs, 2)
    rank_of(x, 3)
    rank_of(w, 3)
    (stride,), (lo,), (hi,), (dil,) = (attrs[k] for k in ("strides", "padding_lo", "padding_hi", "kernel_dilation"))
    need(list(attrs.get("input_dilation", [1])) == [1], "input dilation is not supported")
    groups = attrs.get("groups", 1)
    same(x.shape[2], w.shape[2] * groups if known(w.shape[2]) else None, "input channels against groups")
    need(not known(w.shape[0]) or w.shape[0] % groups == 0, "output channels are not a multiple of groups")
    n = x.shape[1]
    length = (n + lo + hi - dil * (w.shape[1] - 1) - 1) // stride + 1 if known(n, w.shape[1]) else None
    return [((x.shape[0], length, w.shape[0]), promote(x.dtype, w.dtype))]


# ---------------------------------------------------------------------------------------------- soliton.* (semantic)
@rule("soliton.linear", "soliton.lm_head")
def linear(xs, attrs):
    x, w, *bias = arity(xs, 2, 3)
    out = projected(x.shape, w, attrs)
    if bias:
        rank_of(bias[0], 1)
        same(bias[0].shape[0], out[-1], "bias against the output width")
    return [(out, x.dtype)]


@rule("soliton.glu_mlp")
def glu_mlp(xs, attrs):
    x, gate, up, down = arity(xs, 4)
    hidden = projected(x.shape, gate, attrs, "gate")
    need(matches(hidden, projected(x.shape, up, attrs, "up")), "gate and up projections differ")
    return [(projected(hidden, down, attrs, "down"), x.dtype)]


@rule("soliton.gelu_approx")
def gelu_approx(xs, attrs):
    """x / 2 · (1 + tanh(scale · (x + cubic · x³))), the tanh form of GELU with the coefficients as traced: MLX rounds
    √(2/π) and 0.044715 to x's dtype."""
    x, = arity(xs, 1)
    required(attrs, "scale", "cubic")
    need(attrs["scale"] > 0 and attrs["cubic"] > 0, "GELU's coefficients are positive")
    return [(x.shape, x.dtype)]


@rule("soliton.embedding")
def embedding(xs, attrs):
    table, ids = arity(xs, 2)
    need(not is_float(ids), "ids must be integers")
    _, width = matrix(table, attrs, "table")
    need(table.dtype not in PALETTIZED, "a palettized table cannot be gathered: only projections read one")
    need(table.dtype != SCALED, "a scaled table cannot be gathered: only projections read one")
    need(table.dtype != PACKED or "dtype" in attrs, "an affine table needs the dtype attr")
    return [((*ids.shape, width), attrs.get("dtype", table.dtype))]


@rule("soliton.gated_rms_norm")
def gated_rms_norm(xs, attrs):
    """x, the gate z and the weight: the result in attrs dtype (mlx-lm computes it in float32), else x's."""
    x, z, w = arity(xs, 3)
    need(matches(x.shape, z.shape), f"the gate {list(z.shape)} differs from the input {list(x.shape)}")
    required(attrs, "eps")
    rank_of(w, 1)
    same(w.shape[0], x.shape[-1], "norm weight against the input")
    return [(x.shape, attrs.get("dtype", x.dtype))]


@rule("soliton.attention")
def attention(xs, attrs):
    """q (B, H, L, D), k (B, Hk, S, D), v (B, Hk, S, Dv), then the mask if attrs mask is "array", then the gate
    (B, H, L, Dv) if attrs output_gate is set."""
    required(attrs, "scale")
    need(attrs.get("mask", "none") in ("none", "causal", "array"), f"mask kind {attrs.get('mask')!r}")
    need(attrs.get("output_gate") in (None, "sigmoid"), f"output gate {attrs.get('output_gate')!r}")
    extra = (attrs.get("mask", "none") == "array") + bool(attrs.get("output_gate"))
    q, k, v, *rest = arity(xs, 3 + extra)
    out = attention_shape(q, k, v)
    if attrs.get("mask", "none") == "array":
        check_mask(rest.pop(0), out, k.shape[2])
    if attrs.get("output_gate"):
        need(matches(rest[0].shape, out), f"the gate {list(rest[0].shape)} differs from the output {list(out)}")
    return [(out, q.dtype)]


@rule("soliton.mean_rows")
def mean_rows(xs, attrs):
    """The mean of each `rows` neighbouring rows of x (B, S, C)."""
    (x,) = arity(xs, 1)
    rank_of(x, 3)
    b, s, c = x.shape
    n = attrs["rows"]
    need(isinstance(n, int) and n >= 1 and (not known(s) or s % n == 0), f"{s} rows are not groups of {n}")
    return [((b, s // n if known(s) else None, c), x.dtype)]


@rule("soliton.rotate")
def rotate(xs, attrs):
    """x (…, S, D) rotated by host-built tables cos and sin (1, 1, dims, S) on its first `dims` features (the rotate-
    half form, each table's halves repeated): RoPE once the host has made the tables from the positions."""
    x, cos, sin = arity(xs, 3)
    required(attrs, "dims")
    need(not attrs.get("traditional"), "only the rotate-half form takes tables")
    for t in (cos, sin):
        need(matches(t.shape, (1, 1, attrs["dims"], x.shape[-2])), f"a table {list(t.shape)} is not "
             f"{[1, 1, attrs['dims'], x.shape[-2]]}")
    need(attrs["dims"] % 2 == 0 and (not known(x.shape[-1]) or attrs["dims"] <= x.shape[-1]),
         f"rotates {attrs['dims']} of {x.shape[-1]} features")
    return [(x.shape, x.dtype)]


@rule("soliton.causal_conv1d")
def causal_conv1d(xs, attrs):
    """x (B, S, C), the window of the last K - 1 inputs (B, K - 1, C), the depthwise weight (C, K, 1) and optionally
    what picks the next window: the real lengths (B,), or the host's one-hot selection (1, 1, K - 1 + S, K - 1) over
    [window ; x] (B = 1). The output (B, S, C) and the next window."""
    x, window, w, *lengths = arity(xs, 3, 4)
    rank_of(x, 3)
    rank_of(window, 3)
    rank_of(w, 3)
    same(window.shape[2], x.shape[2], "channels of the window")
    same(w.shape[0], x.shape[2], "channels of the weight")
    same(window.shape[1], w.shape[1] - 1 if known(w.shape[1]) else None, "window against the kernel")
    same(w.shape[2], 1, "the depthwise weight's last axis")
    same(window.shape[0], x.shape[0], "batch of the window")
    need(attrs.get("activation") in (None, "silu"), f"activation {attrs.get('activation')!r}")
    if lengths and is_float(lengths[0]):
        k = window.shape[1]
        rows = k + x.shape[1] if known(k, x.shape[1]) else None
        need(matches(lengths[0].shape, (1, 1, rows, k)), f"the selection {list(lengths[0].shape)} is not "
             f"{[1, 1, rows, k]}")
        same(x.shape[0], 1, "batch of a selected window")
    elif lengths:
        need(len(lengths[0].shape) == 1, "lengths must be integers (B,)")
        same(lengths[0].shape[0], x.shape[0], "batch of the lengths")
    return [(x.shape, x.dtype), (window.shape, window.dtype)]


@rule("soliton.gated_delta")
def gated_delta(xs, attrs):
    """q, k (B, S, Hk, Dk), v (B, S, Hv, Dv), a, b (B, S, Hv), A_log, dt_bias (Hv,), the state (B, Hv, Dv, Dk) and
    optionally a mask (B, S): the output (B, S, Hv, Dv) in q's dtype and the next state in float32, as mlx-lm's
    pure-ops path computes them (its gates are float32), which is the composite's reference."""
    q, k, v, a, b, a_log, dt_bias, state, *mask = arity(xs, 8, 9)
    for t in (q, k, v, state):
        rank_of(t, 4)
    for t in (a, b):
        rank_of(t, 3)
    for t in (a_log, dt_bias):
        rank_of(t, 1)
    need(matches(q.shape, k.shape), "queries and keys differ")
    B, S, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    for t, what in ((v, "values"), (a, "a"), (b, "b")):
        same(t.shape[0], B, f"batch of {what}")
        same(t.shape[1], S, f"length of {what}")
    for t, what in ((a, "a"), (b, "b"), (a_log, "A_log"), (dt_bias, "dt_bias")):
        same(t.shape[-1], Hv, f"value heads of {what}")
    need(matches(state.shape, (B, Hv, Dv, Dk)), f"the state {list(state.shape)} is not {[B, Hv, Dv, Dk]}")
    need(not known(Hv, Hk) or Hv % Hk == 0, "value heads are not a multiple of key heads")
    if mask:
        need(matches(mask[0].shape, (B, S)), f"the mask {list(mask[0].shape)} is not {[B, S]}")
    return [(v.shape, q.dtype), (state.shape, promote(state.dtype, "fp32"))]       # the gates are float32


@rule("soliton.kv_write")
def kv_write(xs, attrs):
    cache, new, offset = arity(xs, 3)
    scalar(offset, "the offset")
    need(len(new.shape) == len(cache.shape), "the new rows and the cache differ in rank")
    a = axis_of(attrs.get("axis", 2), len(cache.shape))
    for i, (c, n) in enumerate(zip(cache.shape, new.shape, strict=True)):
        if i != a:
            same(n, c, f"axis {i} of the new rows")
    return [(cache.shape, cache.dtype)]


# ---------------------------------------------------------------------------------------------- ne.* (Neural Engine)
def bc1s(x):
    rank_of(x, 4)
    return x.shape


@rule("ne.conv1x1", "ne.grouped_conv1x1")
def conv1x1(xs, attrs):
    """x (B, Cin, 1, S) and the kernel (Cout, Cin / groups, 1, 1), with an optional bias (Cout,)."""
    x, w, *bias = arity(xs, 2, 3)
    b, cin, h, s = bc1s(x)
    rank_of(w, 4)
    groups = attrs.get("groups", 1)
    need(w.shape[2:] == (1, 1), f"a 1x1 kernel, not {list(w.shape)}")
    same(cin, w.shape[1] * groups if known(w.shape[1]) else None, "input channels against the kernel and groups")
    need(not known(w.shape[0]) or w.shape[0] % groups == 0, "output channels are not a multiple of groups")
    if bias:
        rank_of(bias[0], 1)
        same(bias[0].shape[0], w.shape[0], "bias against the output channels")
    return [((b, w.shape[0], h, s), x.dtype)]


@rule("ne.einsum")
def einsum(xs, attrs):
    spec = attrs["equation"].replace(" ", "")
    m = re.fullmatch(r"([a-z,]+)->([a-z]*)", spec)
    need(m is not None, f"equation {spec!r} is not of the form 'ab,bc->ac'")
    terms = m.group(1).split(",")
    arity(xs, len(terms))
    need(all(len(t) == 4 for t in (*terms, m.group(2))), f"equation {spec!r}: Neural Engine matmuls are rank 4")
    dims = {}
    for term, x in zip(terms, xs, strict=True):
        need(len(term) == len(x.shape), f"term {term} against shape {list(x.shape)}")
        for letter, d in zip(term, x.shape, strict=True):
            same(d, dims.setdefault(letter, d), f"index {letter}")
    return [(tuple(dims[c] for c in m.group(2)), promote(*(x.dtype for x in xs)))]


@rule("ne.softmax")
def ne_softmax(xs, attrs):
    (x,) = arity(xs, 1)
    axis_of(attrs["axis"], len(x.shape))
    return [(x.shape, x.dtype)]


@rule("ne.reduce_sum", "ne.reduce_mean", "ne.reduce_max")
def ne_reduce(xs, attrs):
    (x,) = arity(xs, 1)
    return [(reduced(x.shape, attrs["axes"], attrs.get("keep_dims", True)), x.dtype)]


@rule("ne.matmul")
def ne_matmul(xs, attrs):
    a, b = arity(xs, 2)
    rank_of(a, 4)
    rank_of(b, 4)
    m, ka = (a.shape[3], a.shape[2]) if attrs.get("transpose_x") else (a.shape[2], a.shape[3])
    kb, n = (b.shape[3], b.shape[2]) if attrs.get("transpose_y") else (b.shape[2], b.shape[3])
    same(ka, kb, "inner dimensions")
    return [((*broadcast(a.shape[:2], b.shape[:2]), m, n), promote(a.dtype, b.dtype))]


@rule("ne.attention")
def ne_attention(xs, attrs):
    """softmax(qᵀk · scale + mask) over k's columns, times v, for q (B, H, D, L), k (B, H, D, S) and v (B, H, Dv, S):
    (B, H, Dv, L). The mask, when there is one, is added to the scores (B, H, L, S)."""
    required(attrs, "scale")
    q, k, v, *mask = arity(xs, 3, 4)
    for x in (q, k, v):
        rank_of(x, 4)
    same(q.shape[0], k.shape[0], "batch of queries and keys")
    same(q.shape[1], k.shape[1], "heads of queries and keys")
    same(q.shape[2], k.shape[2], "head dim of queries and keys")
    same(k.shape[:2], v.shape[:2], "heads of keys and values")
    same(k.shape[3], v.shape[3], "length of keys and values")
    if mask:
        check_mask(mask[0], (*q.shape[:2], q.shape[3]), k.shape[3])
    return [((*q.shape[:2], v.shape[2], q.shape[3]), promote(q.dtype, k.dtype, v.dtype))]


@rule("ne.blend_state")
def blend_state(xs, attrs):
    """The cache (B, C, 1, T), the new columns (B, C, 1, S) and a one-hot write matrix (1, 1, S, T)."""
    cache, new, onehot = arity(xs, 3)
    b, c, _, t = bc1s(cache)
    need(matches(new.shape, (b, c, 1, new.shape[3])), f"new columns {list(new.shape)} against the cache")
    need(matches(onehot.shape, (1, 1, new.shape[3], t)), f"the write matrix {list(onehot.shape)} is not (1, 1, S, T)")
    return [(cache.shape, cache.dtype)]


# ---------------------------------------------------------------------------------------------- host.* (step program)
@rule("host.embedding_lookup")
def embedding_lookup(xs, attrs):
    """Rows of the table for ids (S,), as a BC1S input (1, D, 1, S), each value times `scale` (1 by default); with
    `columns` [begin, end), those columns of the rows alone."""
    table, ids = arity(xs, 2)
    rank_of(ids, 1)
    ((_, d), dtype), = embedding(xs, attrs)
    scale, columns = attrs.get("scale", 1.0), attrs.get("columns")
    need(math.isfinite(scale) and scale > 0, f"a scale of {scale}")
    if columns is not None:
        begin, end = columns
        need(0 <= begin < end and (not known(d) or end <= d), f"columns {list(columns)} of {d}")
        d = end - begin
    return [((1, d, 1, ids.shape[0]), attrs.get("dtype", dtype))]


@rule("host.image_patches")
def image_patches(xs, attrs):
    """The table of learned positions (2, P, D) and a picture (H, W, 3) of 8-bit pixels, of any size, to the `patches`
    N of an encoder's call: their pixels (1, 3 · patch², 1, N), their position rows (1, D, 1, N), the cosines and sines
    of their rotary embedding (1, 1, dims, N) and the mask over them as keys (1, 1, 1, N)."""
    table, picture = arity(xs, 2)
    rank_of(table, 3)
    rank_of(picture, 3)
    same(table.shape[0], 2, "tables of positions, for a patch's column and its row")
    same(picture.shape[2], 3, "the picture's channels")
    need(picture.dtype == "uint8", f"a picture of 8-bit pixels, not {picture.dtype}")
    side, cell, n, dims = (attrs[k] for k in ("patch", "cell", "patches", "dims"))
    need(side >= 1 and cell >= 1 and n >= 1 and n % cell ** 2 == 0, f"{n} patches are not cells of {cell} by {cell}")
    need(dims >= 4 and dims % 4 == 0, f"{dims} values of a head do not split into two halves to rotate")
    need(math.isfinite(attrs["base"]) and attrs["base"] > 0, f"a rotary base of {attrs['base']}")
    need(not known(table.shape[1]) or table.shape[1] >= n // cell, f"{table.shape[1]} learned positions for up to "
         f"{n // cell} patches a side")
    dtype = attrs.get("dtype", "fp16")
    return [((1, 3 * side ** 2, 1, n), dtype), ((1, table.shape[2], 1, n), dtype), ((1, 1, dims, n), dtype),
            ((1, 1, dims, n), dtype), ((1, 1, 1, n), dtype)]


@rule("host.rope_tables")
def rope_tables(xs, attrs):
    """cos and sin (1, 1, dims, S) for positions (S,), or for the S = attrs chunk positions from an offset on, halves
    repeated for the rotate-half form."""
    (positions,) = arity(xs, 1)
    frequencies(attrs)
    need(not is_float(positions) and attrs["dims"] % 2 == 0, "integer positions and an even number of dims")
    if "chunk" in attrs:
        scalar(positions, "the offset")
        rows = attrs["chunk"]
    else:
        rank_of(positions, 1)
        rows = positions.shape[0]
    return [((1, 1, attrs["dims"], rows), attrs.get("dtype", "fp16"))] * 2


@rule("host.make_mask")
def make_mask(xs, attrs):
    """The additive attention mask (1, keys, 1, S): keys are the T cache columns then the S new rows (`readonly_io`), or
    the T cache columns after the write (`state_blend`). With a `window`, attention spans that many positions, and the
    cache columns are host.kv_window's of the same pattern: as many as the window; after the write, for one row."""
    offset, *length = arity(xs, 1, 2)
    scalar(offset, "the offset")
    t, s = attrs["capacity"], attrs["chunk"]
    if attrs.get("window") is not None:
        need(t == attrs["window"] and (attrs.get("pattern") == "readonly_io" or s == 1),
             f"a window of {attrs['window']} masks host.kv_window's columns, as many (and one row after a write), not "
             f"{t} for {s} rows")
    need(attrs.get("pattern") in ("readonly_io", "state_blend"), f"KV pattern {attrs.get('pattern')!r}")
    keys = {"readonly_io": t + s if known(t, s) else None, "state_blend": t}[attrs["pattern"]]
    return [((1, keys, 1, s), attrs.get("dtype", "fp16"))]


@rule("host.kv_onehot")
def kv_onehot(xs, attrs):
    """The `state_blend` write matrix (1, 1, S, T): row s writes cache column offset + s."""
    offset, *length = arity(xs, 1, 2)
    scalar(offset, "the offset")
    return [((1, 1, attrs["chunk"], attrs["capacity"]), attrs.get("dtype", "fp16"))]


@rule("host.row_mask")
def row_mask(xs, attrs):
    (length,) = arity(xs, 1)
    scalar(length, "the length")
    return [((1, 1, 1, attrs["chunk"]), attrs.get("dtype", "fp16"))]


@rule("host.conv_select")
def conv_select(xs, attrs):
    """The one-hot selection (1, 1, K - 1 + S, taps) of the next conv window from [old window ; chunk rows]: the
    window's K - 1 rows, or with attrs taps the K rows of the 4-tap window."""
    (length,) = arity(xs, 1)
    scalar(length, "the length")
    w, s = attrs["window"], attrs["chunk"]
    taps = attrs.get("taps", w)
    need(taps in (w, w + 1), f"selects {taps} rows for a window of {w}")
    return [((1, 1, w + s, taps), attrs.get("dtype", "fp16"))]


def columns(caches):
    """The shape (1, C, 1, T) of one or more KV caches of one T and dtype, C all their channels."""
    b, c, one, t = bc1s(caches[0])
    for x in caches[1:]:
        need(bc1s(x)[0] == b and matches((x.shape[3],), (t,)) and x.dtype == caches[0].dtype,
             f"a cache {list(x.shape)} {x.dtype} beside one {list(caches[0].shape)} {caches[0].dtype}")
        c = c + x.shape[1] if known(c, x.shape[1]) else None
    return b, c, one, t


@rule("host.kv_store")
def kv_store(xs, attrs):
    """The cache (1, C, 1, T), the new columns (1, C, 1, S), the offset and optionally the real length; or `caches`
    caches of one T and dtype, and the new columns of each, one's channels after another's."""
    n = attrs.get("caches", 1)
    need(isinstance(n, int) and n >= 1, f"a store into {n!r} caches")
    arity(xs, n + 2, n + 3)
    caches, new, offset = xs[:n], xs[n], xs[n + 1]
    b, c, _, _ = columns(caches)
    need(matches(new.shape, (b, c, 1, new.shape[3])), f"new columns {list(new.shape)} against the cache")
    scalar(offset, "the offset")
    return [(x.shape, x.dtype) for x in caches]


@rule("host.kv_window")
def kv_window(xs, attrs):
    """`window` cache columns, (1, C, 1, window), from the cache (1, C, 1, T) by position: those before the offset
    (`readonly_io`, the default pattern), or those up to and including it, once it is written (`state_blend`). Of
    several caches of one T and dtype before the offset, their windows, one's channels after another's."""
    need(len(xs) >= 2, f"takes a cache and the offset, not {len(xs)} operands")
    *caches, offset = xs
    b, c, _, t = columns(caches)
    scalar(offset, "the offset")
    need(attrs.get("pattern", "readonly_io") in ("readonly_io", "state_blend"), f"KV pattern {attrs.get('pattern')!r}")
    need(not known(t) or attrs["window"] <= t, f"a window of {attrs['window']} over {t} columns")
    return [((b, c, 1, attrs["window"]), caches[0].dtype)]


@rule("host.logits_merge")
def logits_merge(xs, attrs):
    """Shards' logits (1, V_j, 1, S) to (S, sum of V_j)."""
    need(len(xs) >= 1, "takes at least one shard")
    for x in xs:
        bc1s(x)
        same(x.shape[3], xs[0].shape[3], "rows of the shards")
    widths = [x.shape[1] for x in xs]
    return [((xs[0].shape[3], sum(widths) if known(*widths) else None), attrs.get("dtype", "fp32"))]


@rule("host.cluster_sample")
def cluster_sample(xs, attrs):
    """The next token (1,) from the scores of a head's clusters (1, clusters, 1, 1), the row its tokens are scored by
    (1, D, 1, 1), the table's rows (V, D) and the token ids of the clusters, one's after another's (V,)."""
    clusters, row, table, ordering = arity(xs, 4)
    rank_of(table, 2)
    need(matches(clusters.shape, (1, attrs["clusters"], 1, 1)) and matches(row.shape, (1, table.shape[1], 1, 1)),
         f"cluster scores {list(clusters.shape)} and a row {list(row.shape)} for {attrs['clusters']} clusters of the "
         f"rows {list(table.shape)}")
    need(matches(ordering.shape, (table.shape[0],)) and table.shape[0] % attrs["clusters"] == 0 and
         0 < attrs["top"] <= attrs["clusters"], f"{table.shape[0]} tokens in {attrs['clusters']} clusters")
    return [((1,), "int32")]


@rule("host.sample")
def sample(xs, attrs):
    (logits,) = arity(xs, 1)
    rank_of(logits, 2)
    return [((logits.shape[0],), "int32")]
