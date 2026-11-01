"""P2 `raise` (05-ir-and-passes.md): traced `mlx.*` patterns matched into the semantic ops (`soliton.*`) that say what
they compute, in two sweeps: the single ops first, then the patterns built from them. Patterns match structurally,
with provenance: a projection's weight is a weight constant, and the parts of one pattern read one module's
parameters. A raised op takes the place, and the result values, of the op that ends its pattern; ops it absorbed go
when nothing else reads them.

| Pattern (after P1) | Raised op |
|---|---|
| `QuantizedMatmul(x, W)`, `Matmul(x, Transpose(W))` with W a weight | `soliton.linear` |
| `RMSNorm(x, w)` with w a weight | `soliton.rms_norm` |
| `RMSNorm(x, 1, ε) · c` (mlx-lm's normalize_qk) | `soliton.l2_norm` with ε·D and c·√D |
| `RoPE(x, offset)` | `soliton.rope` |
| `DynamicSliceUpdate(cache, new, offset)` on a KV state | `soliton.kv_write` |
| `linear_down(silu(linear_gate(x)) · linear_up(x))` | `soliton.glu_mlp` |
| `silu(z) · rms_norm(y, w)`, with mlx-lm's casts | `soliton.gated_rms_norm` |
| `ScaledDotProductAttention(q, k, v, mask)`, or MLX's decomposed fallback for it | `soliton.attention` |
| `silu(conv([window; x]))` depthwise, with the next window sliced or gathered by `lengths` | `soliton.causal_conv1d` |
| `x + y` where y is a block's projection output | `soliton.residual_add` |

The interpreter runs a raised op and its pattern with nearly the same arithmetic (l2_norm rescales ε, the fallback
scales q before its product rather than after), so the check is fp32 tolerance."""
import math

from soliton import interp, ir

from .rewrite import consistent, stamp, substitute

PASS = "P2"
SILU_INPUT = ("mlx.Multiply",)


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


def _op(root, kind, operands, attrs, results=None):
    return stamp(ir.Op(root.id, kind, list(operands), list(results or root.results), attrs,
                       {**root.provenance, "primitive": root.provenance.get("primitive", root.kind)}), PASS)


def _silu_of(g, v):
    """x when v is silu(x) as mlx-lm traces it (x · sigmoid(x)), else None."""
    op = g.made_by(v, "mlx.Multiply")
    if op is None:
        return None
    a, b = op.operands
    for x, s in ((a, b), (b, a)):
        sig = g.made_by(s, "mlx.Sigmoid")
        if sig is not None and sig.operands[0] == x:
            return x
    return None


def _through_cast(g, v, dtype):
    """v's source when v is AsType(source, dtype), else v itself."""
    op = g.made_by(v, "mlx.AsType")
    return op.operands[0] if op is not None and op.attrs.get("dtype") == dtype else v


# --------------------------------------------------------------------------------------------- the single ops
def linear(g, op):
    if op.kind == "mlx.QuantizedMatmul" and g.weight(op.operands[1]) and op.attrs.get("transpose", True):
        return _op(op, "soliton.linear", op.operands, {"bits": op.attrs["bits"], "group_size": op.attrs["group_size"]})
    if op.kind == "mlx.Matmul":
        t = g.made_by(op.operands[1], "mlx.Transpose")
        if t is not None and g.weight(t.operands[0]) and len(g.values[t.operands[0]].shape) == 2 and \
                list(t.attrs["axes"]) == [1, 0]:
            return _op(op, "soliton.linear", [op.operands[0], t.operands[0]], {})
    return None


def rms_norm(g, op):
    if op.kind == "mlx.RMSNorm" and len(op.operands) == 2 and g.weight(op.operands[1]):
        return _op(op, "soliton.rms_norm", op.operands, {"eps": op.attrs["eps"]})
    return None


def rope(g, op):
    if op.kind == "mlx.RoPE" and op.attrs.get("forward", True):
        return _op(op, "soliton.rope", op.operands, {k: op.attrs[k] for k in ("dims", "traditional", "base", "scale")})
    return None


def kv_write(g, op):
    if op.kind == "mlx.DynamicSliceUpdate" and list(op.attrs["axes"]) == [2] and \
            g.state_role.get(op.operands[0]) in ("kv_k", "kv_v"):
        return _op(op, "soliton.kv_write", op.operands, {"axis": 2})
    return None


# --------------------------------------------------------------------------------------------- patterns of them
def l2_norm(g, op):
    if op.kind != "mlx.Multiply":
        return None
    for n, c in (op.operands, op.operands[::-1]):
        norm, scale = g.made_by(n, "mlx.RMSNorm"), g.scalar(c)
        if norm is not None and scale is not None and len(norm.operands) == 2 and g.scalar(norm.operands[1]) == 1.0:
            d = g.values[norm.operands[0]].shape[-1]
            return _op(op, "soliton.l2_norm", [norm.operands[0]],
                       {"eps": norm.attrs["eps"] * d, "scale": scale * math.sqrt(d)})
    return None


def glu_mlp(g, op):
    if op.kind != "soliton.linear":
        return None
    product = g.made_by(op.operands[0], "mlx.Multiply")
    if product is None:
        return None
    for a, b in (product.operands, product.operands[::-1]):
        gate_out, up = _silu_of(g, a), g.producer.get(b)
        gate = g.producer.get(gate_out) if gate_out is not None else None
        if gate is None or up is None or gate.kind != up.kind or gate.kind != "soliton.linear" or \
                gate.operands[0] != up.operands[0] or gate.attrs != up.attrs or gate.attrs != op.attrs:
            continue
        return _op(op, "soliton.glu_mlp", [gate.operands[0], gate.operands[1], up.operands[1], op.operands[1]],
                   {**op.attrs, "activation": "silu"})
    return None


def gated_rms_norm(g, op):
    """mlx-lm's RMSNormGated: silu(z) · rms_norm(y, w), computed in float32 and cast back to y's dtype."""
    root, dtype = op, g.values[op.results[0]].dtype
    if op.kind == "mlx.AsType":
        op = g.made_by(op.operands[0], "mlx.Multiply")
    if op is None or op.kind != "mlx.Multiply":
        return None
    for a, b in (op.operands, op.operands[::-1]):
        z = _silu_of(g, a)
        norm = g.producer.get(_through_cast(g, b, "fp32"))
        if z is None or norm is None or norm.kind != "soliton.rms_norm":
            continue
        y, w = norm.operands
        z = _through_cast(g, z, "fp32")
        if g.values[y].dtype != dtype or tuple(g.values[z].shape) != tuple(g.values[y].shape):
            continue
        return _op(root, "soliton.gated_rms_norm", [y, z, w], {"eps": norm.attrs["eps"]})
    return None


def attention(g, op):
    if op.kind != "mlx.ScaledDotProductAttention" or op.attrs.get("do_causal"):
        return None
    q, k, v, *mask = op.operands
    attrs = {"scale": op.attrs["scale"], "mask": "array" if mask else "none"}
    if mask:
        b = g.made_by(mask[0], "mlx.Broadcast")
        mask = [b.operands[0]] if b is not None else mask
    return _op(op, "soliton.attention", [q, k, v, *mask], attrs)


def _grouped(g, v):
    """The (B, H, L, ·) source of a GQA-grouped (B, Hk, H / Hk, L, ·) value, or v itself when it is not grouped."""
    op = g.made_by(v, "mlx.Unflatten")
    return op.operands[0] if op is not None and op.attrs["axis"] == 1 else v


def _kv_source(g, v, keys):
    """The (B, Hk, S, D) cache that MLX's attention fallback reads through ExpandDims, then (for keys) a transpose of
    the last two axes, then a broadcast over the group; None when v is not read that way."""
    b = g.made_by(v, "mlx.Broadcast")
    v = b.operands[0] if b is not None else v
    if keys:
        t = g.made_by(v, "mlx.Transpose")
        n = len(t.attrs["axes"]) if t is not None else 0
        if t is None or list(t.attrs["axes"]) != [*range(n - 2), n - 1, n - 2]:
            return None
        v = t.operands[0]
    e = g.made_by(v, "mlx.ExpandDims")
    if e is not None:
        if list(e.attrs["axes"]) != [2]:
            return None
        v = e.operands[0]
    return v


def decomposed_attention(g, op):
    """MLX's attention fallback (head_dim 256 at prefill): q·scale, grouped by KV head; scores q·kᵀ; the mask added;
    a softmax over the keys; times v; the groups flattened back into heads."""
    if op.kind != "mlx.Flatten" or (op.attrs["start_axis"], op.attrs["end_axis"]) != (1, 2):
        return None
    pv = g.made_by(op.operands[0], "mlx.Matmul")
    softmax = g.made_by(pv.operands[0], "mlx.Softmax") if pv is not None else None
    if softmax is None or softmax.attrs.get("axes") != [-1]:
        return None
    scores, mask = softmax.operands[0], None
    add = g.made_by(scores, "mlx.Add")
    if add is not None:
        for s, m in (add.operands, add.operands[::-1]):
            if g.made_by(s, "mlx.Matmul") is not None:
                scores, mask = s, _grouped(g, m)
                break
        else:
            return None
        b = g.made_by(mask, "mlx.Broadcast")
        mask = b.operands[0] if b is not None else mask
    qk = g.made_by(scores, "mlx.Matmul")
    scaled = g.made_by(_grouped(g, qk.operands[0]), "mlx.Multiply") if qk is not None else None
    if scaled is None:
        return None
    found = [(g.scalar(c), q) for c, q in (scaled.operands, scaled.operands[::-1]) if g.scalar(c) is not None]
    if not found:
        return None
    scale, q = found[0]
    k, v = _kv_source(g, qk.operands[1], True), _kv_source(g, pv.operands[1], False)
    if k is None or v is None or any(len(g.values[t].shape) != 4 for t in (q, k, v)):
        return None
    attrs = {"scale": scale, "mask": "array" if mask is not None else "none"}
    candidate = _op(op, "soliton.attention", [q, k, v, *([mask] if mask is not None else [])], attrs)
    try:
        inferred = ir.infer(candidate.kind, [g.values[o] for o in candidate.operands], attrs)
    except ir.TypeRuleError:
        return None
    return candidate if inferred == [(tuple(g.values[op.results[0]].shape), g.values[op.results[0]].dtype)] else None


def _subgraph(g, v, inputs):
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


def _selects_by_lengths(g, index, lengths, rows, taps):
    """Whether `index` holds, for every real length n, rows clip(n, 0, rows) + 0 … taps − 2: mlx-lm's next conv window
    of a padded chunk. Checked by running its subgraph for lengths around the chunk's ends."""
    f = _subgraph(g, index, [lengths])
    if f is None:
        return False
    module = ir.Module("traced", {}, [f])
    for n in sorted({0, 1, rows // 2, rows - 1, rows, rows + 2}):
        got = interp.run(module, "index", {lengths: interp.cast([n], "int32")})[index]
        want = min(max(n, 0), rows) + interp.cast(list(range(taps - 1)), "int32")
        if got.ndim != 3 or not (got == want[None, :, None]).all():
            return False
    return True


def causal_conv1d(g, op):
    """mlx-lm's DeltaNet conv: [window; x] by a depthwise causal kernel, SiLU, and the next window, which is the last
    taps − 1 rows (a slice) or, with mlx-lm's `lengths`, those ending at the real length (a gather)."""
    if op.kind != "mlx.Multiply":
        return None
    conv_out = None
    for a, b in (op.operands, op.operands[::-1]):
        sig = g.made_by(b, "mlx.Sigmoid")
        if sig is not None and sig.operands[0] == a and g.made_by(a, "mlx.Convolution") is not None:
            conv_out = a
    conv = g.made_by(conv_out, "mlx.Convolution") if conv_out is not None else None
    if conv is None or not g.weight(conv.operands[1]):
        return None
    cat = g.made_by(conv.operands[0], "mlx.Concatenate")
    w = g.values[conv.operands[1]]
    if cat is None or cat.attrs["axis"] != 1 or len(cat.operands) != 2 or conv.attrs["groups"] != w.shape[0] or \
            [conv.attrs[k] for k in ("strides", "padding_lo", "padding_hi", "kernel_dilation")] != [[1], [0], [0], [1]]:
        return None
    window, x = cat.operands
    taps, rows = w.shape[1], g.values[x].shape[1]
    if g.values[window].shape[1] != taps - 1:
        return None
    readers = [r for r in g.readers.get(cat.results[0], []) if r is not conv]
    if len(readers) != 1:
        return None
    nxt, extra = readers[0], []
    if nxt.kind == "mlx.Slice":
        shape = g.values[cat.results[0]].shape
        if nxt.attrs["start"] != [0, rows, 0] or nxt.attrs["stop"] != list(shape) or nxt.attrs["strides"] != [1, 1, 1]:
            return None
    elif nxt.kind == "mlx.GatherAxis" and nxt.attrs["axis"] == 1:
        lengths = next((p.value for p in g.f.args if p.role == "lengths"), None)
        if lengths is None or not _selects_by_lengths(g, nxt.operands[1], lengths, rows, taps):
            return None
        extra = [lengths]
    else:
        return None
    if any(g.f.ops.index(r) < g.f.ops.index(op) for r in g.readers.get(nxt.results[0], [])):
        return None
    raised = _op(op, "soliton.causal_conv1d", [x, window, conv.operands[1], *extra], {"activation": "silu"},
                 [op.results[0], nxt.results[0]])
    return raised, nxt


def residual_add(g, op):
    if op.kind != "mlx.Add":
        return None
    a, b = op.operands
    for x, y in ((a, b), (b, a)):
        made = g.producer.get(y)
        if made is not None and made.kind in ("soliton.linear", "soliton.glu_mlp") and \
                tuple(g.values[x].shape) == tuple(g.values[op.results[0]].shape):
            return _op(op, "soliton.residual_add", [x, y], {})
    return None


SINGLE = [linear, rms_norm, rope, kv_write]
COMPOSED = [l2_norm, glu_mlp, gated_rms_norm, attention, decomposed_attention, causal_conv1d, residual_add]


def sweep(f, patterns):
    """One pass of `patterns` over f's ops. A pattern returns the raised op, or (raised op, an op whose results it
    also defines, which then goes)."""
    g = Graph(f)
    ops, dropped = [], set()
    for op in f.ops:
        if op.id in dropped:
            continue
        for pattern in patterns:
            raised = pattern(g, op)
            if isinstance(raised, tuple):
                raised, gone = raised
                dropped.add(gone.id)
                ops = [o for o in ops if o.id != gone.id]
            if raised is not None:
                op = raised
                break
        ops.append(op)
    return substitute(f, ops, {})


def raise_function(f):
    for patterns in (SINGLE, COMPOSED):
        f = sweep(f, patterns)
    return f


def run(module):
    """P2 over every function of the module but the composites' reference functions, which stay their traces."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    return consistent(module, [f if f.name in references else raise_function(f) for f in module.functions])
