"""P2 `raise` (05-ir-and-passes.md): traced `mlx.*` patterns matched into the semantic ops (`soliton.*`) that say what
they compute, in two sweeps: the single ops first, then the patterns built from them. Patterns match structurally,
with provenance: a projection's weight is a weight constant, and the parts of one pattern read one module's
parameters. A raised op takes the place, and the result values, of the op that ends its pattern; ops it absorbed go
when nothing else reads them.

| Pattern (after P1) | Raised op |
|---|---|
| `QuantizedMatmul(x, W)`, `Matmul(x, Transpose(W))` with W a weight, of x or of its rows flattened | `soliton.linear` |
| `RMSNorm(x, w)` with w a weight | `soliton.rms_norm` |
| `RMSNorm(x, 1, ε) · c` (mlx-lm's normalize_qk) | `soliton.l2_norm` with ε·D and c·√D |
| `RMSNorm(x, 1, ε)` elsewhere | `soliton.rms_norm` without a weight |
| `RoPE(x, offset)`, with inline wavelengths or without | `soliton.rope`, of the wavelengths' inverses or a base |
| `x / 2 · (1 + tanh(a·(x + b·x³)))` (mlx's gelu_approx) | `soliton.gelu_approx` with a and b |
| `DynamicSliceUpdate(cache, new, offset)` on a KV state | `soliton.kv_write` |
| `linear_down(silu(linear_gate(x)) · linear_up(x))` | `soliton.glu_mlp` |
| `silu(z) · rms_norm(y, w)`, with mlx-lm's casts | `soliton.gated_rms_norm` |
| `ScaledDotProductAttention(q, k, v, mask)`, or MLX's decomposed fallback for it | `soliton.attention` |
| `silu(conv([window; x]))` depthwise, with the next window sliced or gathered by `lengths` | `soliton.causal_conv1d` |
| The mean over the groups of a value whose rows are grouped, `Reduce(Reshape(x), sum) · 1/n` | `soliton.mean_rows` |
| `x + y` where y is a block's projection output | `soliton.residual_add` |

The interpreter runs a raised op and its pattern with nearly the same arithmetic (l2_norm rescales ε, the fallback
scales q before its product rather than after), so the check is fp32 tolerance."""
import math

from soliton import interp, ir

from .rewrite import Graph, consistent, stamp, subgraph, substitute

PASS = "P2"


def _module(path):
    return path.rsplit(".", 1)[0]


def _op(root, kind, operands, attrs, results=None, parts=()):
    """The raised op in root's place, its provenance naming every parameter its pattern's ops read; None when they
    are not one module's (the projections of one MLP, say: modules under one parent)."""
    params = list(dict.fromkeys(p for op in (*parts, root) for p in op.provenance.get("params", [])))
    modules = {_module(p) for p in params}
    if len(modules) > 1 and len({_module(m) for m in modules}) > 1:
        return None
    return stamp(ir.Op(root.id, kind, list(operands), list(results or root.results), attrs,
                       {**root.provenance, "params": params,
                        "primitive": root.provenance.get("primitive", root.kind)}), PASS)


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
            return _op(op, "soliton.linear", [op.operands[0], t.operands[0]], {}, parts=[t])
    return None


def linear_of_rows(g, op):
    """MLX multiplies x's rows as one matrix when W is a matrix: Flatten, the projection, Unflatten."""
    if op.kind != "mlx.Unflatten":
        return None
    product = g.made_by(op.operands[0], "soliton.linear")
    rows = g.made_by(product.operands[0], "mlx.Flatten") if product is not None and not product.attrs else None
    if rows is None:
        return None
    lead = tuple(g.values[rows.operands[0]].shape[:-1])
    if (rows.attrs["start_axis"], rows.attrs["end_axis"] % (len(lead) + 1)) != (0, len(lead) - 1) or \
            op.attrs["axis"] != 0 or tuple(op.attrs["shape"]) != lead:
        return None
    return _op(op, "soliton.linear", [rows.operands[0], product.operands[1]], {}, parts=[rows, product])


def rms_norm(g, op):
    if op.kind == "mlx.RMSNorm" and len(op.operands) == 2 and g.weight(op.operands[1]):
        return _op(op, "soliton.rms_norm", op.operands, {"eps": op.attrs["eps"]})
    return None


def rope(g, op):
    """MLX turns pair i of a RoPE with wavelengths f by position / f_i: not at all where f_i is infinite."""
    if op.kind != "mlx.RoPE" or not op.attrs.get("forward", True):
        return None
    attrs = {k: op.attrs[k] for k in ("dims", "traditional", "base", "scale")}
    if len(op.operands) == 2:
        return _op(op, "soliton.rope", op.operands, attrs)
    const = g.values[op.operands[2]].const
    if const is None or "inline" not in const or 0 in const["inline"]:
        return None
    del attrs["base"]
    inverse = [float(interp.cast(1 / w, "fp32")) for w in const["inline"]]
    return _op(op, "soliton.rope", op.operands[:2], {**attrs, "inverse_frequencies": inverse})


def _times(g, v):
    """(x, c) when v is x · c for a scalar constant c, else None."""
    op = g.made_by(v, "mlx.Multiply")
    for x, c in (op.operands, op.operands[::-1]) if op is not None else ():
        if g.scalar(c) is not None:
            return x, g.scalar(c)
    return None


def _plus(g, v):
    """The operand pairs, in both orders, when v is a sum, else none."""
    op = g.made_by(v, "mlx.Add")
    return (op.operands, op.operands[::-1]) if op is not None else ()


def gelu_approx(g, op):
    """mlx's gelu_approx as it traces: (x · 0.5) · (1 + tanh((x + x³ · b) · a))."""
    if op.kind != "mlx.Multiply":
        return None
    for half, one in (op.operands, op.operands[::-1]):
        halved = _times(g, half)
        tanh = next((g.made_by(t, "mlx.Tanh") for t, c in _plus(g, one) if g.scalar(c) == 1.0), None)
        inner = _times(g, tanh.operands[0]) if tanh is not None else None
        if halved is None or halved[1] != 0.5 or inner is None:
            continue
        x, (total, scale) = halved[0], inner
        for y, cubed in _plus(g, total):
            term = _times(g, cubed)
            power = g.made_by(term[0], "mlx.Power") if term is not None else None
            if y == x and power is not None and power.operands[0] == x and g.scalar(power.operands[1]) == 3.0 and \
                    scale > 0 and term[1] > 0:
                return _op(op, "soliton.gelu_approx", [x], {"scale": scale, "cubic": term[1]})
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
                       {"eps": norm.attrs["eps"] * d, "scale": scale * math.sqrt(d)}, parts=[norm])
    return None


def weightless_rms_norm(g, op):
    """An RMSNorm by MLX's scalar 1; l2_norm takes over the ones a scalar multiplies."""
    if op.kind == "mlx.RMSNorm" and len(op.operands) == 2 and g.scalar(op.operands[1]) == 1.0:
        return _op(op, "soliton.rms_norm", op.operands[:1], {"eps": op.attrs["eps"]})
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
                   {**op.attrs, "activation": "silu"}, parts=[gate, up])
    return None


def gated_rms_norm(g, op):
    """mlx-lm's RMSNormGated: silu(z) · rms_norm(y, w), computed in float32 (the dtype is recorded). mlx-lm's cast
    back to y's dtype stays its own op, so the raised op rounds nothing the traced one did not."""
    if op.kind != "mlx.Multiply":
        return None
    for a, b in (op.operands, op.operands[::-1]):
        z = _silu_of(g, a)
        norm = g.producer.get(_through_cast(g, b, "fp32"))
        if z is None or norm is None or norm.kind != "soliton.rms_norm":
            continue
        y, w = norm.operands
        z = _through_cast(g, z, "fp32")
        if tuple(g.values[z].shape) != tuple(g.values[y].shape):
            continue
        return _op(op, "soliton.gated_rms_norm", [y, z, w],
                   {"eps": norm.attrs["eps"], "dtype": g.values[op.results[0]].dtype}, parts=[norm])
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
    """(the (B, H, L, ·) source, the Unflatten's (Hk, H / Hk)) of a GQA-grouped (B, Hk, H / Hk, L, ·) value, or
    (v, None) when it is not grouped."""
    op = g.made_by(v, "mlx.Unflatten")
    if op is not None and op.attrs["axis"] == 1:
        return op.operands[0], tuple(op.attrs["shape"])
    return v, None


def _kv_source(g, v, keys, groups):
    """The (B, Hk, S, D) cache that MLX's attention fallback reads through ExpandDims(2) (required when the queries
    are grouped into `groups` = (Hk, H / Hk), so that query head h reads KV head h // (H / Hk)), then for keys a
    transpose of the last two axes, then a broadcast over the group; None when v is not read that way."""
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
    elif groups is not None:
        return None
    if groups is not None and g.values[v].shape[1] != groups[0]:
        return None
    return v


def decomposed_attention(g, op):
    """MLX's attention fallback (head_dim 256 at prefill): q·scale, grouped by KV head; scores q·kᵀ; an additive mask
    added; a softmax over the keys; times v; the groups flattened back into heads."""
    if op.kind != "mlx.Flatten" or (op.attrs["start_axis"], op.attrs["end_axis"]) != (1, 2):
        return None
    pv = g.made_by(op.operands[0], "mlx.Matmul")
    softmax = g.made_by(pv.operands[0], "mlx.Softmax") if pv is not None else None
    if softmax is None or softmax.attrs.get("axes") != [-1]:
        return None
    scores, mask, mask_groups = softmax.operands[0], None, None
    add = g.made_by(scores, "mlx.Add")
    if add is not None:
        for s, m in (add.operands, add.operands[::-1]):
            if g.made_by(s, "mlx.Matmul") is not None:
                scores, (mask, mask_groups) = s, _grouped(g, m)
                break
        else:
            return None
        b = g.made_by(mask, "mlx.Broadcast")
        mask = b.operands[0] if b is not None else mask
        if g.values[mask].dtype not in ("fp32", "fp16", "bf16"):
            return None
    qk = g.made_by(scores, "mlx.Matmul")
    if qk is None:
        return None
    grouped, groups = _grouped(g, qk.operands[0])
    scaled = g.made_by(grouped, "mlx.Multiply")
    if scaled is None or (groups is not None and groups[0] * groups[1] != g.values[grouped].shape[1]) or \
            (mask_groups is not None and mask_groups != groups):
        return None
    found = [(g.scalar(c), q) for c, q in (scaled.operands, scaled.operands[::-1]) if g.scalar(c) is not None]
    if not found:
        return None
    scale, q = found[0]
    k, v = _kv_source(g, qk.operands[1], True, groups), _kv_source(g, pv.operands[1], False, groups)
    if k is None or v is None or any(len(g.values[t].shape) != 4 for t in (q, k, v)):
        return None
    attrs = {"scale": scale, "mask": "array" if mask is not None else "none"}
    return _op(op, "soliton.attention", [q, k, v, *([mask] if mask is not None else [])], attrs)


def _selects_by_lengths(g, index, lengths, rows, taps):
    """Whether `index` holds, for every real length n (each batch row's), rows clip(n, 0, rows) + 0 … taps − 2:
    mlx-lm's next conv window of a padded chunk. Checked by running its subgraph for every n from −1 to rows + 2;
    anything that fails to run declines."""
    f = subgraph(g, index, [lengths])
    if f is None:
        return False
    module, batch = ir.Module("traced", {}, [f]), g.values[lengths].shape[0]
    for n in range(-1, rows + 3):
        try:
            got = interp.run(module, "index", {lengths: interp.cast([n] * batch, "int32")})[index]
        except (interp.InterpError, ValueError, IndexError, KeyError):
            return False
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
            w.shape[2] != 1 or conv.attrs.get("flip") or \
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
                 [op.results[0], nxt.results[0]], parts=[conv, cat, nxt])
    return (raised, nxt) if raised is not None else None


ROUNDED = {"bf16": 2.0 ** -8, "fp16": 2.0 ** -10}       # how far a constant of the dtype is from its number, at most


def mean_rows(g, op):
    """The mean of each n neighbouring rows of (B, S, C) as mlx's mean traces it: the rows grouped, (B, S / n, n, C),
    summed over the group and multiplied by 1/n, as the values' dtype rounds it."""
    if op.kind != "mlx.Multiply" or (times := _times(g, op.results[0])) is None:
        return None
    total, share = times
    squeezed = g.made_by(total, "mlx.Squeeze")
    total = g.made_by(squeezed.operands[0] if squeezed is not None else total, "mlx.Reduce")
    grouped = g.made_by(total.operands[0], "mlx.Reshape") if total is not None else None
    if grouped is None or total.attrs.get("reduce_type") != "sum" or list(total.attrs["axes"]) != [2]:
        return None
    x = grouped.operands[0]
    source, shape = tuple(g.values[x].shape), tuple(g.values[grouped.results[0]].shape)
    if len(source) != 3 or len(shape) != 4 or (shape[0], shape[3]) != (source[0], source[2]) or \
            not math.isclose(share * shape[2], 1.0, rel_tol=ROUNDED.get(g.values[x].dtype, 1e-6)):
        return None
    return _op(op, "soliton.mean_rows", [x], {"rows": shape[2]}, parts=[grouped, total])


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


SINGLE = [linear, rms_norm, rope, gelu_approx, kv_write]
ROWS = [linear_of_rows]
COMPOSED = [l2_norm, weightless_rms_norm, glu_mlp, gated_rms_norm, attention, decomposed_attention, causal_conv1d,
            mean_rows, residual_add]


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
            raised, gone = raised if isinstance(raised, tuple) else (raised, None)
            if raised is None or not _types_hold(g, raised):
                continue
            if gone is not None:
                dropped.add(gone.id)
                ops = [o for o in ops if o.id != gone.id]
            op = raised
            break
        ops.append(op)
    return substitute(f, ops, {})


def _types_hold(g, op):
    """Whether the raised op's type rule gives exactly the values it takes over."""
    try:
        inferred = ir.infer(op.kind, [g.values[o] for o in op.operands], op.attrs)
    except ir.TypeRuleError:
        return False
    return inferred == [(tuple(g.values[r].shape), g.values[r].dtype) for r in op.results]


def raise_function(f):
    for patterns in (SINGLE, ROWS, COMPOSED):
        f = sweep(f, patterns)
    return f


def run(module):
    """P2 over every function of the module but the composites' reference functions, which stay their traces."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    out = consistent(module, [f if f.name in references else raise_function(f) for f in module.functions])
    out.stage = "raised"
    return out
