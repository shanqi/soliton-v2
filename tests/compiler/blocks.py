"""IR builders for the compiler tests: functions written op by op, with every result's type taken from the type rules.

gated_delta_reference() is the pure-ops form of mlx-lm's gated_delta_update (its ops path, one step per token), the
reference function of the `soliton.gated_delta` composite; linear_block() is the traced DeltaNet block of the
`traced-linear-block` fixture (schemas/fixtures/valid/soliton-ir/)."""
import hashlib

from soliton import ir

METADATA = {"family": "qwen3_5", "model_package": "qwen3_5", "source": {"repo": "tests/fixtures/qwen3_5-tiny-4bit",
            "revision": None}, "mlx": "0.32.4", "mlx_lm": "0.32.2", "device_profile": None,
            "trace": {"device": "gpu", "entry": "decode", "seq_len": 1, "capacity": None}}


def digest(text):
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


class Builder:
    """Values and ops of one function; op() declares its results from the type rules."""

    def __init__(self, prefix):
        self.prefix, self.values, self.ops = prefix, [], []

    def value(self, shape, dtype="fp32", **fields):
        v = ir.Value(f"{self.prefix}{len(self.values)}", tuple(shape), dtype, **fields)
        self.values.append(v)
        return v.id

    def get(self, vid):
        return next(v for v in self.values if v.id == vid)

    def op(self, kind, *operands, params=(), composite=None, **attrs):
        values = {v.id: v for v in self.values}
        results = [self.value(shape, dtype) for shape, dtype in ir.infer(kind, [values[o] for o in operands], attrs)]
        provenance = {"params": list(params), "passes": []}
        if kind.startswith("mlx."):
            provenance = {"primitive": kind[4:], **provenance}
        self.ops.append(ir.Op(f"{self.prefix}op{len(self.ops)}", kind, list(operands), results, attrs, provenance,
                              composite))
        return results[0] if len(results) == 1 else results

    def function(self, name, entry, args, results, states=()):
        return ir.Function(name, entry, args, results, list(states), self.values, self.ops)


def gated_delta_reference(name="gated_delta_reference", S=1, Hk=1, Dk=16, Hv=4, Dv=16, a_log="fp32", dt_bias="fp32",
                          masked=False):
    """mlx-lm's gated_delta_update(q, k, v, a, b, A_log, dt_bias, state[, mask]) in mlx.* ops: the gates, the key
    heads repeated to the value heads, then per token the decay, the delta rule and the readout."""
    f = Builder("r")
    q_in, k_in = f.value((1, S, Hk, Dk)), f.value((1, S, Hk, Dk))
    v, a, b = f.value((1, S, Hv, Dv)), f.value((1, S, Hv)), f.value((1, S, Hv))
    alog, dtb, state = f.value((Hv,), a_log), f.value((Hv,), dt_bias), f.value((1, Hv, Dv, Dk))
    mask = f.value((1, S), "bool") if masked else None
    zero = f.value((), const={"inline": 0.0})
    beta = f.op("mlx.Sigmoid", b)
    softplus = f.op("mlx.LogAddExp", f.op("mlx.Add", a, dtb), zero)
    g = f.op("mlx.Exp", f.op("mlx.Negative", f.op("mlx.Multiply", f.op("mlx.Exp", f.op("mlx.AsType", alog,
                                                                                           dtype="fp32")), softplus)))
    q, k = q_in, k_in
    if Hv > Hk:
        q, k = (f.op("mlx.Reshape", f.op("mlx.Broadcast", f.op("mlx.ExpandDims", t, axes=[3]),
                                         shape=[1, S, Hk, Hv // Hk, Dk]), shape=[1, S, Hv, Dk]) for t in (q, k))

    def step(t, x):
        shape = f.get(x).shape
        start, stop = [0, t, *[0] * (len(shape) - 2)], [shape[0], t + 1, *shape[2:]]
        return f.op("mlx.Squeeze", f.op("mlx.Slice", x, start=start, stop=stop, strides=[1] * len(shape)), axes=[1])

    ys, s = [], state
    for t in range(S):
        qt, kt, vt, gt, bt = (step(t, x) for x in (q, k, v, g, beta))
        s1 = f.op("mlx.Multiply", s, f.op("mlx.ExpandDims", gt, axes=[2, 3]))
        kk = f.op("mlx.ExpandDims", kt, axes=[2])
        memory = f.op("mlx.Reduce", f.op("mlx.Multiply", s1, kk), reduce_type="sum", axes=[3], keepdims=False)
        delta = f.op("mlx.Multiply", f.op("mlx.Subtract", vt, memory), f.op("mlx.ExpandDims", bt, axes=[2]))
        s2 = f.op("mlx.Add", s1, f.op("mlx.Multiply", kk, f.op("mlx.ExpandDims", delta, axes=[3])))
        y = f.op("mlx.Reduce", f.op("mlx.Multiply", s2, f.op("mlx.ExpandDims", qt, axes=[2])), reduce_type="sum",
                 axes=[3], keepdims=False)
        ys.append(f.op("mlx.ExpandDims", y, axes=[1]))
        s = f.op("mlx.Select", f.op("mlx.ExpandDims", step(t, mask), axes=[1, 2, 3]), s2, s) if masked else s2
    y = ys[0] if S == 1 else f.op("mlx.Concatenate", *ys, axis=1)
    args = [q_in, k_in, v, a, b, alog, dtb, state] + ([mask] if masked else [])
    return f.function(name, "reference", [ir.Port(x) for x in args], [ir.Port(y), ir.Port(s)])


def linear_block(D=64, Hk=1, Dk=16, Hv=4, Dv=16, K=4):
    """A traced Gated DeltaNet block without its gated norm and output projection (Hv * Dv = D, so the residual adds
    directly): RMSNorm, the input projection, the causal conv with its window state, SiLU, the composite and the
    residual."""
    qkv = 2 * Hk * Dk + Hv * Dv
    rows = qkv + 2 * Hv
    weights = [("norm", "model.layers.0.input_layernorm.weight", (D,), {"kind": "bf16"}),
               ("in_proj", "model.layers.0.linear_attn.in_proj.weight", (rows, D // 8),
                {"kind": "affine", "bits": 4, "group_size": 64}),
               ("conv", "model.layers.0.linear_attn.conv1d.weight", (qkv, K, 1), {"kind": "bf16"}),
               ("A_log", "model.layers.0.linear_attn.A_log", (Hv,), {"kind": "bf16"}),
               ("dt_bias", "model.layers.0.linear_attn.dt_bias", (Hv,), {"kind": "bf16"})]
    refs = [ir.WeightRef(f"w{i}", path, shape, fmt, None, digest(path))
            for i, (_, path, shape, fmt) in enumerate(weights)]
    f = Builder("v")
    x = f.value((1, 1, D), role="hidden")
    window, state = f.value((1, K - 1, qkv)), f.value((1, Hv, Dv, Dk))
    c = {slot: f.value(ref.shape, "uint32" if fmt["kind"] == "affine" else "bf16", const={"weight": ref.id})
         for (slot, _, _, fmt), ref in zip(weights, refs, strict=True)}
    params = {slot: [path] for slot, path, _, _ in weights}
    h = f.op("mlx.RMSNorm", x, c["norm"], params=params["norm"], eps=1e-6)
    proj = f.op("mlx.QuantizedMatmul", h, c["in_proj"], params=params["in_proj"], bits=4, group_size=64, transpose=True)
    mixed, b, a = f.op("mlx.Split", proj, indices=[qkv, qkv + Hv], axis=-1)
    rows_in = f.op("mlx.Concatenate", window, mixed, axis=1)
    next_window = f.op("mlx.Slice", rows_in, start=[0, 1, 0], stop=[1, K, qkv], strides=[1, 1, 1])
    conv = f.op("mlx.Convolution", rows_in, c["conv"], params=params["conv"], strides=[1], padding_lo=[0],
                padding_hi=[0], kernel_dilation=[1], input_dilation=[1], groups=qkv, flip=False)
    act = f.op("mlx.Multiply", conv, f.op("mlx.Sigmoid", conv))
    q, k, v = f.op("mlx.Split", act, indices=[Hk * Dk, 2 * Hk * Dk], axis=-1)
    q, k = (f.op("mlx.Reshape", t, shape=[1, 1, Hk, Dk]) for t in (q, k))
    v = f.op("mlx.Reshape", v, shape=[1, 1, Hv, Dv])
    y, next_state = f.op("soliton.gated_delta", q, k, v, a, b, c["A_log"], c["dt_bias"], state,
                         params=params["A_log"] + params["dt_bias"],
                         composite={"reference": "gated_delta_reference", "version": 1}, key_heads=Hk, value_heads=Hv)
    out = f.op("mlx.Add", x, f.op("mlx.Reshape", y, shape=[1, 1, D]))
    f.get(out).role = "hidden"
    block = f.function("block_linear", "block",
                       [ir.Port(x, "hidden"), ir.Port(window, "conv", "conv[0]"), ir.Port(state, "recurrent",
                                                                                          "recurrent[0]")],
                       [ir.Port(out, "hidden"), ir.Port(next_window, "conv_out", "conv[0]"),
                        ir.Port(next_state, "recurrent_out", "recurrent[0]")], states=["conv[0]", "recurrent[0]"])
    reference = gated_delta_reference(Hk=Hk, Dk=Dk, Hv=Hv, Dv=Dv, a_log="bf16", dt_bias="bf16")
    states = [ir.StateDecl("conv[0]", "conv", (1, K - 1, qkv), "fp16", "fixed", "overwrite"),
              ir.StateDecl("recurrent[0]", "recurrent", (1, Hv, Dv, Dk), "fp16", "fixed", "overwrite")]
    bindings = {slot: ref.id for (slot, *_), ref in zip(weights, refs, strict=True)}
    template = ir.Template("linear_block", digest("linear_block"), "block_linear", [w[0] for w in weights],
                           [ir.Instance("layer0", bindings)])
    return ir.Module("traced", METADATA, [block, reference], refs, states, [template])
