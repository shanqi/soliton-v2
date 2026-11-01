"""Every primitive the qwen3_5 family emits, from a real trace: mlx-lm's tiny block stack captured with MLX's export
callback (state shims, mlx-lm's pure-ops recurrence, no `contiguous`), turned into IR by a minimal importer, verified
(every op against its type rule) and replayed in the interpreter against MLX in float32 on the CPU. A stand-in for the
trace stage's importer (step 1.3), which replaces it."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3_5

from soliton import interp, ir

T = 32
DT = {mx.float32: "fp32", mx.float16: "fp16", mx.bfloat16: "bf16", mx.int32: "int32", mx.uint32: "uint32",
      mx.bool_: "bool"}
REDUCE = {2: "sum", 3: "prod", 4: "min", 5: "max"}
METADATA = {"family": "qwen3_5", "model_package": "qwen3_5", "source": {"repo": "tests/tiny", "revision": None},
            "mlx": "0.32.4", "mlx_lm": "0.32.2", "device_profile": None}


class LinearState:
    """mlx-lm's ArraysCache protocol over state inputs: the conv window and the recurrent state."""

    def __init__(self, conv, recurrent, lengths):
        self.cache, self.lengths, self.left_padding = [conv, recurrent], lengths, None

    def __getitem__(self, i):
        return self.cache[i]

    def __setitem__(self, i, v):
        self.cache[i] = v

    def advance(self, n):
        pass

    def make_mask(self, n):
        return None if self.lengths is None else mx.arange(n) < self.lengths[:, None]


class StaticKV:
    """mlx-lm's KVCache protocol over fixed-capacity buffers written at an array-valued offset."""

    def __init__(self, k, v, offset, mask):
        self.keys, self.values, self.offset, self.mask = k, v, offset, mask

    def update_and_fetch(self, k, v):
        self.keys = mx.slice_update(self.keys, k, self.offset, axes=(2,))
        self.values = mx.slice_update(self.values, v, self.offset, axes=(2,))
        return self.keys, self.values

    def make_mask(self, n, return_array=False, window_size=None):
        return self.mask


class NoContiguous:
    def __getattr__(self, name):
        return getattr(mx, name)

    contiguous = staticmethod(lambda x, *args, **kwargs: x)


def tiny(head_dim, quantized, dtype):
    text = {"model_type": "qwen3_5", "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 4,
            "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": head_dim, "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4, "full_attention_interval": 4, "rms_norm_eps": 1e-6, "vocab_size": 512,
            "max_position_embeddings": 4096, "tie_word_embeddings": False,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}}
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))
    if quantized:
        nn.quantize(model, group_size=64, bits=4)
    if dtype != mx.float32:
        model.set_dtype(dtype)
    model.train()                                 # mlx-lm's pure-ops recurrence, not its Metal kernel
    mx.eval(model.parameters())
    return model


def step_of(model, with_lengths):
    def step(h, offset, mask, lengths, *states):
        it, caches = iter(states), []
        for layer in model.layers:
            a, b = next(it), next(it)
            caches.append(LinearState(a, b, lengths if with_lengths else None) if layer.is_linear
                          else StaticKV(a, b, offset, mask))
        saved, qwen3_5.mx = qwen3_5.mx, NoContiguous()
        try:
            x, ssm_mask = h, caches[0].make_mask(h.shape[1])
            for layer, c in zip(model.layers, caches, strict=True):
                x = layer(x, mask=ssm_mask if layer.is_linear else mask, cache=c)
        finally:
            qwen3_5.mx = saved
        return (x, *[t for layer, c in zip(model.layers, caches, strict=True)
                     for t in ((c[0], c[1]) if layer.is_linear else (c.keys, c.values))])
    return step


def attrs_of(e, outs):
    n, a = e["name"], e["arguments"]
    table = {
        "RMSNorm": lambda: {"eps": a[0]}, "Flatten": lambda: {"start_axis": a[0], "end_axis": a[1]},
        "Transpose": lambda: {"axes": list(a[0])}, "Unflatten": lambda: {"axis": a[0], "shape": list(a[1])},
        "Reshape": lambda: {"shape": list(a[0])}, "Broadcast": lambda: {"shape": list(a[0])},
        "Squeeze": lambda: {"axes": list(a[0])}, "ExpandDims": lambda: {"axes": list(a[0])},
        "Concatenate": lambda: {"axis": a[0]}, "Split": lambda: {"indices": list(a[0]), "axis": a[1]},
        "Convolution": lambda: {"strides": list(a[0]), "padding_lo": list(a[1]), "padding_hi": list(a[2]),
                                "kernel_dilation": list(a[3]), "input_dilation": list(a[4]), "groups": a[5],
                                "flip": a[6]},
        "Reduce": lambda: {"reduce_type": REDUCE[a[0]], "axes": list(a[1])},
        "RoPE": lambda: {"dims": a[0], "traditional": a[1], "base": a[2], "scale": a[3], "forward": a[4]},
        "DynamicSliceUpdate": lambda: {"axes": list(a[0])},
        "DynamicSlice": lambda: {"axes": list(a[0]), "slice_size": list(a[1])},
        "ScaledDotProductAttention": lambda: {"scale": a[0], "do_causal": a[1]},
        "Slice": lambda: {"start": list(a[0]), "stop": list(a[1]), "strides": list(a[2])},
        "Arange": lambda: {"start": a[0], "stop": a[1], "step": a[2], "dtype": DT[outs[0][2]]},
        "GatherAxis": lambda: {"axis": a[0]}, "AsType": lambda: {"dtype": DT[outs[0][2]]},
        "QuantizedMatmul": lambda: {"group_size": a[0], "bits": a[1], "transpose": a[3]},
        "Softmax": lambda: {"axes": [-1]}, "Full": lambda: {"shape": list(outs[0][1])},
    }
    return table[n]() if n in table else {}


def capture(model, S, with_lengths, dtype=mx.float32):
    """The traced step as an IR module, its weights, and the step itself; activations and states in `dtype`."""
    args = [mx.zeros((1, S, 256), dtype), mx.array(3, dtype=mx.int32), mx.zeros((1, 1, S, T), dtype),
            mx.array([S - 1], dtype=mx.int32)]
    for layer in model.layers:
        if layer.is_linear:
            g = layer.linear_attn
            args += [mx.zeros((1, g.conv_kernel_size - 1, g.conv_dim), dtype),
                     mx.zeros((1, g.num_v_heads, g.head_v_dim, g.head_k_dim), dtype)]
        else:
            args += [mx.zeros((1, layer.self_attn.num_key_value_heads, T, layer.self_attn.head_dim), dtype)] * 2
    step = step_of(model, with_lengths)
    events = []
    mx.disable_compile()
    try:
        mx.export_function(events.append, step, *args)
    finally:
        mx.enable_compile()
    values, ops, weights, fargs, fres = {}, [], {}, [], []

    def declare(name, shape, dtype, **fields):
        values.setdefault(name, ir.Value(name, tuple(shape), DT[dtype], **fields))
        return name

    for e in events:
        if e["type"] == "inputs":
            fargs = [ir.Port(declare(n, s, d)) for n, s, d in e["inputs"]]
        elif e["type"] == "outputs":
            fres = [ir.Port(n) for n, _, _ in e["outputs"]]
        elif e["type"] == "constants":
            for n, array in e["constants"]:
                weights[n] = np.array(array.astype(mx.float32) if array.dtype == mx.bfloat16 else array)
                declare(n, array.shape, array.dtype, const={"weight": n})
        elif e["type"] == "primitive":
            for n, s, d in e["outputs"]:
                declare(n, s, d)
            operands = [n for n, _, _ in e["inputs"]]
            if e["name"] == "QuantizedMatmul":          # the IR folds scales and biases into the weight operand
                x, w, scales, biases = operands
                weights[w], operands = (weights[w], weights[scales], weights[biases]), [x, w]
            ops.append(ir.Op(f"op{len(ops)}", f"mlx.{e['name']}", operands, [n for n, _, _ in e["outputs"]],
                             attrs_of(e, e["outputs"]), {"primitive": e["name"], "params": [], "passes": []}))
    used = {o for op in ops for o in op.operands}
    refs = [ir.WeightRef(n, n, values[n].shape, {"kind": "fp32"}, None, "sha256:" + "0" * 64) for n in weights
            if n in used]
    function = ir.Function("main", "block", fargs, fres, [], [v for v in values.values() if v.weight is None or
                                                               v.id in used], ops)
    return ir.Module("traced", METADATA, [function], refs), weights, step


# head_dim, 4-bit, S, lengths, and the attention path MLX takes: fused SDPA, or decomposed into Matmul and Softmax
# (with head_dim 256, from S = 9 on the M5)
CASES = [(64, False, 1, False, "fused"), (64, False, 16, True, "fused"), (64, True, 16, True, "fused"),
         (256, False, 1, False, "fused"), (256, True, 5, False, "fused"), (256, True, 16, True, "decomposed")]


@pytest.mark.parametrize("head_dim, quantized, S, with_lengths, attention", CASES)
def test_the_trace_verifies_and_replays(head_dim, quantized, S, with_lengths, attention):
    model = tiny(head_dim, quantized, mx.float32)
    module, weights, step = capture(model, S, with_lengths)
    f = module.functions[0]
    kinds = {op.kind for op in f.ops}
    if attention == "fused":
        assert "mlx.ScaledDotProductAttention" in kinds, kinds
    else:
        assert "mlx.Softmax" in kinds and "mlx.ScaledDotProductAttention" not in kinds, kinds
    assert kinds <= set(interp.OPS) and ir.verify(module) == [], ir.verify(module)[:5]
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal((1, S, 256)).astype(np.float32), np.array(3, np.int32),
              np.where(np.arange(T)[None, :] <= 3 + np.arange(S)[:, None], 0.0, -1e9).astype(np.float32)[None, None],
              np.array([S - 1], np.int32)]
    inputs += [(rng.standard_normal(f.value_map()[p.value].shape) * 0.1).astype(np.float32) for p in f.args[4:]]
    out = interp.run(module, "main", {p.value: a for p, a in zip(f.args, inputs, strict=True)}, weights)
    with mx.stream(mx.cpu):
        expected = [np.array(o) for o in step(*[mx.array(a) for a in inputs])]
    for port, e in zip(f.results, expected, strict=True):
        np.testing.assert_allclose(out[port.value], e, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_half_precision_trace_agrees_with_every_type_rule(dtype):
    """Half-precision traces verify; their replay is float32 by the interpreter's dtype policy, so not compared."""
    module, _, _ = capture(tiny(64, True, dtype), 5, True, dtype)
    assert ir.verify(module) == [], ir.verify(module)[:5]
