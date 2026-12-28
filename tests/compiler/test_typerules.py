"""soliton.ir type rules: every op has a type rule and a reference implementation, the reference's results have the
shapes and dtype kinds its rule infers, and each rule refuses operands that do not fit."""
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pytest

from soliton import interp, ir

rng = np.random.default_rng(0)


@dataclass
class S:
    """An operand: its shape and dtype; integers are drawn below `high`; `affine` makes MLX affine codes."""
    shape: tuple
    dtype: str = "fp32"
    high: int = 2
    affine: bool = False

    def array(self):
        if self.affine:
            o, words = self.shape
            groups = words * 8 // 64
            return (rng.integers(0, 2 ** 32, self.shape, dtype=np.uint32),
                    rng.uniform(0.01, 0.1, (o, groups)).astype(np.float32), rng.uniform(-0.5, 0.5, (o, groups)).astype(
                        np.float32))
        if self.dtype == "bool":
            return rng.random(self.shape) > 0.3
        if self.dtype.startswith(("int", "uint")):
            return rng.integers(0, self.high, self.shape).astype(np.int32)
        return rng.uniform(0.5, 1.5, self.shape).astype(np.float32)


def W(o, i):
    """MLX affine int4 codes of an (o, i) weight, group 64."""
    return S((o, i // 8), "uint32", affine=True)


AFFINE = {"bits": 4, "group_size": 64}
EW, BC = [S((2, 3, 4)), S((1, 3, 1))], [S((1, 8, 1, 4)), S((1, 8, 1, 1))]
CONV = {"strides": [1], "padding_lo": [0], "padding_hi": [0], "kernel_dilation": [1], "input_dilation": [1]}
GD = [S((1, 3, 1, 4)), S((1, 3, 1, 4)), S((1, 3, 2, 4)), S((1, 3, 2)), S((1, 3, 2)), S((2,)), S((2,)), S((1, 2, 4, 4))]

SAMPLES = {
    **{f"mlx.{k}": (EW, {}) for k in ("Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum", "LogAddExp",
                                      "Power", "Equal", "NotEqual", "Greater", "GreaterEqual", "Less", "LessEqual")},
    **{f"mlx.{k}": ([S((2, 3))], {}) for k in ("Negative", "Abs", "Square", "Exp", "Log", "Sqrt", "Rsqrt", "Sigmoid",
                                                "Sin", "Cos", "Tanh")},
    "mlx.Select": ([S((2, 3), "bool"), S((2, 3)), S((1, 3))], {}),
    "mlx.AsType": ([S((2, 3))], {"dtype": "fp16"}),
    "mlx.Reshape": ([S((2, 3, 4))], {"shape": [6, -1]}),
    "mlx.Transpose": ([S((2, 3, 4))], {"axes": [2, 0, 1]}),
    "mlx.Squeeze": ([S((2, 1, 4))], {"axes": [1]}),
    "mlx.ExpandDims": ([S((2, 3))], {"axes": [0, 3]}),
    "mlx.Broadcast": ([S((1, 3))], {"shape": [2, 3]}),
    "mlx.Full": ([S(())], {"shape": [2, 3]}),
    "mlx.Arange": ([], {"start": 0, "stop": 7, "step": 2, "dtype": "int32"}),
    "mlx.Flatten": ([S((2, 3, 4))], {"start_axis": 1, "end_axis": 2}),
    "mlx.Unflatten": ([S((2, 12))], {"axis": 1, "shape": [3, -1]}),
    "mlx.Concatenate": ([S((2, 3)), S((2, 5))], {"axis": 1}),
    "mlx.Slice": ([S((4, 6))], {"start": [1, 0], "stop": [3, 6], "strides": [1, 2]}),
    "mlx.Split": ([S((2, 10))], {"indices": [3, 7], "axis": 1}),
    "mlx.SliceUpdate": ([S((4, 6)), S((2, 3))], {"start": [1, 0], "stop": [3, 6], "strides": [1, 2]}),
    "mlx.DynamicSlice": ([S((4, 6)), S((1,), "int32", 3)], {"axes": [0], "slice_size": [2, 6]}),
    "mlx.DynamicSliceUpdate": ([S((1, 2, 8, 4)), S((1, 2, 1, 4)), S((), "int32", 8)], {"axes": [2]}),
    "mlx.GatherAxis": ([S((2, 5, 3)), S((2, 2, 3), "int32", 5)], {"axis": 1}),
    "mlx.Matmul": ([S((2, 1, 3, 4)), S((5, 4, 6))], {}),
    "mlx.QuantizedMatmul": ([S((2, 128)), W(16, 128)], {**AFFINE, "transpose": True}),
    "mlx.Softmax": ([S((2, 5))], {"axes": [-1]}),
    "mlx.Reduce": ([S((2, 3, 4))], {"reduce_type": "sum", "axes": [1], "keepdims": False}),
    "mlx.RMSNorm": ([S((2, 8)), S((8,))], {"eps": 1e-6}),
    "mlx.RoPE": ([S((1, 2, 3, 8)), S((), "int32", 10)], {"dims": 4, "traditional": False, "base": 1e4, "scale": 1.0,
                                                         "forward": True}),
    "mlx.ScaledDotProductAttention": ([S((1, 4, 3, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8))],
                                      {"scale": 0.35, "do_causal": True}),
    "mlx.Convolution": ([S((1, 6, 4)), S((4, 3, 1))], {**CONV, "groups": 4, "flip": False}),
    "soliton.residual_add": ([S((1, 2, 8)), S((1, 2, 8))], {}),
    "soliton.cast": ([S((2, 3))], {"dtype": "fp16"}),
    "soliton.rms_norm": ([S((2, 8)), S((8,))], {"eps": 1e-6}),
    "soliton.kv_read": ([S((1, 2, 8, 4))], {}),
    "soliton.state_write": ([S((1, 3, 6))], {}),
    "soliton.linear": ([S((2, 128)), W(16, 128)], AFFINE),
    "soliton.lm_head": ([S((1, 32)), S((50, 32))], {}),
    "soliton.glu_mlp": ([S((2, 8)), S((12, 8)), S((12, 8)), S((8, 12))], {}),
    "soliton.gelu_approx": ([S((2, 3, 8))], {"scale": 0.8, "cubic": 0.045}),
    "soliton.embedding": ([W(10, 64), S((2, 3), "int32", 10)], {**AFFINE, "dtype": "fp16"}),
    "soliton.l2_norm": ([S((2, 8))], {"eps": 1e-6, "scale": 0.5}),
    "soliton.gated_rms_norm": ([S((2, 8)), S((2, 8)), S((8,))], {"eps": 1e-6}),
    "soliton.rope": ([S((1, 2, 3, 8)), S((), "int32", 10)], {"dims": 4, "base": 1e4}),
    "soliton.rotate": ([S((1, 2, 3, 8)), S((1, 1, 4, 3)), S((1, 1, 4, 3))], {"dims": 4}),
    "soliton.attention": ([S((1, 4, 3, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8)), S((1, 1, 3, 5), "bool"),
                           S((1, 4, 3, 8))], {"scale": 0.35, "mask": "array", "output_gate": "sigmoid"}),
    "soliton.causal_conv1d": ([S((1, 5, 6)), S((1, 3, 6)), S((6, 4, 1)), S((1,), "int32", 6)], {"activation": "silu"}),
    "soliton.gated_delta": ([*GD, S((1, 3), "bool")], {}),
    "soliton.kv_write": ([S((1, 2, 8, 4)), S((1, 2, 3, 4)), S((), "int32", 5)], {"axis": 2}),
    **{f"ne.{k}": (BC, {}) for k in ("add", "sub", "mul", "real_div", "maximum", "minimum")},
    **{f"ne.{k}": ([S((1, 8, 1, 4))], {}) for k in ("exp", "log", "sqrt", "rsqrt", "sigmoid", "silu", "tanh",
                                                     "overwrite_state")},
    "ne.conv1x1": ([S((1, 8, 1, 4)), S((6, 8, 1, 1)), S((6,))], {}),
    "ne.grouped_conv1x1": ([S((1, 8, 1, 4)), S((6, 4, 1, 1))], {"groups": 2}),
    "ne.einsum": ([S((1, 8, 2, 3)), S((1, 5, 2, 8))], {"equation": "bchq,bkhc->bkhq"}),
    "soliton.mean_rows": ([S((1, 6, 8))], {"rows": 3}),
    "ne.softmax": ([S((1, 8, 1, 4))], {"axis": 1}),
    "ne.attention": ([S((1, 2, 8, 3)), S((1, 2, 8, 5)), S((1, 2, 4, 5)), S((1, 1, 1, 5))], {"scale": 0.5}),
    **{f"ne.reduce_{k}": ([S((1, 8, 1, 4))], {"axes": [1], "keep_dims": True}) for k in ("sum", "mean", "max")},
    "ne.reshape": ([S((1, 8, 1, 4))], {"shape": [1, 2, 4, 4]}),
    "ne.transpose": ([S((1, 8, 1, 4))], {"perm": [0, 3, 2, 1]}),
    "ne.concat": ([S((1, 8, 1, 4)), S((1, 8, 1, 2))], {"axis": 3}),
    "ne.slice": ([S((1, 8, 1, 4))], {"begin": [0, 2, 0, 0], "end": [1, 6, 1, 4]}),
    "ne.matmul": ([S((1, 2, 8, 3)), S((1, 2, 8, 5))], {"transpose_x": True}),
    "ne.blend_state": ([S((1, 8, 1, 6)), S((1, 8, 1, 2)), S((1, 1, 2, 6))], {}),
    "host.embedding_lookup": ([S((10, 8)), S((3,), "int32", 10)], {}),
    "host.rope_tables": ([S((3,), "int32", 50)], {"dims": 8, "base": 1e4}),
    "host.image_patches": ([S((2, 9, 8)), S((30, 40, 3), "uint8", 256)],
                           {"patch": 4, "cell": 3, "patches": 27, "dims": 8, "base": 100.0}),
    "host.make_mask": ([S((), "int32", 6), S((), "int32", 3)], {"pattern": "readonly_io", "capacity": 6, "chunk": 3}),
    "host.kv_window": ([S((1, 8, 1, 6)), S((), "int32", 5)], {"window": 4}),
    "host.cluster_sample": ([S((1, 5, 1, 1)), S((1, 8, 1, 1)), S((10, 8)), S((10,), "int32", 10)],
                            {"clusters": 5, "top": 2}),
    "host.kv_onehot": ([S((), "int32", 4), S((), "int32", 3)], {"capacity": 6, "chunk": 2}),
    "host.row_mask": ([S((), "int32", 4)], {"chunk": 4}),
    "host.conv_select": ([S((), "int32", 5)], {"window": 3, "chunk": 4}),
    "host.kv_store": ([S((1, 8, 1, 6)), S((1, 8, 1, 2)), S((), "int32", 4), S((), "int32", 3)], {}),
    "host.logits_merge": ([S((1, 5, 1, 2)), S((1, 7, 1, 2))], {}),
    "host.sample": ([S((2, 9))], {"method": "greedy"}),
}


def kind_of(dtype):
    return "bool" if dtype == "bool" else "float" if dtype in ir.typerules.FLOATS else "int"


def numpy_kind(array):
    return {"b": "bool", "f": "float"}.get(np.asarray(array).dtype.kind, "int")


def test_every_op_has_a_rule_a_reference_and_a_sample():
    assert set(ir.RULES) == set(interp.OPS) == set(SAMPLES)


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_the_reference_agrees_with_the_rule(kind):
    specs, attrs = SAMPLES[kind]
    inferred = ir.infer(kind, specs, attrs)
    results = interp.OPS[kind]([s.array() for s in specs], attrs)
    assert len(results) == len(inferred)
    for array, (shape, dtype) in zip(results, inferred, strict=True):
        assert np.shape(array) == shape, (kind, np.shape(array), shape)
        assert numpy_kind(array) == kind_of(dtype), (kind, np.asarray(array).dtype, dtype)


@pytest.mark.parametrize("kind, specs, attrs, expected", [
    ("mlx.Add", [S((2, 3)), S((2, 4))], {}, "do not broadcast"),
    ("mlx.Matmul", [S((2, 3)), S((4, 5))], {}, "inner dimensions"),
    ("mlx.Reshape", [S((2, 3))], {"shape": [4, 2]}, "cannot reshape"),
    ("mlx.Squeeze", [S((2, 3))], {"axes": [1]}, "not all 1"),
    ("mlx.Transpose", [S((2, 3))], {"axes": [0, 0]}, "not a permutation"),
    ("mlx.Split", [S((2, 10))], {"indices": [7, 3], "axis": 1}, "not increasing"),
    ("mlx.QuantizedMatmul", [S((2, 64)), W(16, 128)], AFFINE, "input width"),
    ("mlx.QuantizedMatmul", [S((2, 64)), S((16, 64))], AFFINE, "affine codes"),
    ("mlx.RoPE", [S((1, 2, 3, 8)), S((), "fp32")], {"dims": 4, "base": 1e4}, "one integer"),
    ("mlx.RoPE", [S((1, 2, 3, 8)), S((), "int32")], {"dims": 16, "base": 1e4}, "rotates 16 of 8"),
    ("mlx.ScaledDotProductAttention", [S((1, 3, 2, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8))], {"scale": 1.0},
     "not a multiple"),
    ("soliton.attention", [S((1, 4, 3, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8)), S((2, 1, 3, 5), "bool")],
     {"scale": 1.0, "mask": "array"}, "does not broadcast to"),
    ("soliton.linear", [S((2, 8)), S((16, 8), "uint32")], {"bits": 4}, "needs the bits and group_size attrs"),
    ("soliton.embedding", [W(10, 64), S((3,), "int32")], AFFINE, "needs the dtype attr"),
    ("soliton.attention", [S((1, 4, 3, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8))], {"scale": 1.0, "mask": "array"},
     "takes 4 operands"),
    ("soliton.gated_delta", [*GD[:7], S((1, 2, 4, 3))], {}, "the state"),
    ("soliton.causal_conv1d", [S((1, 5, 6)), S((1, 2, 6)), S((6, 4, 1))], {}, "window against the kernel"),
    ("soliton.causal_conv1d", [S((1, 5, 6)), S((1, 3, 6)), S((6, 4, 1)), S((1, 1, 7, 3))], {}, "the selection"),
    ("soliton.rotate", [S((1, 2, 3, 8)), S((1, 1, 4, 2)), S((1, 1, 4, 2))], {"dims": 4}, "a table .* is not"),
    ("soliton.rotate", [S((1, 2, 3, 8)), S((1, 1, 4, 3)), S((1, 1, 4, 3))], {"dims": 4, "traditional": True},
     "only the rotate-half form"),
    ("soliton.kv_write", [S((1, 2, 8, 4)), S((1, 3, 1, 4)), S((), "int32")], {}, "axis 1 of the new rows"),
    ("ne.conv1x1", [S((1, 8, 1, 4)), S((6, 8, 3, 1))], {}, "a 1x1 kernel"),
    ("ne.grouped_conv1x1", [S((1, 8, 1, 4)), S((6, 8, 1, 1))], {"groups": 2}, "input channels"),
    ("ne.einsum", [S((1, 8, 2, 3)), S((1, 5, 2, 7))], {"equation": "bchq,bkhc->bkhq"}, "index c"),
    ("ne.blend_state", [S((1, 8, 1, 6)), S((1, 8, 1, 2)), S((1, 1, 3, 6))], {}, "write matrix"),
    ("host.sample", [S((2, 3, 4))], {}, "needs rank 2"),
    ("soliton.mean_rows", [S((1, 7, 8))], {"rows": 3}, "7 rows are not groups of 3"),
    ("ne.attention", [S((1, 2, 8, 3)), S((1, 2, 6, 5)), S((1, 2, 4, 5))], {"scale": 1.0}, "head dim"),
    ("ne.attention", [S((1, 4, 8, 3)), S((1, 2, 8, 5)), S((1, 2, 4, 5))], {"scale": 1.0}, "heads of queries"),
    ("ne.attention", [S((1, 2, 8, 3)), S((1, 2, 8, 5)), S((1, 2, 4, 5)), S((1, 1, 1, 4))], {"scale": 1.0},
     "broadcast"),
    ("host.image_patches", [S((2, 9, 8)), S((30, 40, 3), "uint8")],
     {"patch": 4, "cell": 3, "patches": 20, "dims": 8, "base": 100.0}, "20 patches are not cells of 3 by 3"),
    ("host.image_patches", [S((2, 8, 8)), S((30, 40, 3), "uint8")],
     {"patch": 4, "cell": 3, "patches": 27, "dims": 8, "base": 100.0}, "8 learned positions for up to 9 patches"),
    ("host.image_patches", [S((2, 9, 8)), S((30, 40, 3))],
     {"patch": 4, "cell": 3, "patches": 27, "dims": 8, "base": 100.0}, "a picture of 8-bit pixels"),
    ("soliton.nonexistent", [], {}, "has no type rule"),
    ("mlx.RMSNorm", [S((2, 8)), S((8, 8))], {"eps": 1e-6}, "needs rank 0 or 1"),
    ("mlx.RMSNorm", [S((2, 8))], {}, "needs the eps attr"),
    ("mlx.ExpandDims", [S((2, 3))], {"axes": [1, 1]}, "repeat an axis"),
    ("mlx.Reshape", [S((2, 3))], {"shape": [4, -1]}, "cannot reshape"),
    ("mlx.Slice", [S((5,))], {"start": [0], "stop": [5], "strides": [0]}, "stride is 0"),
    ("mlx.RoPE", [S((1, 2, 3, 8)), S((), "int32")], {"dims": 4}, "needs the base attr"),
    ("mlx.ScaledDotProductAttention", [S((1, 4, 3, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8))], {}, "needs the scale attr"),
    ("soliton.attention", [S((1, 4, 3, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8))], {"mask": "none"},
     "needs the scale attr"),
    ("soliton.attention", [S((1, 4, 3, 8)), S((1, 2, 5, 8)), S((1, 2, 5, 8))], {"scale": 1.0, "mask": "sliding"},
     "mask kind 'sliding'"),
    ("soliton.l2_norm", [S((2, 8))], {}, "needs the eps attr"),
    ("soliton.cast", [S((2, 3))], {"dtype": "fp8"}, "unknown dtype"),
    ("soliton.gated_delta", [*GD[:3], S((1, 3, 5, 2)), *GD[4:]], {}, "needs rank 3"),
    ("soliton.gated_delta", [*GD[:5], S((3, 2)), *GD[6:]], {}, "needs rank 1"),
    ("soliton.causal_conv1d", [S((1, 5, 6)), S((1, 3, 6)), S((6, 4, 3))], {}, "depthwise weight's last axis"),
    ("soliton.causal_conv1d", [S((1, 5, 6)), S((2, 3, 6)), S((6, 4, 1))], {}, "batch of the window"),
    ("soliton.linear", [S((2, 8)), S((16, 8)), S((1, 16))], {}, "needs rank 1"),
    ("soliton.rope", [S((1, 2, 3, 8)), S((), "int32")], {"dims": 4, "base": 1e4, "inverse_frequencies": [1.0, 0.0]},
     "a base and inverse frequencies"),
    ("soliton.rope", [S((1, 2, 3, 8)), S((), "int32")], {"dims": 4, "inverse_frequencies": [1.0]},
     "1 inverse frequencies for 4 dims"),
    ("host.make_mask", [S((), "int32")], {"pattern": "readonly_io", "capacity": 8, "chunk": 1, "window": 4},
     "window"),
    ("host.kv_window", [S((1, 8, 1, 6)), S((), "int32")], {"window": 7}, "a window of 7 over 6 columns"),
    ("host.kv_window", [S((1, 8, 1, 6))], {"window": 4}, "takes a cache and the offset"),
    ("host.kv_window", [S((1, 8, 1, 6)), S((1, 4, 1, 7)), S((), "int32")], {"window": 4}, "a cache .* beside one"),
    ("host.kv_store", [S((1, 8, 1, 6)), S((1, 4, 1, 6)), S((1, 11, 1, 2)), S((), "int32")], {"caches": 2},
     "new columns"),
    ("host.kv_store", [S((1, 8, 1, 6)), S((1, 8, 1, 2)), S((), "int32")], {"caches": 0}, "a store into 0 caches"),
    ("host.make_mask", [S((), "int32")], {"pattern": "paged", "capacity": 8, "chunk": 1}, "KV pattern 'paged'"),
    ("host.make_mask", [S((), "int32")], {"pattern": "state_blend", "capacity": 4, "chunk": 2, "window": 4},
     "one row after a write"),
    ("host.kv_window", [S((1, 8, 1, 6)), S((), "int32")], {"window": 4, "pattern": "paged"}, "KV pattern 'paged'"),
    ("host.cluster_sample", [S((1, 4, 1, 1)), S((1, 8, 1, 1)), S((10, 8)), S((10,), "int32")],
     {"clusters": 4, "top": 2}, "10 tokens in 4 clusters"),
    ("host.cluster_sample", [S((1, 5, 1, 1)), S((1, 7, 1, 1)), S((10, 8)), S((10,), "int32")],
     {"clusters": 5, "top": 2}, "a row"),
])
def test_rules_refuse_operands_that_do_not_fit(kind, specs, attrs, expected):
    with pytest.raises(ir.TypeRuleError, match=expected):
        ir.infer(kind, specs, attrs)


def test_symbolic_dimensions():
    cache, new = S((1, 2, "T", 4)), S((1, 2, 1, 4))
    assert ir.infer("soliton.kv_write", [cache, new, S((), "int32")], {}) == [((1, 2, "T", 4), "fp32")]
    (shape, _), = ir.infer("mlx.Concatenate", [cache, new], {"axis": 2})
    assert shape == (1, 2, None, 4)                         # T + 1 is no symbol: unknown, and matches any dimension
    assert ir.typerules.matches((1, 2, "T", 4), shape) and not ir.typerules.matches((1, 2, 4), shape)
    with pytest.raises(ir.TypeRuleError, match="do not broadcast"):     # distinct symbols never match
        ir.infer("mlx.Add", [S((1, "T")), S((1, "S"))], {})


@pytest.mark.parametrize("dtypes, expected", [
    (("fp16", "fp16"), "fp16"), (("fp16", "fp32"), "fp32"), (("fp16", "bf16"), "fp32"), (("bool", "fp16"), "fp16"),
    (("int32", "fp16"), "fp16"), (("uint8", "int8"), "int16"), (("uint8", "uint32"), "uint32"), (("bool",), "bool"),
])
def test_promotion_follows_mlx(dtypes, expected):
    assert ir.typerules.promote(*dtypes) == expected


def test_rms_norm_takes_the_scalar_weight_mlx_emits():
    """mx.fast.rms_norm(x, None, eps), as mlx-lm's normalize_qk calls it, traces as RMSNorm(x, 1.0) with a scalar."""
    assert ir.infer("mlx.RMSNorm", [S((1, 1, 2, 32)), S(())], {"eps": 1e-6}) == [((1, 1, 2, 32), "fp32")]


def test_the_transpose_attrs_of_each_tier():
    assert ir.infer("mlx.Transpose", [S((2, 3, 4))], {"axes": [2, 0, 1]}) == [((4, 2, 3), "fp32")]
    with pytest.raises(KeyError, match="perm"):                # the verifier reports it as a missing attr
        ir.infer("ne.transpose", [S((1, 8, 1, 4))], {"axes": [0, 3, 2, 1]})


def recorded_slices(n):
    """(start, stop, stride) as MLX records x[start:stop:step] for an axis of n, with MLX's own result."""
    x = mx.arange(n).astype(mx.float32)
    found = []
    for step in (-3, -2, -1, 1, 2, 3):
        for start in [None, *range(-n - 2, n + 2)]:
            for stop in [None, *range(-n - 2, n + 2)]:
                events = []
                mx.export_function(events.append, lambda t, sl=slice(start, stop, step): t[sl], x)
                prims = [e for e in events if e.get("type") == "primitive"]
                if prims and prims[0]["name"] == "Slice":
                    (a,), (b,), (s,) = prims[0]["arguments"]
                    found.append((a, b, s, np.array(x[start:stop:step])))
    return found


@pytest.mark.parametrize("n", [5, 6])
def test_slices_have_the_lengths_mlx_records(n):
    """Every slice of an n-axis MLX records, negative strides included (x[::-1] records start n-1, stop -n-1; a
    negative recorded start under a negative stride is empty), sized by the rule and cut by the reference as MLX."""
    cases = recorded_slices(n)
    assert len(cases) > 400
    for a, b, s, expected in cases:
        attrs = {"start": [a], "stop": [b], "strides": [s]}
        (shape, _), = ir.infer("mlx.Slice", [S((n,))], attrs)
        assert shape == expected.shape, (a, b, s)
        np.testing.assert_array_equal(interp.OPS["mlx.Slice"]([np.arange(n, dtype=np.float32)], attrs)[0], expected)


@pytest.mark.parametrize("state", ["fp32", "fp16"])
def test_the_gated_delta_state_comes_out_float32(state):
    """mlx-lm's pure-ops recurrence, the composite's reference, computes its gates in float32, so the next state is
    float32 whatever the state's dtype; the output keeps q's dtype."""
    specs = [S(s.shape, "bf16") for s in GD[:5]] + [S((2,)), S((2,), "bf16"), S((1, 2, 4, 4), state)]
    assert ir.infer("soliton.gated_delta", specs, {}) == [((1, 3, 2, 4), "bf16"), ((1, 2, 4, 4), "fp32")]


@pytest.mark.parametrize("dtype", ["uint2", "uint4"])
def test_a_palettized_table_is_read_by_projections_only(dtype):
    """A palettized weight stands for its rows' table entries, which a projection reads through the conv P6 makes; an
    embedding's gather would read the indices themselves."""
    w = ir.Value("w", (32, 16), dtype, const={"weight": "w"})
    assert ir.infer("soliton.linear", [ir.Value("x", (1, 3, 16), "fp16"), w], {}) == [((1, 3, 32), "fp16")]
    with pytest.raises(ir.TypeRuleError, match="palettized table cannot be gathered"):
        ir.infer("soliton.embedding", [w, ir.Value("ids", (3,), "int32")], {})


def test_a_scaled_weight_is_read_by_projections_only():
    """An int8 weight stands for its codes times its rows' scales (int8-pc), which a projection reads through the conv
    P6 makes; an embedding's gather would read the codes themselves."""
    w = ir.Value("w", (32, 16), "int8", const={"weight": "w"})
    assert ir.infer("soliton.linear", [ir.Value("x", (1, 3, 16), "fp16"), w], {}) == [((1, 3, 32), "fp16")]
    with pytest.raises(ir.TypeRuleError, match="scaled table cannot be gathered"):
        ir.infer("soliton.embedding", [w, ir.Value("ids", (3,), "int32")], {})
    with pytest.raises(ir.TypeRuleError, match="float, affine codes, palettized indices or scaled codes, not int16"):
        ir.infer("soliton.linear", [ir.Value("x", (1, 3, 16), "fp16"), ir.Value("w", (32, 16), "int16")], {})


def test_a_lookup_takes_a_range_of_a_tables_columns_and_a_scale():
    table, ids = S((10, 8)), S((3,), "int32", 10)
    assert ir.infer("host.embedding_lookup", [table, ids], {"scale": 2.5}) == [((1, 8, 1, 3), "fp32")]
    assert ir.infer("host.embedding_lookup", [table, ids], {"columns": [2, 6]}) == [((1, 4, 1, 3), "fp32")]
    for columns in ([2, 2], [-1, 4], [4, 9]):
        with pytest.raises(ir.TypeRuleError, match="columns .* of 8"):
            ir.infer("host.embedding_lookup", [table, ids], {"columns": columns})
    for scale in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ir.TypeRuleError, match="a scale of"):
            ir.infer("host.embedding_lookup", [table, ids], {"scale": scale})


def test_a_window_and_a_store_of_several_caches_hold_all_their_channels():
    caches, at = [S((1, 8, 1, 6)), S((1, 4, 1, 6))], S((), "int32", 3)
    assert ir.infer("host.kv_window", [*caches, at], {"window": 4}) == [((1, 12, 1, 4), "fp32")]
    assert ir.infer("host.kv_store", [*caches, S((1, 12, 1, 2)), at], {"caches": 2}) == [
        ((1, 8, 1, 6), "fp32"), ((1, 4, 1, 6), "fp32")]
