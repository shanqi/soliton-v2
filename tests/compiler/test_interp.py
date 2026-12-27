"""soliton.interp: reference implementations against MLX and mlx-lm (float32 on the CPU, so no TF32), composites
against their reference functions, the lowered tier against the semantic tier, and running functions."""
import json
import pathlib
from types import SimpleNamespace

import blocks
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from soliton import interp, ir
from soliton.interp import reference

FIXTURE = (pathlib.Path(__file__).resolve().parents[2] / "schemas" / "fixtures" / "valid" / "soliton-ir"
           / "traced-linear-block.json")
OPS = interp.OPS
rng = np.random.default_rng(0)


def mlx_cpu(fn, *arrays):
    with mx.stream(mx.cpu):
        out = fn(*(mx.array(a) for a in arrays))
        return tuple(np.array(o) for o in out) if isinstance(out, tuple) else np.array(out)


def normal(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def quantized(o, i, bits, group_size):
    w = mx.array(normal(o, i))
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    return np.array(wq), np.array(scales), np.array(biases)


def close(a, b, tol=1e-5):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


# ---------------------------------------------------------------------------------------------- mlx.* against MLX
@pytest.mark.parametrize("bits, group_size", [(4, 64), (4, 32), (8, 64)])
def test_affine_dequantization_matches_mlx(bits, group_size):
    wq, s, b = quantized(64, 256, bits, group_size)
    expected = mlx_cpu(lambda q, ss, bb: mx.dequantize(q, ss, bb, group_size=group_size, bits=bits), wq, s, b)
    np.testing.assert_array_equal(reference.dequantize_affine(wq, s, b, bits, group_size), expected)


def test_quantized_matmul_matches_mlx():
    wq, s, b = quantized(96, 128, 4, 64)
    x = normal(2, 3, 128)
    expected = mlx_cpu(lambda xx, q, ss, bb: mx.quantized_matmul(xx, q, ss, bb, transpose=True, group_size=64, bits=4),
                       x, wq, s, b)
    close(OPS["mlx.QuantizedMatmul"]([x, (wq, s, b)], {"bits": 4, "group_size": 64, "transpose": True})[0], expected)


@pytest.mark.parametrize("kind, attrs, mlx_fn, n", [
    ("mlx.RMSNorm", {"eps": 1e-6}, lambda x, w: mx.fast.rms_norm(x, w, 1e-6), 2),
    ("mlx.Softmax", {"axes": [-1]}, lambda x: mx.softmax(x, axis=-1), 1),
    ("mlx.Sigmoid", {}, mx.sigmoid, 1),
    ("mlx.LogAddExp", {}, mx.logaddexp, 2),
    ("mlx.Tanh", {}, mx.tanh, 1),
    ("mlx.Reduce", {"reduce_type": "sum", "axes": [1], "keepdims": True},
     lambda x: mx.sum(x, axis=1, keepdims=True), 1),
    ("mlx.Reduce", {"reduce_type": "max", "axes": [2], "keepdims": False}, lambda x: mx.max(x, axis=2), 1),
    ("mlx.GreaterEqual", {}, mx.greater_equal, 2),
])
def test_reference_matches_mlx(kind, attrs, mlx_fn, n):
    arrays = [normal(2, 5, 16) for _ in range(n)]
    if kind == "mlx.RMSNorm":
        arrays[1] = arrays[1][0, 0]
    np.testing.assert_allclose(OPS[kind](arrays, attrs)[0], mlx_cpu(mlx_fn, *arrays), rtol=2e-6, atol=2e-6)


def test_shape_ops_follow_their_attrs():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    assert OPS["mlx.Transpose"]([x], {"axes": [2, 0, 1]})[0].shape == (4, 2, 3)
    assert OPS["mlx.Reshape"]([x], {"shape": [6, 4]})[0].shape == (6, 4)
    assert OPS["mlx.ExpandDims"]([x], {"axes": [0]})[0].shape == (1, 2, 3, 4)
    a, b = OPS["mlx.Split"]([x], {"indices": [1], "axis": 0})
    np.testing.assert_array_equal(OPS["mlx.Concatenate"]([a, b], {"axis": 0})[0], x)
    s = OPS["mlx.Slice"]([x], {"start": [0, 1, 0], "stop": [2, 3, 4], "strides": [1, 1, 2]})[0]
    np.testing.assert_array_equal(s, x[:, 1:3, ::2])
    np.testing.assert_array_equal(OPS["mlx.Flatten"]([x], {"start_axis": 1, "end_axis": 2})[0],
                                  mlx_cpu(lambda a: mx.flatten(a, 1, 2), x))
    np.testing.assert_array_equal(OPS["mlx.Unflatten"]([x], {"axis": 2, "shape": [2, 2]})[0],
                                  mlx_cpu(lambda a: mx.unflatten(a, 2, (2, 2)), x))


def test_indexed_reads_and_writes_match_mlx():
    buf, upd = normal(1, 2, 8, 4), normal(1, 2, 3, 4)
    np.testing.assert_array_equal(
        OPS["mlx.DynamicSliceUpdate"]([buf, upd, np.array(5, np.int32)], {"axes": [2]})[0],
        mlx_cpu(lambda b, u: mx.slice_update(b, u, mx.array(5), axes=(2,)), buf, upd))
    np.testing.assert_array_equal(
        OPS["mlx.DynamicSlice"]([buf, np.array([2], np.int32)], {"axes": [2], "slice_size": [1, 2, 3, 4]})[0],
        mlx_cpu(lambda b: mx.slice(b, mx.array([2]), axes=(2,), slice_size=(1, 2, 3, 4)), buf))
    src, idx = normal(2, 5, 3), rng.integers(0, 5, (2, 2, 3)).astype(np.int32)
    np.testing.assert_array_equal(OPS["mlx.GatherAxis"]([src, idx], {"axis": 1})[0],
                                  mlx_cpu(lambda s, i: mx.take_along_axis(s, i, axis=1), src, idx))
    cond, a, b = rng.random((2, 3)) > 0.5, normal(2, 3), normal(1, 3)
    np.testing.assert_array_equal(OPS["mlx.Select"]([cond, a, b], {})[0], mlx_cpu(mx.where, cond, a, b))


@pytest.mark.parametrize("dims, traditional, offset", [(16, False, 0), (8, False, 37), (16, True, 5)])
def test_rope_matches_mlx(dims, traditional, offset):
    x = normal(1, 3, 5, 16)
    expected = mlx_cpu(lambda a: mx.fast.rope(a, dims, traditional=traditional, base=1e7, scale=1.0, offset=offset), x)
    attrs = {"dims": dims, "traditional": traditional, "base": 1e7, "scale": 1.0}
    for kind in ("mlx.RoPE", "soliton.rope"):
        close(OPS[kind]([x, np.array(offset, np.int32)], attrs)[0], expected)


@pytest.mark.parametrize("dtype, scale, cubic", [(mx.float32, (2 / np.pi) ** 0.5, 0.044715),
                                                 (mx.bfloat16, 0.796875, 0.044677734375)])
def test_gelu_approx_matches_mlx(dtype, scale, cubic):
    """With the coefficients MLX has in each dtype; its bfloat16 arithmetic rounds every step, float32's here none."""
    x = np.linspace(-9, 9, 401, dtype=np.float32)
    got = OPS["soliton.gelu_approx"]([x], {"scale": scale, "cubic": cubic})[0]
    expected = mlx_cpu(lambda a: nn.gelu_approx(a.astype(dtype)).astype(mx.float32), x)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6 if dtype == mx.float32 else 5e-2)


def test_rope_with_frequencies_matches_mlx():
    """mlx.RoPE with an operand of its wavelengths, inf where a pair does not turn; soliton.rope and
    host.rope_tables take their inverses as an attr, 0 there."""
    x, offset = normal(1, 3, 5, 16), 37
    wavelengths = np.array([1.0, 7.5, 90.0, np.inf, np.inf, np.inf, np.inf, np.inf], np.float32)
    expected = mlx_cpu(lambda a, f: mx.fast.rope(a, 16, traditional=False, base=None, scale=1.0, offset=offset,
                                                 freqs=f), x, wavelengths)
    at = np.array(offset, np.int32)
    close(OPS["mlx.RoPE"]([x, at, wavelengths], {"dims": 16, "traditional": False, "base": 1.0, "scale": 1.0})[0],
          expected)
    inverse = [float(1 / w) for w in wavelengths]
    close(OPS["soliton.rope"]([x, at], {"dims": 16, "inverse_frequencies": inverse, "scale": 1.0})[0], expected)
    cos, sin = OPS["host.rope_tables"]([at], {"dims": 16, "inverse_frequencies": inverse, "chunk": 5,
                                              "dtype": "fp32"})
    rows = x.transpose(0, 1, 3, 2)                                           # per head (1, heads, head_dim, S)
    half = np.concatenate([-rows[:, :, 8:], rows[:, :, :8]], axis=2)
    close((rows * cos + half * sin).transpose(0, 1, 3, 2), expected)


@pytest.mark.parametrize("mask", ["causal", "bool", "additive", None])
def test_attention_matches_mlx(mask):
    q, k, v = normal(1, 4, 3, 8), normal(1, 2, 5, 8), normal(1, 2, 5, 8)
    array = {"bool": rng.random((1, 1, 3, 5)) > 0.4, "additive": normal(1, 1, 3, 5)}.get(mask)
    if mask == "bool":
        array[..., 0] = True
    extra = [] if array is None else [array]
    expected = mlx_cpu(lambda q, k, v, *m: mx.fast.scaled_dot_product_attention(
        q, k, v, scale=0.3, mask=m[0] if m else ("causal" if mask == "causal" else None)), q, k, v, *extra)
    close(OPS["mlx.ScaledDotProductAttention"]([q, k, v, *extra], {"scale": 0.3, "do_causal": mask == "causal"})[0],
          expected)
    kind = {"causal": "causal", None: "none"}.get(mask, "array")
    close(OPS["soliton.attention"]([q, k, v, *extra], {"scale": 0.3, "mask": kind})[0], expected)


@pytest.mark.parametrize("groups, stride, padding, dilation", [(6, 1, 0, 1), (2, 2, 1, 2)])
def test_convolution_matches_mlx(groups, stride, padding, dilation):
    x, w = normal(2, 9, 6), normal(4 if groups == 2 else 6, 3, 6 // groups)
    expected = mlx_cpu(lambda a, b: mx.conv1d(a, b, stride=stride, padding=padding, dilation=dilation, groups=groups),
                       x, w)
    attrs = {"strides": [stride], "padding_lo": [padding], "padding_hi": [padding], "kernel_dilation": [dilation],
             "input_dilation": [1], "groups": groups, "flip": False}
    close(OPS["mlx.Convolution"]([x, w], attrs)[0], expected)


# --------------------------------------------------------------------------------------------- soliton.* against mlx-lm
def test_the_semantic_mlp_and_gated_norm_match_mlx_lm():
    from mlx_lm.models import qwen3_next

    mx.random.seed(0)
    mlp = qwen3_next.Qwen3NextMLP(32, 64)
    norm = qwen3_next.Qwen3NextRMSNormGated(32, eps=1e-6)
    norm.weight = mx.array(rng.uniform(0.5, 1.5, 32).astype(np.float32))
    x, z = normal(1, 4, 32), normal(1, 4, 32)
    with mx.stream(mx.cpu):
        expected_mlp = np.array(mlp(mx.array(x)))
        expected_norm = np.array(norm(mx.array(x), mx.array(z)))
    weights = [np.array(m.weight) for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)]
    close(OPS["soliton.glu_mlp"]([x, *weights], {})[0], expected_mlp)
    close(OPS["soliton.gated_rms_norm"]([x, z, np.array(norm.weight)], {"eps": 1e-6})[0], expected_norm)


def test_the_semantic_ops_compose_to_gated_attention():
    """mlx-lm's gated attention (q_proj with a per-head gate, q/k RMSNorm, partial RoPE, GQA) from soliton.* ops."""
    from mlx_lm.models import qwen3_next

    args = SimpleNamespace(num_key_value_heads=2, num_attention_heads=4, head_dim=16, hidden_size=32,
                           attention_bias=False, rms_norm_eps=1e-6, partial_rotary_factor=0.25, rope_theta=1e7,
                           rope_scaling=None, max_position_embeddings=128)
    mx.random.seed(1)
    attn = qwen3_next.Qwen3NextAttention(args)
    x = normal(1, 5, 32)
    expected = mlx_cpu(lambda a: attn(a, mask="causal"), x)
    w = {n: np.array(getattr(attn, n).weight) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
    B, L, H, Hk, D = 1, 5, 4, 2, 16

    def lin(t, name):
        return OPS["soliton.linear"]([t, w[name]], {})[0]

    def norm(t, name):
        return OPS["soliton.rms_norm"]([t, w[name]], {"eps": 1e-6})[0]

    def rope(t):
        return OPS["soliton.rope"]([t, np.array(0, np.int32)], {"dims": 4, "base": 1e7})[0]

    queries, gate = np.split(lin(x, "q_proj").reshape(B, L, H, 2 * D), 2, axis=-1)
    q = rope(norm(queries, "q_norm").transpose(0, 2, 1, 3))
    k = rope(norm(lin(x, "k_proj").reshape(B, L, Hk, D), "k_norm").transpose(0, 2, 1, 3))
    v = lin(x, "v_proj").reshape(B, L, Hk, D).transpose(0, 2, 1, 3)
    out = OPS["soliton.attention"]([q, k, v, gate.transpose(0, 2, 1, 3)],
                                   {"scale": D ** -0.5, "mask": "causal", "output_gate": "sigmoid"})[0]
    close(lin(out.transpose(0, 2, 1, 3).reshape(B, L, H * D), "o_proj"), expected)


def deltanet_chain(layer, x, window, state, length=None):
    """mlx-lm's GatedDeltaNet layer from soliton.* ops: projections, the masked causal conv, the L2 norms (q carries
    the head_dim^-0.5 readout scale), the composite, the gated norm and the output projection."""
    w = {n: np.array(getattr(layer, n).weight) for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                                                         "conv1d", "norm", "out_proj")}
    B, S, _ = x.shape
    Hk, Hv, Dk, Dv = layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim

    def lin(t, name):
        return OPS["soliton.linear"]([t, w[name]], {})[0]

    qkv, z, b, a = (lin(x, n) for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"))
    mask = None if length is None else np.arange(S)[None] < length
    if mask is not None:
        qkv = qkv * mask[..., None]
    conv, window = OPS["soliton.causal_conv1d"]([qkv, window, w["conv1d"]] + ([np.array([length])] if mask is not None
                                                                              else []), {"activation": "silu"})
    q, k, v = np.split(conv, [Hk * Dk, 2 * Hk * Dk], axis=-1)
    q = OPS["soliton.l2_norm"]([q.reshape(B, S, Hk, Dk)], {"eps": 1e-6, "scale": Dk ** -0.5})[0]
    k = OPS["soliton.l2_norm"]([k.reshape(B, S, Hk, Dk)], {"eps": 1e-6})[0]
    y, state = OPS["soliton.gated_delta"]([q, k, v.reshape(B, S, Hv, Dv), a, b, np.array(layer.A_log),
                                           np.array(layer.dt_bias), state] + ([mask] if mask is not None else []), {})
    y = OPS["soliton.gated_rms_norm"]([y, z.reshape(B, S, Hv, Dv), w["norm"]], {"eps": layer.layer_norm_epsilon})[0]
    return lin(y.reshape(B, S, Hv * Dv), "out_proj"), window, state


def test_the_semantic_ops_compose_to_the_deltanet_layer():
    """Prefill (right-padded: 5 of 7 rows real), then a decode step, against mlx-lm's layer and its cache."""
    from mlx_lm.models import qwen3_5
    from mlx_lm.models.cache import ArraysCache

    config = SimpleNamespace(hidden_size=32, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=8,
                             linear_value_head_dim=8, linear_conv_kernel_dim=4, rms_norm_eps=1e-6)
    mx.random.seed(2)
    layer = qwen3_5.GatedDeltaNet(config)
    layer.train()                                                       # the ops path, not the Metal kernel
    prompt, step = normal(1, 7, 32), normal(1, 1, 32)
    cache = ArraysCache(size=2)
    cache.prepare(lengths=[5])
    with mx.stream(mx.cpu):
        expected = [np.array(layer(mx.array(prompt), cache.make_mask(7), cache))]
        expected += [np.array(cache[0]), np.array(cache[1])]
        cache.finalize()
        expected += [np.array(layer(mx.array(step), None, cache)), np.array(cache[0]), np.array(cache[1])]
    window, state = np.zeros((1, 3, layer.conv_dim), np.float32), np.zeros((1, 4, 8, 8), np.float32)
    got = list(deltanet_chain(layer, prompt, window, state, length=5))
    got += list(deltanet_chain(layer, step, got[1], got[2]))
    for g, e in zip(got, expected, strict=True):
        close(g[:, :5] if g.shape[1] == 7 else g, e[:, :5] if e.shape[1] == 7 else e, 2e-5)


def test_the_embedding_matches_mlx_lm():
    emb = nn.QuantizedEmbedding(50, 64, group_size=64, bits=4)
    emb.update({"weight": mx.array(rng.integers(0, 2 ** 32, (50, 8), dtype=np.uint32)),
                "scales": mx.array(rng.uniform(0.01, 0.1, (50, 1)).astype(np.float32)),
                "biases": mx.array(rng.uniform(-0.5, 0.5, (50, 1)).astype(np.float32))})
    ids = np.array([[3, 17, 49]], np.int32)
    expected = mlx_cpu(emb, ids)
    table = (np.array(emb.weight), np.array(emb.scales), np.array(emb.biases))
    attrs = {"bits": 4, "group_size": 64, "dtype": "fp32"}
    close(OPS["soliton.embedding"]([table, ids], attrs)[0], expected, 1e-6)
    close(OPS["host.embedding_lookup"]([table, ids[0]], attrs)[0][0, :, 0, :].T, expected[0], 1e-6)
    scaled = OPS["host.embedding_lookup"]([table, ids[0]], {**attrs, "scale": 39.25, "columns": [8, 24]})[0]
    close(scaled[0, :, 0, :].T, 39.25 * expected[0][:, 8:24], 1e-6)


def test_rope_by_host_tables_is_rope_by_positions():
    """soliton.rotate with host.rope_tables' cos and sin equals soliton.rope at the same positions, bit for bit."""
    x, attrs = normal(1, 3, 5, 16), {"dims": 8, "base": 1e4, "scale": 1.0}
    positions = np.arange(7, 12, dtype=np.int32)
    cos, sin = OPS["host.rope_tables"]([positions], {**attrs, "dtype": "fp32"})
    np.testing.assert_array_equal(OPS["soliton.rotate"]([x, cos, sin], attrs)[0],
                                  OPS["soliton.rope"]([x, np.array(7, np.int32)], attrs)[0])


def test_a_conv_window_the_host_selects_is_the_one_lengths_give():
    x, window, w = normal(1, 6, 5), normal(1, 3, 5), normal(5, 4, 1)
    for n in (0, 2, 6):
        select = OPS["host.conv_select"]([np.array([n], np.int32)], {"window": 3, "chunk": 6, "dtype": "fp32"})[0]
        by_lengths = OPS["soliton.causal_conv1d"]([x, window, w, np.array([n], np.int32)], {})
        by_select = OPS["soliton.causal_conv1d"]([x, window, w, select], {})
        for a, b in zip(by_lengths, by_select, strict=True):
            np.testing.assert_array_equal(a, b)


def test_kv_write_is_a_positional_slice_update():
    cache, new = normal(1, 2, 8, 4), normal(1, 2, 3, 4)
    np.testing.assert_array_equal(OPS["soliton.kv_write"]([cache, new, np.array(4, np.int32)], {"axis": 2})[0],
                                  mlx_cpu(lambda c, n: mx.slice_update(c, n, mx.array(4), axes=(2,)), cache, new))


# ---------------------------------------------------------------------------------------------- composites
def fixture():
    module = ir.loads(FIXTURE.read_text())
    weights = {"w0": rng.uniform(0.5, 1.5, 64).astype(np.float32), "w1": quantized(104, 64, 4, 64),
               "w2": normal(96, 4, 1, scale=0.5), "w3": rng.uniform(-1, 1, 4).astype(np.float32),
               "w4": rng.uniform(0, 1, 4).astype(np.float32)}
    inputs = {"v0": normal(1, 1, 64), "v1": normal(1, 3, 96), "v2": normal(1, 4, 16, 16, scale=0.1)}
    return module, weights, inputs


def test_the_fixture_is_the_built_block():
    assert ir.to_dict(ir.loads(FIXTURE.read_text())) == ir.to_dict(blocks.linear_block())


def test_the_traced_block_gives_the_same_results_through_its_composite_and_its_reference():
    module, weights, inputs = fixture()
    by_reference = interp.run(module, "block_linear", inputs, weights)
    by_op = interp.run(module, "block_linear", inputs, weights, composites="op")
    assert by_reference.keys() == by_op.keys()
    for k in by_reference:
        np.testing.assert_array_equal(by_reference[k], by_op[k])


def test_the_traced_block_matches_mlx():
    from mlx_lm.models.gated_delta import gated_delta_update

    module, weights, inputs = fixture()
    out = interp.run(module, "block_linear", inputs, weights)
    x, window, state = inputs["v0"], inputs["v1"], inputs["v2"]

    def block(x, window, state, norm, wq, s, b, conv, a_log, dt_bias):
        p = mx.quantized_matmul(mx.fast.rms_norm(x, norm, 1e-6), wq, s, b, transpose=True, group_size=64, bits=4)
        rows = mx.concatenate([window, p[..., :96]], axis=1)
        q, k, v = mx.split(nn.silu(mx.conv1d(rows, conv, groups=96)), [16, 32], axis=-1)
        y, nxt = gated_delta_update(q.reshape(1, 1, 1, 16), k.reshape(1, 1, 1, 16), v.reshape(1, 1, 4, 16),
                                    p[..., 100:], p[..., 96:100], a_log, dt_bias, state, use_kernel=False)
        return x + y.reshape(1, 1, 64), rows[:, 1:], nxt

    expected = mlx_cpu(block, x, window, state, weights["w0"], *weights["w1"], weights["w2"], weights["w3"],
                       weights["w4"])
    for got, e in zip(out.values(), expected, strict=True):
        close(got, e, 2e-5)


@pytest.mark.parametrize("S, Hk, Hv, masked", [(1, 1, 4, False), (3, 2, 4, True), (5, 2, 2, False)])
def test_the_gated_delta_composite_equals_its_reference(S, Hk, Hv, masked):
    from mlx_lm.models.gated_delta import gated_delta_update

    f = blocks.gated_delta_reference("ref", S=S, Hk=Hk, Hv=Hv, Dk=8, Dv=8, masked=masked)
    module = ir.Module("traced", blocks.METADATA, [f])
    assert ir.verify(module) == []
    arrays = [normal(1, S, Hk, 8, scale=0.3), normal(1, S, Hk, 8, scale=0.3), normal(1, S, Hv, 8), normal(1, S, Hv),
              normal(1, S, Hv), rng.uniform(-1, 1, Hv).astype(np.float32), rng.uniform(0, 1, Hv).astype(np.float32),
              normal(1, Hv, 8, 8, scale=0.1)] + ([rng.random((1, S)) > 0.4] if masked else [])
    out = interp.run(module, "ref", {p.value: a for p, a in zip(f.args, arrays, strict=True)})
    by_reference = [out[p.value] for p in f.results]
    by_op = OPS["soliton.gated_delta"](arrays, {})
    expected = mlx_cpu(lambda *t: gated_delta_update(*t[:8], t[8] if masked else None, use_kernel=False), *arrays)
    for r, o, e in zip(by_reference, by_op, expected, strict=True):
        np.testing.assert_array_equal(r, o)
        close(o, e, 1e-6)


def test_a_composite_without_its_own_implementation_runs_through_its_reference():
    double = ir.Function("double", "reference", [ir.Port("r0")], [ir.Port("r1")],
                         values=[ir.Value("r0", (2,), "fp32"), ir.Value("r1", (2,), "fp32")],
                         ops=[ir.Op("rop0", "mlx.Add", ["r0", "r0"], ["r1"])])
    main = ir.Function("main", "block", [ir.Port("a")], [ir.Port("b")],
                       values=[ir.Value("a", (2,), "fp32"), ir.Value("b", (2,), "fp32")],
                       ops=[ir.Op("op0", "soliton.custom_core", ["a"], ["b"], composite={"reference": "double",
                                                                                         "version": 1})])
    module = ir.Module("traced", blocks.METADATA, [main, double])
    np.testing.assert_array_equal(interp.run(module, "main", {"a": np.ones(2)})["b"], np.full(2, 2.0))
    with pytest.raises(interp.InterpError, match="soliton.custom_core"):
        interp.run(module, "main", {"a": np.ones(2)}, composites="op")


# --------------------------------------------------------------------------------------------- lowered against semantic
def bc1s(x):
    """(S, C) to (1, C, 1, S)."""
    return x.T[None, :, None, :]


def test_conv1x1_is_the_linear_in_bc1s():
    x, w, b = normal(3, 8), normal(6, 8), normal(6)
    y = OPS["ne.conv1x1"]([bc1s(x), w[:, :, None, None], b], {})[0]
    close(y[0, :, 0, :].T, OPS["soliton.linear"]([x, w, b], {})[0])


def test_the_exact_decomposition_in_ne_ops_is_the_affine_linear():
    """The `exact` mode: a grouped 1x1 conv over signed codes with per-(row, group) scales, a sum over groups, plus
    (bias + 8 · scale) on the group sums, equals the affine projection (08-weights.md)."""
    rows, width, G, S = 16, 128, 64, 3
    wq, s, b = quantized(rows, width, 4, G)
    NG = width // G
    codes = (wq[..., None] >> (np.arange(8, dtype=np.uint32) * 4) & 0xF).reshape(rows, width).astype(np.float32) - 8
    data = (codes.reshape(rows, NG, G) * s[..., None]).transpose(1, 0, 2).reshape(NG * rows, G, 1, 1)
    x = normal(S, width)
    z = OPS["ne.grouped_conv1x1"]([bc1s(x), data], {"groups": NG})[0]
    main = OPS["ne.reduce_sum"]([OPS["ne.reshape"]([z], {"shape": [1, NG, rows, S]})[0]], {"axes": [1]})[0]
    sums = OPS["ne.reduce_sum"]([OPS["ne.reshape"]([bc1s(x)], {"shape": [1, NG, G, S]})[0]], {"axes": [2]})[0]
    bias = OPS["ne.conv1x1"]([sums, (b + 8 * s)[:, :, None, None]], {})[0]
    y = OPS["ne.add"]([OPS["ne.reshape"]([main], {"shape": [1, rows, 1, S]})[0], bias], {})[0]
    close(y[0, :, 0, :].T, OPS["soliton.linear"]([x, (wq, s, b)], {"bits": 4, "group_size": G})[0], 2e-5)


def test_the_kv_patterns_write_what_kv_write_writes():
    cache, new = normal(1, 8, 1, 10), normal(1, 8, 1, 3)
    expected = OPS["soliton.kv_write"]([cache, new, np.array(4)], {"axis": 3})[0]
    np.testing.assert_array_equal(OPS["host.kv_store"]([cache, new, np.array(4)], {})[0], expected)
    onehot = OPS["host.kv_onehot"]([np.array(4)], {"capacity": 10, "chunk": 3})[0]
    close(OPS["ne.blend_state"]([cache, new, onehot], {})[0], expected, 1e-6)
    padded = OPS["host.kv_store"]([cache, new, np.array(4), np.array(2)], {})[0]
    np.testing.assert_array_equal(padded[..., 6], cache[..., 6])            # the padded third column is not written


@pytest.mark.parametrize("pattern", ["readonly_io", "state_blend"])
def test_host_masks_give_the_attention_over_the_written_cache(pattern):
    """Attention at offset p over a right-padded chunk (2 of 3 rows real): with a host mask over [cache ; new]
    (`readonly_io`) or over the blended cache (`state_blend`), as over the cache after kv_write with an exact mask."""
    T, S, p, n, Hk, H, D = 8, 3, 4, 2, 2, 4, 8
    q, kc, vc, kn, vn = normal(1, H, S, D), normal(1, Hk, T, D), normal(1, Hk, T, D), normal(1, Hk, S, D), normal(
        1, Hk, S, D)
    kw, vw = (OPS["soliton.kv_write"]([c, x, np.array(p)], {})[0] for c, x in ((kc, kn), (vc, vn)))
    exact = (np.arange(T)[None] <= p + np.arange(S)[:, None]) & (np.arange(T)[None] < p + n)
    expected = OPS["soliton.attention"]([q, kw, vw, exact[None, None]], {"scale": 0.3, "mask": "array"})[0]
    mask = OPS["host.make_mask"]([np.array(p), np.array(n)], {"pattern": pattern, "capacity": T, "chunk": S,
                                                             "dtype": "fp32"})[0]
    keys, values = (np.concatenate([kc, kn], axis=2), np.concatenate([vc, vn], axis=2)) if pattern == "readonly_io" \
        else (kw, vw)
    got = OPS["soliton.attention"]([q, keys, values, mask[0, :, 0, :].T[None, None]], {"scale": 0.3, "mask": "array"})
    close(got[0][:, :, :n], expected[:, :, :n])                              # padded queries' outputs are unused


@pytest.mark.parametrize("offset, rows", [(0, 3), (2, 2), (4, 3), (5, 1), (9, 3)])
def test_a_window_s_columns_and_mask_give_the_attention_over_the_whole_cache(offset, rows):
    """Attention that reads only the W positions up to its own: over host.kv_window's W columns and the new rows with
    host.make_mask's window, as over the whole cache with the window in its mask."""
    T, S, W, H, D = 16, 3, 4, 2, 8
    q, kc, vc, kn, vn = normal(1, H, S, D), *(normal(1, H, n, D) for n in (T, T, S, S))
    at = np.array(offset, np.int32)
    kw, vw = (OPS["soliton.kv_write"]([c, n, at], {})[0] for c, n in ((kc, kn), (vc, vn)))
    query, key = offset + np.arange(S)[:, None], np.arange(T)[None]
    exact = (key <= query) & (key > query - W) & (key < offset + rows)
    expected = OPS["soliton.attention"]([q, kw, vw, exact[None, None]], {"scale": 0.3, "mask": "array"})[0]

    def columns(x):
        return x.transpose(0, 1, 3, 2).reshape(1, H * D, 1, -1)
    keys, values = (np.concatenate([OPS["host.kv_window"]([columns(c), at], {"window": W})[0], columns(n)], -1)
                    .reshape(1, H, D, W + S).transpose(0, 1, 3, 2) for c, n in ((kc, kn), (vc, vn)))
    mask = OPS["host.make_mask"]([at, np.array(rows)], {"pattern": "readonly_io", "capacity": W, "window": W,
                                                       "chunk": S, "dtype": "fp32"})[0]
    got = OPS["soliton.attention"]([q, keys, values, mask[0, :, 0, :].T[None, None]], {"scale": 0.3, "mask": "array"})
    close(got[0][:, :, :rows], expected[:, :, :rows])


def test_rope_tables_rotate_as_rope():
    x, positions = normal(1, 2, 16, 3), np.array([5, 6, 9], np.int32)        # per-head (1, heads, head_dim, S)
    cos, sin = OPS["host.rope_tables"]([positions], {"dims": 8, "base": 1e7, "dtype": "fp32"})
    rot = x[:, :, :8]
    half = np.concatenate([-rot[:, :, 4:], rot[:, :, :4]], axis=2)
    got = np.concatenate([rot * cos + half * sin, x[:, :, 8:]], axis=2)
    for i, pos in enumerate(positions):
        expected = OPS["soliton.rope"]([x[..., i:i + 1].transpose(0, 1, 3, 2), np.array(pos)], {"dims": 8,
                                                                                                "base": 1e7})[0]
        close(got[..., i], expected[:, :, 0])


def test_the_conv_selection_picks_the_next_window():
    window, x, w = normal(1, 3, 6), normal(1, 4, 6), normal(6, 4, 1)
    for length in (4, 2, 0):
        expected = OPS["soliton.causal_conv1d"]([x, window, w, np.array([length])], {})[1]
        select = OPS["host.conv_select"]([np.array(length)], {"window": 3, "chunk": 4, "dtype": "fp32"})[0][0, 0]
        close(select.T @ np.concatenate([window, x], axis=1)[0], expected[0], 1e-6)


def test_row_masks_logits_and_sampling():
    np.testing.assert_array_equal(OPS["host.row_mask"]([np.array(2)], {"chunk": 4})[0].reshape(-1), [1, 1, 0, 0])
    shards = [normal(1, 5, 1, 2), normal(1, 7, 1, 2)]
    logits = OPS["host.logits_merge"](shards, {})[0]
    np.testing.assert_array_equal(logits, np.concatenate([s[0, :, 0, :].T for s in shards], axis=1))
    np.testing.assert_array_equal(OPS["host.sample"]([logits], {})[0], logits.argmax(-1))
    with pytest.raises(NotImplementedError, match="greedy"):
        OPS["host.sample"]([logits], {"method": "top_p"})


# ---------------------------------------------------------------------------------------------- running functions
def test_shapes_are_checked_against_their_declarations():
    module, weights, inputs = fixture()
    with pytest.raises(interp.InterpError, match="declared"):
        interp.run(module, "block_linear", {**inputs, "v0": np.zeros((1, 2, 64), np.float32)}, weights)
    with pytest.raises(interp.InterpError, match="no data for weight w1"):
        interp.run(module, "block_linear", inputs, {"w0": weights["w0"]})


def test_symbolic_dimensions_bind_once():
    f = ir.Function("main", "decode", [ir.Port("a"), ir.Port("b")], [ir.Port("c")],
                    values=[ir.Value("a", (1, "T"), "fp32"), ir.Value("b", (1, "T"), "fp32"),
                            ir.Value("c", (1, "T"), "fp32")], ops=[ir.Op("op0", "mlx.Add", ["a", "b"], ["c"])])
    module = ir.Module("traced", json.loads(FIXTURE.read_text())["metadata"], [f])
    out = interp.run(module, "main", {"a": np.ones((1, 7)), "b": np.ones((1, 7))})
    np.testing.assert_array_equal(out["c"], np.full((1, 7), 2.0))
    with pytest.raises(interp.InterpError, match="binds T"):
        interp.run(module, "main", {"a": np.ones((1, 7)), "b": np.ones((1, 5))})


def test_every_reference_op_is_in_an_ir_namespace():
    assert all(kind.split(".")[0] in {"mlx", "soliton", "ne", "host"} for kind in OPS)


# --------------------------------------------------------------------------------------------- dtype policy, constants
def single(op, values, args, results):
    f = ir.Function("main", "block", [ir.Port(a) for a in args], [ir.Port(r) for r in results], values=values, ops=[op])
    return ir.Module("traced", blocks.METADATA, [f])


def test_inline_constants_keep_their_dtype():
    V = ir.Value
    m = single(ir.Op("op0", "mlx.DynamicSliceUpdate", ["buf", "upd", "pos"], ["out"], {"axes": [2]}),
               [V("buf", (1, 2, 8, 4), "fp32"), V("upd", (1, 2, 1, 4), "fp32"), V("pos", (), "int32",
                                                                                const={"inline": 5}),
                V("out", (1, 2, 8, 4), "fp32")], ["buf", "upd"], ["out"])
    out = interp.run(m, "main", {"buf": np.zeros((1, 2, 8, 4)), "upd": np.ones((1, 2, 1, 4))})["out"]
    assert out[0, :, 5].sum() == 8 and out.sum() == 8
    m = single(ir.Op("op0", "mlx.Add", ["a", "k"], ["b"]),
               [V("a", (3,), "int32"), V("k", (), "int32", const={"inline": 7}), V("b", (3,), "int32")], ["a"], ["b"])
    assert interp.run(m, "main", {"a": np.array([1, 2, 3], np.int32)})["b"].dtype == np.int32


def test_constants_are_checked_against_their_declarations():
    module, weights, inputs = fixture()
    with pytest.raises(interp.InterpError, match="v3 has shape"):
        interp.run(module, "block_linear", inputs, {**weights, "w0": np.ones(32, np.float32)})
    with pytest.raises(interp.InterpError, match="weight w1 is a dense array, but constant v4 is uint32"):
        interp.run(module, "block_linear", inputs, {**weights, "w1": np.ones((104, 64), np.float32)})
    with pytest.raises(interp.InterpError, match="weight w0 is affine codes, scales and biases, but constant v3"):
        interp.run(module, "block_linear", inputs, {**weights, "w0": weights["w1"]})


def test_a_scaled_weight_reads_its_codes_times_their_rows_scales():
    """An int8 constant bound to views.Scaled data is its codes times their rows' scales, a rows view those rows with
    their scales; with rounding="declared" it is that product in fp16, as a compressed kernel decodes on the device. A
    scaled weight bound to any other constant, or other data to an int8 one, is refused."""
    from soliton import quant
    from soliton.ir import views

    V = ir.Value
    data = views.Scaled(rng.integers(-127, 128, (6, 4)).astype(np.int8), quant.to_fp16(rng.uniform(0.01, 1, 6)))
    m = single(ir.Op("op0", "soliton.linear", ["x", "w"], ["y"]),
               [V("x", (1, 2, 4), "fp32"), V("w", (3, 4), "int8", const={"weight": "w", "rows": [2, 5]}),
                V("y", (1, 2, 3), "fp32")], ["x"], ["y"])
    x = normal(1, 2, 4)
    dense = data.codes.astype(np.float32) * data.scales[:, None]
    np.testing.assert_array_equal(interp.run(m, "main", {"x": x}, {"w": data})["y"], x @ dense[2:5].T)
    np.testing.assert_array_equal(interp.run(m, "main", {"x": x}, {"w": data}, rounding="declared")["y"],
                                  x @ quant.to_fp16(dense[2:5]).T)
    with pytest.raises(interp.InterpError, match="weight w is not scaled per row, but constant w is int8"):
        interp.run(m, "main", {"x": x}, {"w": dense})
    m.functions[0].values[1] = V("w", (3, 4), "fp32", const={"weight": "w", "rows": [2, 5]})
    with pytest.raises(interp.InterpError, match="weight w is scaled per row, but constant w is fp32"):
        interp.run(m, "main", {"x": x}, {"w": data})


def test_casts_round_to_their_precision_and_stay_float32():
    x = normal(64, scale=100.0)
    fp16 = OPS["mlx.AsType"]([x], {"dtype": "fp16"})[0]
    assert fp16.dtype == np.float32 and np.array_equal(fp16, x.astype(np.float16).astype(np.float32))
    bf16 = OPS["soliton.cast"]([x], {"dtype": "bf16"})[0]
    np.testing.assert_array_equal(bf16, mlx_cpu(lambda a: a.astype(mx.bfloat16).astype(mx.float32), x))
    assert OPS["mlx.Full"]([np.array(True)], {"shape": [2]})[0].dtype == np.bool_
    assert OPS["mlx.AsType"]([x], {"dtype": "int32"})[0].dtype == np.int32
    table = normal(10, 8)
    rows = OPS["soliton.embedding"]([table, np.array([1, 4])], {"dtype": "bf16"})[0]
    np.testing.assert_array_equal(rows, interp.cast(table[[1, 4]], "bf16"))


@pytest.mark.parametrize("kind", ["ne.matmul", "ne.conv1x1", "ne.grouped_conv1x1", "ne.mul"])
def test_declared_rounding_resolves_matrix_results_to_2_to_the_minus_16(kind):
    """With rounding="declared" a value is its fp16 rounding, subnormals flushed to zero; a matmul's or 1×1 conv's
    result also lies on the Neural Engine's matrix grid, the nearest multiple of 2^-16 (EXP-0038), which moves only
    the values below 2^-6, where fp16 resolves finer; an elementwise result keeps fp16's steps."""
    V = ir.Value
    x = np.array([3e-3, -5.1e-4, 2e-5, 0.02, 7.0, 1e-4], np.float32)
    on_grid = np.array([197, -33, 0, 1311, 7 * 2 ** 16, 7], np.float32) * 2.0 ** -16   # fp16(x) to the nearest step
    n, attrs = x.size, {"groups": 2} if kind == "ne.grouped_conv1x1" else {}
    if kind == "ne.matmul":
        shapes, w = [(1, 1, 1, n), (1, 1, n, n), (1, 1, 1, n)], np.eye(n, dtype=np.float32)[None, None]
        data = x.reshape(1, 1, 1, n)
    elif kind == "ne.conv1x1":
        shapes, w = [(1, n, 1, 1), (n, n, 1, 1), (1, n, 1, 1)], np.eye(n, dtype=np.float32)[:, :, None, None]
        data = x.reshape(1, n, 1, 1)
    elif kind == "ne.grouped_conv1x1":                                         # an identity per group of 3
        w = np.tile(np.eye(n // 2, dtype=np.float32), (2, 1))[:, :, None, None]
        shapes, data = [(1, n, 1, 1), (n, n // 2, 1, 1), (1, n, 1, 1)], x.reshape(1, n, 1, 1)
    else:
        shapes, w, data = [(1, 1, 1, n), (), (1, 1, 1, n)], None, x.reshape(1, 1, 1, n)
    values = [V("a", shapes[0], "fp16"), V("b", shapes[1], "fp16", const={"inline": 1.0} if w is None else None),
              V("c", shapes[2], "fp16")]
    m = single(ir.Op("op0", kind, ["a", "b"], ["c"], attrs), values, ["a", "b"] if w is not None else ["a"], ["c"])
    inputs = {"a": data, **({"b": w} if w is not None else {})}
    fp16 = x.astype(np.float16).astype(np.float32)
    got = interp.run(m, "main", inputs, rounding="declared")["c"].reshape(-1)
    if kind == "ne.mul":
        np.testing.assert_array_equal(got, np.where(np.abs(fp16) < 2.0 ** -14, 0, fp16))
    else:
        np.testing.assert_array_equal(got, on_grid)
        assert (got[3:5] == fp16[3:5]).all() and (got[[0, 1, 5]] != fp16[[0, 1, 5]]).all()
    np.testing.assert_allclose(interp.run(m, "main", inputs)["c"].reshape(-1), x, rtol=1e-6)


def test_rms_norm_with_the_scalar_weight_matches_mlx():
    x = normal(1, 3, 2, 32)
    expected = mlx_cpu(lambda a: mx.fast.rms_norm(a, None, 1e-6), x)
    close(OPS["mlx.RMSNorm"]([x, np.array(1.0, np.float32)], {"eps": 1e-6})[0], expected, 2e-6)


def test_a_template_instance_runs_with_its_own_weights():
    module, weights, inputs = fixture()
    other = {f"w{i + 5}": w for i, w in enumerate(fixture()[1].values())}        # a second block: new data
    module.weights += [ir.WeightRef(f"w{i + 5}", w.path.replace("layers.0", "layers.1"), w.shape, w.source_format,
                                    None, w.content_hash) for i, w in enumerate(module.weights)]
    t = module.templates[0]
    rebound = {slot: f"w{int(w[1:]) + 5}" for slot, w in t.instances[0].bindings.items()}
    t.instances.append(ir.Instance("layer1", rebound))
    assert ir.verify(module) == []
    by_instance = interp.run(module, "block_linear", inputs, {**weights, **other}, instance="layer1")
    by_weights = interp.run(module, "block_linear", inputs, {f"w{int(k[1:]) - 5}": v for k, v in other.items()})
    for k in by_instance:
        np.testing.assert_array_equal(by_instance[k], by_weights[k])
    with pytest.raises(interp.InterpError, match="no template instance 'layer9'"):
        interp.run(module, "block_linear", inputs, weights, instance="layer9")


# --------------------------------------------------------------------------------------------- references against MLX
POSITIVE = rng.uniform(0.5, 2.0, (2, 3, 4)).astype(np.float32)
OTHER = np.where(rng.random((2, 3, 4)) > 0.5, POSITIVE, rng.uniform(0.5, 2.0, (2, 3, 4))).astype(np.float32)


@pytest.mark.parametrize("kind, n, attrs, fn", [
    *((f"mlx.{k}", 2, {}, getattr(mx, f)) for k, f in (
        ("Add", "add"), ("Subtract", "subtract"), ("Multiply", "multiply"), ("Divide", "divide"), ("Power", "power"),
        ("Maximum", "maximum"), ("Minimum", "minimum"), ("Equal", "equal"), ("NotEqual", "not_equal"),
        ("Greater", "greater"), ("Less", "less"), ("LessEqual", "less_equal"))),
    *((f"mlx.{k}", 1, {}, getattr(mx, f)) for k, f in (
        ("Negative", "negative"), ("Abs", "abs"), ("Square", "square"), ("Exp", "exp"), ("Log", "log"),
        ("Sqrt", "sqrt"), ("Rsqrt", "rsqrt"), ("Sin", "sin"), ("Cos", "cos"))),
    ("mlx.Reduce", 1, {"reduce_type": "prod", "axes": [2]}, lambda x: mx.prod(x, 2, keepdims=True)),
    ("mlx.Reduce", 1, {"reduce_type": "min", "axes": [0, 2]}, lambda x: mx.min(x, (0, 2), keepdims=True)),
    ("mlx.Squeeze", 1, {"axes": [0]}, lambda x: mx.squeeze(x[:1], 0)),
    ("mlx.Broadcast", 1, {"shape": [2, 2, 3, 4]}, lambda x: mx.broadcast_to(x, (2, 2, 3, 4))),
])
def test_primitives_match_mlx(kind, n, attrs, fn):
    arrays = [POSITIVE, OTHER][:n]
    if kind == "mlx.Squeeze":
        arrays = [POSITIVE[:1]]
    got = OPS[kind](arrays, attrs)[0]
    expected = mlx_cpu(fn, *([POSITIVE] if kind == "mlx.Squeeze" else arrays))
    assert np.shape(got) == expected.shape and np.asarray(got).dtype.kind == expected.dtype.kind
    np.testing.assert_allclose(np.asarray(got, np.float64), expected.astype(np.float64), rtol=2e-6, atol=1e-7)


def test_arange_full_split_and_slice_update_match_mlx():
    np.testing.assert_array_equal(OPS["mlx.Arange"]([], {"start": 0.0, "stop": 7.0, "step": 2.0, "dtype": "int32"})[0],
                                  mlx_cpu(lambda: mx.arange(0.0, 7.0, 2.0, dtype=mx.int32)))
    np.testing.assert_array_equal(OPS["mlx.Full"]([np.array(1.5, np.float32)], {"shape": [2, 3]})[0],
                                  mlx_cpu(lambda: mx.full((2, 3), 1.5)))
    for got, e in zip(OPS["mlx.Split"]([POSITIVE], {"indices": [1, 3], "axis": 2}),
                      mlx_cpu(lambda x: tuple(mx.split(x, [1, 3], axis=2)), POSITIVE), strict=True):
        np.testing.assert_array_equal(got, e)
    update = normal(2, 2, 2)
    expected = POSITIVE.copy()
    expected[:, 1:3, ::2] = update
    np.testing.assert_array_equal(OPS["mlx.SliceUpdate"]([POSITIVE, update], {"start": [0, 1, 0], "stop": [2, 3, 4],
                                                                                "strides": [1, 1, 2]})[0], expected)


B = (1, 8, 1, 4)


@pytest.mark.parametrize("kind, attrs, fn, shapes", [
    *((f"ne.{k}", {}, getattr(mx, f), [B, (1, 8, 1, 1)]) for k, f in (
        ("add", "add"), ("sub", "subtract"), ("mul", "multiply"), ("real_div", "divide"), ("maximum", "maximum"),
        ("minimum", "minimum"))),
    *((f"ne.{k}", {}, f, [B]) for k, f in (
        ("exp", mx.exp), ("log", mx.log), ("sqrt", mx.sqrt), ("rsqrt", mx.rsqrt), ("sigmoid", mx.sigmoid),
        ("silu", nn.silu), ("tanh", mx.tanh))),
    ("ne.softmax", {"axis": 1}, lambda x: mx.softmax(x, axis=1), [B]),
    *((f"ne.reduce_{k}", {"axes": [1]}, lambda x, f=f: f(x, 1, keepdims=True), [B])
      for k, f in (("sum", mx.sum), ("mean", mx.mean), ("max", mx.max))),
    ("ne.einsum", {"equation": "bchq,bkhc->bkhq"}, lambda a, b: mx.einsum("bchq,bkhc->bkhq", a, b),
     [(1, 8, 2, 3), (1, 5, 2, 8)]),
    ("ne.matmul", {"transpose_x": True}, lambda a, b: mx.swapaxes(a, -1, -2) @ b, [(1, 2, 8, 3), (1, 2, 8, 5)]),
    ("ne.concat", {"axis": 3}, lambda a, b: mx.concatenate([a, b], 3), [B, (1, 8, 1, 2)]),
    ("ne.reshape", {"shape": [1, 2, 4, 4]}, lambda x: x.reshape(1, 2, 4, 4), [B]),
    ("ne.transpose", {"perm": [0, 3, 2, 1]}, lambda x: x.transpose(0, 3, 2, 1), [B]),
    ("ne.slice", {"begin": [0, 2, 0, 0], "end": [1, 6, 1, 4]}, lambda x: x[:, 2:6], [B]),
])
def test_neural_engine_ops_match_mlx(kind, attrs, fn, shapes):
    arrays = [rng.uniform(0.5, 2.0, s).astype(np.float32) for s in shapes]
    close(OPS[kind](arrays, attrs)[0], mlx_cpu(fn, *arrays), 2e-6)


def test_a_dense_weight_may_add_or_drop_unit_axes_only():
    """A constant may declare its consumer's layout of the stored array, (O, I) as (O, I, 1, 1); a same-size reshape
    that moves elements, (I, O) data for an (O, I) constant, is refused."""
    f = ir.Function("f", "block", [ir.Port("x")], [ir.Port("y")], [],
                    [ir.Value("x", (1, 6, 1, 1), "fp32"), ir.Value("w", (4, 6, 1, 1), "fp32", const={"weight": "w"}),
                     ir.Value("y", (1, 4, 1, 1), "fp32")], [ir.Op("op0", "ne.conv1x1", ["x", "w"], ["y"])])
    module = ir.Module("lowered", {}, [f])
    x, w = normal(1, 6, 1, 1), normal(4, 6)
    np.testing.assert_allclose(interp.run(module, "f", {"x": x}, {"w": w})["y"][0, :, 0, 0], w @ x[0, :, 0, 0],
                               rtol=1e-6)
    with pytest.raises(interp.InterpError, match="declared"):
        interp.run(module, "f", {"x": x}, {"w": normal(6, 4)})



def test_a_weight_constant_may_be_a_permutation_of_the_stored_array():
    """The conv kernel (C, K, 1) declared as its consumer's (1, K, 1, C), the stored array transposed."""
    f = ir.Function("f", "block", [ir.Port("x")], [ir.Port("y")], [],
                    [ir.Value("x", (1, 4, 1, 6), "fp32"),
                     ir.Value("w", (1, 4, 1, 6), "fp32", const={"weight": "w", "perm": [1, 0, 2]}),
                     ir.Value("y", (1, 4, 1, 6), "fp32")], [ir.Op("op0", "ne.mul", ["x", "w"], ["y"])])
    module = ir.Module("lowered", {}, [f])
    x, w = normal(1, 4, 1, 6), normal(6, 4, 1)
    expected = x * w.transpose(1, 0, 2).reshape(1, 4, 1, 6)
    np.testing.assert_array_equal(interp.run(module, "f", {"x": x}, {"w": w})["y"], expected)
    f.values[1].const = {"weight": "w", "perm": [1, 0]}
    with pytest.raises(interp.InterpError, match="does not permute"):
        interp.run(module, "f", {"x": x}, {"w": w})
