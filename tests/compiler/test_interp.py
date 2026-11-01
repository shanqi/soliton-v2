"""soliton.interp: reference implementations against MLX (float32 on the CPU, so no TF32), and running functions."""
import json
import pathlib

import mlx.core as mx
import numpy as np
import pytest

from soliton import interp, ir
from soliton.interp import reference

FIXTURE = (pathlib.Path(__file__).resolve().parents[2] / "schemas" / "fixtures" / "valid" / "soliton-ir"
           / "traced-linear-block.json")
rng = np.random.default_rng(0)


def mlx_cpu(fn, *arrays):
    with mx.stream(mx.cpu):
        return np.array(fn(*(mx.array(a) for a in arrays)))


def quantized(o, i, bits, group_size):
    w = mx.array(rng.standard_normal((o, i)).astype(np.float32))
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    return np.array(wq), np.array(scales), np.array(biases)


@pytest.mark.parametrize("bits, group_size", [(4, 64), (4, 32), (8, 64)])
def test_affine_dequantization_matches_mlx(bits, group_size):
    wq, s, b = quantized(64, 256, bits, group_size)
    expected = mlx_cpu(lambda q, ss, bb: mx.dequantize(q, ss, bb, group_size=group_size, bits=bits), wq, s, b)
    np.testing.assert_array_equal(reference.dequantize_affine(wq, s, b, bits, group_size), expected)


def test_quantized_matmul_matches_mlx():
    wq, s, b = quantized(96, 128, 4, 64)
    x = rng.standard_normal((2, 3, 128)).astype(np.float32)
    expected = mlx_cpu(lambda xx, q, ss, bb: mx.quantized_matmul(xx, q, ss, bb, transpose=True, group_size=64, bits=4),
                       x, wq, s, b)
    (got,) = interp.OPS["mlx.QuantizedMatmul"]([x, (wq, s, b)], {"bits": 4, "group_size": 64, "transpose": True})
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind, attrs, mlx_fn, n", [
    ("mlx.RMSNorm", {"eps": 1e-6}, lambda x, w: mx.fast.rms_norm(x, w, 1e-6), 2),
    ("mlx.Softmax", {"axes": [-1]}, lambda x: mx.softmax(x, axis=-1), 1),
    ("mlx.Sigmoid", {}, mx.sigmoid, 1),
    ("mlx.LogAddExp", {}, mx.logaddexp, 2),
    ("mlx.Reduce", {"reduce_type": "sum", "axes": [1], "keepdims": True},
     lambda x: mx.sum(x, axis=1, keepdims=True), 1),
    ("mlx.Reduce", {"reduce_type": "max", "axes": [2], "keepdims": False}, lambda x: mx.max(x, axis=2), 1),
])
def test_reference_matches_mlx(kind, attrs, mlx_fn, n):
    arrays = [rng.standard_normal((2, 5, 16)).astype(np.float32) for _ in range(n)]
    if kind == "mlx.RMSNorm":
        arrays[1] = arrays[1][0, 0]
    np.testing.assert_allclose(interp.OPS[kind](arrays, attrs)[0], mlx_cpu(mlx_fn, *arrays), rtol=2e-6, atol=2e-6)


def test_shape_ops_follow_their_attrs():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    assert interp.OPS["mlx.Transpose"]([x], {"axes": [2, 0, 1]})[0].shape == (4, 2, 3)
    assert interp.OPS["mlx.Reshape"]([x], {"shape": [6, 4]})[0].shape == (6, 4)
    assert interp.OPS["mlx.ExpandDims"]([x], {"axes": [0]})[0].shape == (1, 2, 3, 4)
    a, b = interp.OPS["mlx.Split"]([x], {"indices": [1], "axis": 0})
    np.testing.assert_array_equal(interp.OPS["mlx.Concatenate"]([a, b], {"axis": 0})[0], x)
    s = interp.OPS["mlx.Slice"]([x], {"start": [0, 1, 0], "stop": [2, 3, 4], "strides": [1, 1, 2]})[0]
    np.testing.assert_array_equal(s, x[:, 1:3, ::2])


def test_the_semantic_mlp_and_gated_norm_match_mlx_lm():
    from mlx_lm.models import qwen3_next

    mx.random.seed(0)
    mlp = qwen3_next.Qwen3NextMLP(32, 64)
    norm = qwen3_next.Qwen3NextRMSNormGated(32, eps=1e-6)
    norm.weight = mx.array(rng.uniform(0.5, 1.5, 32).astype(np.float32))
    x, z = (rng.standard_normal((1, 4, 32)).astype(np.float32) for _ in range(2))
    with mx.stream(mx.cpu):
        expected_mlp = np.array(mlp(mx.array(x)))
        expected_norm = np.array(norm(mx.array(x), mx.array(z)))
    weights = [np.array(m.weight) for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)]
    np.testing.assert_allclose(interp.OPS["soliton.glu_mlp"]([x, *weights], {})[0], expected_mlp, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(interp.OPS["soliton.gated_rms_norm"]([x, z, np.array(norm.weight)], {"eps": 1e-6})[0],
                               expected_norm, rtol=1e-5, atol=1e-5)


def fixture():
    module = ir.loads(FIXTURE.read_text())
    weights = {"w0": rng.uniform(0.5, 1.5, 256).astype(np.float32), "w1": quantized(1024, 256, 4, 64)}
    return module, weights


def test_a_traced_block_runs_with_its_composite_reference():
    module, weights = fixture()
    x = rng.standard_normal((1, 1, 256)).astype(np.float32)
    (y,) = interp.run(module, "block_linear", {"v0": x}, weights).values()
    norm = interp.OPS["mlx.RMSNorm"]([x, weights["w0"]], {"eps": 1e-6})[0]
    proj = norm @ reference.dequantize_affine(*weights["w1"], 4, 64).T
    np.testing.assert_allclose(y, x + proj[..., :256], rtol=1e-6, atol=1e-6)   # the fixture's reference is a slice


def test_a_composite_without_its_own_implementation_needs_its_reference():
    module, weights = fixture()
    with pytest.raises(interp.InterpError, match="soliton.gated_delta"):
        interp.run(module, "block_linear", {"v0": np.zeros((1, 1, 256), np.float32)}, weights, composites="op")


def test_shapes_are_checked_against_their_declarations():
    module, weights = fixture()
    with pytest.raises(interp.InterpError, match="declared"):
        interp.run(module, "block_linear", {"v0": np.zeros((1, 2, 256), np.float32)}, weights)
    with pytest.raises(interp.InterpError, match="no data for weight w1"):
        interp.run(module, "block_linear", {"v0": np.zeros((1, 1, 256), np.float32)}, {"w0": weights["w0"]})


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
    assert all(kind.split(".")[0] in {"mlx", "soliton", "ne", "host"} for kind in interp.OPS)
