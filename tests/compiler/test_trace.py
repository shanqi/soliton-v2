"""The trace machinery (04-tracing.md): every primitive of the MLX 0.32.4 argument schema captured, imported and
replayed against MLX bit for bit (on the GPU and the CPU) and run in the interpreter; the schema refusing what it does
not know; the importer folding affine weights and refusing what it cannot import; the shims keeping their inputs; and
structural hashes, templates and the schedule check."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from soliton import interp, ir
from soliton.trace import (
    Block,
    ScheduleError,
    SchemaError,
    ShimError,
    StaticArrays,
    StaticKV,
    TraceError,
    capture,
    check_schedule,
    group,
    import_capture,
    replay,
    structural_hash,
)
from soliton.trace.argschemas import MLX_0_32_4, decode
from soliton.trace.capture import run, settle

V = "0.32.4"
rng = np.random.default_rng(0)


def x(*shape, dtype=mx.float32, low=-1.0):
    return mx.array(rng.uniform(low, 1.0, shape).astype(np.float32)).astype(dtype)


# One small function per schema entry: (name, function, inputs).
ZOO = [
    ("binary", lambda a, b: [a + b, a - b, a * b, a / b, mx.maximum(a, b), mx.minimum(a, b), mx.logaddexp(a, b),
                             mx.power(mx.abs(a), b)], [x(3, 4), x(3, 4, low=0.5)]),
    ("compare", lambda a, b: [a == b, a != b, a > b, a >= b, a < b, a <= b, mx.where(a > b, a, b)], [x(3, 4), x(3, 4)]),
    ("unary", lambda a: [-a, mx.abs(a), mx.square(a), mx.exp(a), mx.log(a + 2), mx.sqrt(a + 2), mx.rsqrt(a + 2),
                         mx.sigmoid(a), mx.sin(a), mx.cos(a), mx.tanh(a)], [x(2, 5)]),
    ("cast", lambda a: [a.astype(mx.float16), a.astype(mx.bfloat16), (a > 0).astype(mx.int32)], [x(4)]),
    ("arange", lambda n: [mx.arange(6) < n[:, None], mx.arange(0.5, 3.0, 0.5)], [mx.array([3], mx.int32)]),
    ("shapes", lambda a: [mx.broadcast_to(a[:, None], (3, 2, 4)), a.reshape(4, 3), a.T, mx.expand_dims(a, (0, 2)),
                          mx.expand_dims(a, 0).squeeze(0), mx.flatten(a[None], 0, 1),
                          mx.unflatten(a, 1, (2, 2))], [x(3, 4)]),
    ("joins", lambda a, b: [mx.concatenate([a, b], axis=1), *mx.split(a, [1, 3], axis=1), a[1:3, ::2], a[::-1, 1:]],
     [x(3, 4), x(3, 2)]),
    ("negative strides", lambda a: [a[3:-3:-1], a[::-2], a[-1:-5:-2], a[3:0:-2], a[:, 2:-4:-1]], [x(4, 4)]),
    ("dynamic", lambda a, u, i: [mx.slice_update(a, u, i, axes=(1,)), mx.slice(a, i, (1,), (1, 2)),
                                 mx.take_along_axis(a, mx.array([[0, 2], [1, 1], [3, 0]]), axis=1)],
     [x(3, 4), x(3, 2), mx.array([1], mx.int32)]),
    ("reduce", lambda a: [a.sum(axis=1), a.prod(axis=0, keepdims=True), a.min(axis=1), a.max(axis=(0, 1)),
                          mx.softmax(a, axis=-1), mx.softmax(a, axis=-1, precise=True)], [x(3, 4)]),
    ("matmul", lambda a, b: [a @ b], [x(3, 4), x(4, 5)]),
    ("fast", lambda h, w, o: [mx.fast.rms_norm(h, w, 1e-5), mx.fast.rms_norm(h, None, 1e-6),
                              mx.fast.rope(h.reshape(1, 2, 3, 8), 4, traditional=False, base=1e4, scale=1.0, offset=o)],
     [x(1, 6, 8), x(8), mx.array(2, mx.int32)]),
    ("attention", lambda q, k, v, m: [mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=m)],
     [x(1, 2, 1, 64), x(1, 2, 8, 64), x(1, 2, 8, 64), x(1, 1, 1, 8)]),
    ("full", lambda a, v: [mx.full((2, 3), v) + a, mx.zeros((2, 3)) + a], [x(2, 3), mx.array(2.0)]),
    ("conv", lambda a, w: [mx.conv1d(a, w, groups=4), mx.conv_general(a, w, stride=1, padding=([1], [0]), groups=4)],
     [x(1, 6, 4), x(4, 3, 1)]),
]


def quantized():
    w = x(64, 128)
    codes, scales, biases = mx.quantize(w, group_size=64, bits=4)
    return codes, scales, biases


def trace_of(fn, inputs, device, params=None):
    params = params or {}
    cap = capture(fn, inputs, params, device, record=False)
    n = len(run(fn, inputs, params, device))
    imported = import_capture(cap, "f", "block", [(None, None)] * len(inputs), [(None, None)] * n)
    return ir.Module("traced", {}, [imported.function]), imported


@pytest.mark.parametrize("device", ["gpu", "cpu"])
@pytest.mark.parametrize("name, fn, inputs", ZOO, ids=[z[0] for z in ZOO])
def test_every_schema_entry_replays_bit_for_bit_and_interprets(name, fn, inputs, device):
    module, _ = trace_of(fn, inputs, device)
    f = module.function("f")
    assert ir.verify(module) == [], ir.verify(module)[:3]
    expected = run(fn, inputs, {}, device)
    got = replay.run(module, "f", {p.value: a for p, a in zip(f.args, inputs, strict=True)}, {}, device)
    for port, e in zip(f.results, expected, strict=True):
        assert got[port.value].dtype == e.dtype and mx.array_equal(got[port.value], e).item(), port.value
    if device == "cpu":
        out = interp.run(module, "f", {p.value: np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)
                                       for p, a in zip(f.args, inputs, strict=True)})
        for port, e in zip(f.results, expected, strict=True):
            np.testing.assert_allclose(out[port.value], np.array(e.astype(mx.float32)), rtol=1e-5, atol=1e-5)


def test_the_zoo_covers_the_schema():
    seen = set()
    for _, fn, inputs in ZOO:
        for device in ("gpu", "cpu"):
            events = capture(fn, inputs, {}, device, record=False).events
            seen |= {e["name"] for e in events if e["type"] == "primitive"}
    seen |= {"QuantizedMatmul"}         # its own test below
    assert set(MLX_0_32_4) - seen == {"CustomKernel"}, sorted(set(MLX_0_32_4) - seen)


def test_an_affine_weight_is_one_operand():
    codes, scales, biases = quantized()
    params = {"lin.weight": codes, "lin.scales": scales, "lin.biases": biases}

    def fn(h, **p):
        return mx.quantized_matmul(h, p["lin.weight"], p["lin.scales"], p["lin.biases"], transpose=True,
                                   group_size=64, bits=4)
    h = x(1, 128)
    module, imported = trace_of(fn, [h], "gpu", params)
    (op,) = module.function("f").ops
    assert op.kind == "mlx.QuantizedMatmul" and len(op.operands) == 2 and imported.weights == {"lin.weight":
                                                                                              "lin.weight"}
    assert op.attrs == {"group_size": 64, "bits": 4, "transpose": True}
    affine = {"kind": "affine", "bits": 4, "group_size": 64}
    module.weights = [ir.WeightRef("lin.weight", "lin.weight", codes.shape, affine, None, "sha256:" + "0" * 64)]
    (expected,) = run(fn, [h], params)
    got = replay.run(module, "f", {module.function("f").args[0].value: h}, {"lin.weight": (codes, scales, biases)})
    assert mx.array_equal(next(iter(got.values())), expected).item()


def test_scales_read_by_anything_else_are_refused():
    codes, scales, biases = quantized()

    def fn(h, **p):
        y = mx.quantized_matmul(h, p["lin.weight"], p["lin.scales"], p["lin.biases"], group_size=64, bits=4)
        return y + p["lin.scales"].sum()
    with pytest.raises(TraceError, match="lin.scales feed something besides"):
        trace_of(fn, [x(1, 128)], "gpu", {"lin.weight": codes, "lin.scales": scales, "lin.biases": biases})


def test_large_constants_and_foreign_kernels_are_refused():
    big = mx.array(np.zeros((100, 100), np.float32))           # evaluated: a constant, not a Full
    with pytest.raises(TraceError, match="parameters must be keyword inputs"):
        trace_of(lambda h: [h + big], [x(100, 100)], "gpu")
    kernel = mx.fast.metal_kernel(name="foreign", input_names=["a"], output_names=["b"], source="b[0] = a[0];")

    def fn(a):
        return kernel(inputs=[a], output_shapes=[a.shape], output_dtypes=[a.dtype], grid=(1, 1, 1),
                      threadgroup=(1, 1, 1))
    cap = capture(fn, [x(4)], {}, "gpu", record=False)
    with pytest.raises(TraceError, match="is not a composite marker"):
        import_capture(cap, "f", "block", [(None, None)], [(None, None)])


def test_the_schema_refuses_what_it_does_not_know():
    with pytest.raises(SchemaError, match="not in the MLX 0.32.4"):
        decode(V, "Erf", [], [])
    with pytest.raises(SchemaError, match="do not have the MLX 0.32.4 layout"):
        decode(V, "RMSNorm", [1e-5, 2.0], [])
    with pytest.raises(SchemaError, match="do not have the MLX 0.32.4 layout"):
        decode(V, "Concatenate", [True], [])
    with pytest.raises(SchemaError, match="code 7"):
        decode(V, "Reduce", [7, [0]], [])
    with pytest.raises(SchemaError, match="has_sinks is not False"):
        decode(V, "ScaledDotProductAttention", [0.5, False, True, False, False], [])
    with pytest.raises(SchemaError, match="no argument schema for MLX 0.33.0"):
        decode("0.33.0", "Add", [], [])
    assert decode(V, "Sqrt", [True], []) == ("mlx.Rsqrt", {})
    assert decode(V, "Reduce", [2, [1]], []) == ("mlx.Reduce", {"reduce_type": "sum", "axes": [1], "keepdims": True})
    assert decode(V, "Arange", [0.0, 4.0, 1.0], [("o", (4,), "int32")]) == (
        "mlx.Arange", {"start": 0.0, "stop": 4.0, "step": 1.0, "dtype": "int32"})


def test_the_shims_keep_their_inputs():
    lengths = mx.array([2], mx.int32)
    cache = StaticArrays([mx.zeros((1, 3, 4)), mx.zeros((1, 2, 2, 2))], lengths)
    cache.advance(5)
    assert cache.lengths is lengths and lengths.item() == 2
    assert cache.make_mask(4).tolist() == [[True, True, False, False]]
    assert StaticArrays([mx.zeros((1, 3, 4)), None]).make_mask(4) is None
    kv = StaticKV(mx.zeros((1, 1, 8, 2)), mx.zeros((1, 1, 8, 2)), mx.array(3, mx.int32), "mask")
    keys, _ = kv.update_and_fetch(mx.ones((1, 1, 1, 2)), mx.ones((1, 1, 1, 2)))
    assert keys[0, 0, :, 0].tolist() == [0, 0, 0, 1, 0, 0, 0, 0] and kv.make_mask(1) == "mask"
    with pytest.raises(ShimError, match="a mask with window 4; the KV shim's host mask is built with window None"):
        kv.make_mask(1, window_size=4)


def block_module(w_scale, eps, prefix):
    """A one-layer block traced with its parameters as inputs, for the hashing tests."""
    layer = nn.Linear(8, 8, bias=False)
    layer.weight = layer.weight * w_scale
    params = {f"{prefix}weight": layer.weight}

    def fn(h, **p):
        return [mx.fast.rms_norm(h @ p[f"{prefix}weight"].T, None, eps)]
    cap = capture(fn, [x(1, 8)], params, "gpu", record=False)
    imported = import_capture(cap, "f", "block", [("hidden", None)], [("hidden_out", None)])
    return imported.function, {w: p.removeprefix(prefix) for w, p in imported.weights.items()}


def test_structural_hashes_see_structure_not_weights():
    holder = ir.Module("traced", {}, [])
    a, slots_a = block_module(1.0, 1e-5, "layers.0.")
    b, slots_b = block_module(2.0, 1e-5, "layers.1.")
    c, slots_c = block_module(1.0, 1e-6, "layers.2.")
    ha, hb, hc = (structural_hash(holder, f, s.__getitem__) for f, s in ((a, slots_a), (b, slots_b), (c, slots_c)))
    assert ha == hb != hc
    blocks = [Block(i, "dense", f"layers.{i}.", None) for i in range(3)]
    templates, functions, schedule = group([(blocks[0], a, ha, slots_a), (blocks[1], b, hb, slots_b),
                                            (blocks[2], c, hc, slots_c)])
    assert [(t.name, [i.name for i in t.instances]) for t in templates] == [("dense", ["layer0", "layer1"]),
                                                                           ("dense_2", ["layer2"])]
    assert templates[0].instances[1].bindings == {"weight": "layers.1.weight"} and functions[0].name == "block_dense"
    with pytest.raises(ScheduleError, match="block 2 \\(dense\\) traces as template dense_2"):
        check_schedule({"pattern": ["dense"], "repeat": 3}, blocks, schedule)
    with pytest.raises(ScheduleError, match="declares 2 blocks"):
        check_schedule({"pattern": ["dense"], "repeat": 2}, blocks, schedule)


def test_a_block_that_reads_another_block_s_state_is_hashed_with_its_name():
    """Its own states count by kind alone, whichever block it is; another block's by name."""
    holder = ir.Module("traced", {}, [])

    def reader(state):
        cap = capture(lambda h, kv: [h + kv], [x(4), x(4)], {}, "gpu")
        return import_capture(cap, "f", "block", [("hidden", None), ("kv_k", state)], [("hidden_out", None)]).function
    own = [structural_hash(holder, reader(f"kv_k[{i}]"), block=i) for i in (3, 4)]
    shared = [structural_hash(holder, reader("kv_k[3]"), block=i) for i in (5, 6)]
    other = structural_hash(holder, reader("kv_k[4]"), block=6)
    assert own[0] == own[1] and shared[0] == shared[1] and len({own[0], shared[0], other}) == 3


def test_an_array_a_module_computes_when_it_is_built_traces_as_a_constant():
    """MLX builds such an array lazily; unevaluated, the ops that make it would trace in its place."""
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self._wavelengths = mx.exp(mx.arange(4, dtype=mx.float32))

        def __call__(self, h):
            return h * self._wavelengths
    layer = Layer()
    names = [e["name"] for e in capture(layer, [x(4)], {}, "gpu").events if e["type"] == "primitive"]
    assert "Exp" in names
    settle(layer)
    names = [e["name"] for e in capture(layer, [x(4)], {}, "gpu").events if e["type"] == "primitive"]
    assert names == ["Multiply"]


def test_a_kind_with_an_underscore_names_its_templates_apart():
    holder = ir.Module("traced", {}, [])
    a, slots_a = block_module(1.0, 1e-5, "layers.0.")
    c, slots_c = block_module(1.0, 1e-6, "layers.1.")
    blocks = [Block(i, "full_attention", f"layers.{i}.", None) for i in range(2)]
    templates, _, schedule = group([(blocks[0], a, structural_hash(holder, a, slots_a.__getitem__), slots_a),
                                    (blocks[1], c, structural_hash(holder, c, slots_c.__getitem__), slots_c)])
    assert [t.name for t in templates] == ["full_attention", "full_attention_2"]
    with pytest.raises(ScheduleError, match="block 1 \\(full_attention\\) traces as template full_attention_2"):
        check_schedule({"pattern": ["full_attention"], "repeat": 2}, blocks, schedule)


def test_a_constant_output_keeps_its_data():
    c = mx.array(np.arange(4, dtype=np.float32))                       # evaluated: a constant of the trace
    module, imported = trace_of(lambda a: [a + 1, c], [x(4)], "gpu")
    f = module.function("f")
    out = f.value_map()[f.results[1].value]
    assert out.const == {"inline": [0.0, 1.0, 2.0, 3.0]} and ir.verify(module) == []


def test_an_unknown_primitive_is_named_with_the_module_before_it():
    def fn(h, **p):
        return [mx.erf(h @ p["lin.weight"].T)]
    cap = capture(fn, [x(1, 8)], {"lin.weight": x(8, 8)}, "gpu", record=False)
    with pytest.raises(TraceError, match="op2 \\(Erf\\) \\(after module lin\\): primitive Erf is not in the MLX"):
        import_capture(cap, "f", "block", [(None, None)], [(None, None)])
