"""A picture encoder (the tiny gemma4 one: two blocks of attention over 72 patches without a cache, a mean over each
nine of them) through the patterns only it has, and the whole pipeline: against MLX's own rows in float32, and in every
encoding it may take, emitted for Core ML and run on the CPU."""
from collections import Counter

import mlx.core as mx
import numpy as np
import pytest
from equivalence import Builder, assert_equivalent

from soliton import interp, ir
from soliton.backends import coreml
from soliton.ir.typerules import MASKED
from soliton.lower import PIPELINE, attention, canonicalize, layout, partition, raising, stage
from soliton.lower import weights as P5

PATCHES, CELL = 72, 9
VARIANTS = ["/pictures", "/pictures-bf16"]


def given(module, real=54, seed=0):
    """{role: array} for the traced encoder: random patches and tables, the patches from `real` on padding."""
    f = next(f for f in module.functions if f.entry != "reference")
    values, rng = f.value_map(), np.random.default_rng(seed)
    out = {p.role: (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
    angle = rng.uniform(-3, 3, out["cos"].shape)
    out |= {"cos": np.cos(angle).astype(np.float32), "sin": np.sin(angle).astype(np.float32)}
    out["key_mask"] = np.where(np.arange(PATCHES) < real, 0, MASKED).astype(np.float32).reshape(1, 1, 1, -1)
    return out


def ported(x, role):
    """A traced argument in the lowered program's layout."""
    return x if role == "key_mask" else x.transpose(0, 2, 3, 1) if role in ("cos", "sin") else \
        x.transpose(0, 2, 1)[:, :, None]


def mlx_rows(traced, variant, arguments):
    """MLX's own rows for the arguments, on the CPU (no TF32)."""
    model = traced["encoder" + variant].vision
    dtype = model.vision_tower.encoder.layers[0].input_layernorm.weight.dtype
    with mx.stream(mx.cpu):
        return np.array(model(*(mx.array(arguments[r]).astype(dtype) for r in
                                ("hidden", "position_rows", "cos", "sin", "key_mask"))).astype(mx.float32))


def lowered(traced, variant, mode, bits=None):
    own, int8, most = stage.encoding_of(stage.ENCODER, "encode", mode, (), bits)
    return stage.lower_module(traced["encode" + variant][0], own, int8=int8, most=most,
                              policy=stage.POLICIES[stage.ENCODER])


def test_the_encoder_raises_into_its_semantic_ops(traced):
    after = raising.run(canonicalize.run(traced["encode/pictures"][0]))
    kinds = Counter(op.kind for f in after.functions if f.entry != "reference" for op in f.ops)
    assert kinds["soliton.attention"] == 2 and kinds["soliton.mean_rows"] == 1
    assert kinds["soliton.linear"] == 16 and kinds["soliton.rms_norm"] == 15        # 7 a block and two projections
    assert not {"mlx.Reduce", "mlx.QuantizedMatmul", "mlx.Matmul", "mlx.ScaledDotProductAttention"} & set(kinds)


def pooled(n=9, share=None, axis=2, kind="sum"):
    b = Builder()
    x = b.value((1, 36, 16))
    total = b.op("mlx.Reduce", b.op("mlx.Reshape", x, shape=[1, 36 // n, n, 16]), reduce_type=kind, axes=[axis],
                 keepdims=False)
    out = b.op("mlx.Multiply", total, b.value((), const={"inline": 1 / n if share is None else share}))
    return b.module([x], [out])


def test_a_mean_over_neighbouring_rows_raises_and_only_one():
    for n in (4, 9):
        before = pooled(n)
        after = raising.run(before)
        assert [(op.kind, op.attrs) for op in after.functions[0].ops] == [("soliton.mean_rows", {"rows": n})]
        assert_equivalent(before, after, {}, exact=False, rtol=1e-6, atol=1e-6)
        rows = layout.run(after)
        assert {"ne.reshape", "ne.reduce_mean"} <= {op.kind for op in rows.functions[0].ops}
    for other in (pooled(share=0.1), pooled(kind="max"), pooled(axis=1)):
        assert "soliton.mean_rows" not in {op.kind for op in raising.run(other).functions[0].ops}


def test_attention_without_a_cache_is_one_op(traced):
    """P7 against the graph before it: the same rows, padding's included, with nothing of the host's left to it."""
    before = traced["encode/pictures"][0]
    for pid, run in PIPELINE:
        if run is attention.run:
            break
        before = P5.run(before, "fp16") if pid == "P5" else run(before)
    after = attention.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    f, g = (next(f for f in m.functions if f.entry != "reference") for m in (before, after))
    assert Counter(op.kind for op in f.ops)["soliton.attention"] == 2
    assert Counter(op.kind for op in g.ops)["ne.attention"] == 2
    data, weights = given(traced["encode/pictures"][0]), P5.bind(before, traced["store/pictures"])
    inputs = {p.value: ported(data[p.role], p.role) for p in f.args}
    instance = before.templates[0].instances[0].name
    a, b = (interp.run(m, h.name, {q.value: inputs[p.value] for p, q in zip(f.args, h.args, strict=True)}, weights,
                       instance=instance)[h.results[0].value] for m, h in ((before, f), (after, g)))
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-6 * float(np.abs(a).max()))


@pytest.mark.parametrize("variant, mode, bits, rounding, budget", [
    ("/pictures", "exact", None, None, 1e-5), ("/pictures-bf16", "exact", None, "declared", 3e-2),
    ("/pictures", "fp16", None, "declared", 1e-2), ("/pictures", "lut4-g16-pc", None, "declared", 2e-2)])
def test_the_lowered_encoder_gives_mlx_s_rows(traced, variant, mode, bits, rounding, budget):
    """Every real row relative to the largest value; its 8-bit weights are exact in int8-pc but for the rounding of
    their scales, which MLX's blocks of 64 inputs do not share."""
    module, data = traced["encode" + variant][0], given(traced["encode" + variant][0])
    if rounding is None:                                     # before P4 chooses the device's fp16 values and constants
        for pid, run in PIPELINE:
            module = P5.run(module, mode) if pid == "P5" else run(module)
        module = partition.run(module)
    else:
        module = lowered(traced, variant, mode, bits)
    program = module.functions[0]
    weights = traced["store" + variant].bind(module) if mode == "exact" else P5.bind(module, traced["store" + variant])
    out = interp.run(module, program.name, {p.value: ported(data[p.role], p.role) for p in program.args}, weights,
                     rounding=rounding)[program.results[0].value]
    want, real = mlx_rows(traced, variant, data).transpose(0, 2, 1)[:, :, None], 54 // CELL
    err = float(np.abs(out - want)[..., :real].max() / np.abs(want[..., :real]).max())
    assert err <= budget, f"{err:.2e}"


@pytest.mark.parametrize("mode, bits, encodings", [
    ("exact", None, {"fp16", "exact"}), ("fp16", None, {"fp16"}), ("lut4-g16-pc", None, {"fp16", "int8-pc"}),
    ("int8-pc", None, {"fp16", "int8-pc"}), ("lut4-g32", None, {"fp16", "int8-pc"}),
    ("lut4-g16-pc", 4, {"fp16", "lut4-g16-pc"}), ("exact", 4, {"fp16", "lut4-g16-pc"}),
    ("fp16", 8, {"fp16", "int8-pc"})])
def test_an_encoder_takes_8_bits_unless_asked_for_4(traced, mode, bits, encodings):
    module = lowered(traced, "/pictures", mode, bits)
    assert {w.target_encoding for w in module.weights} == encodings
    assert module.metadata["lowering"]["compute_policy"] == "gpu"
    assert len([f for f in module.functions if f.entry != "encode"]) == 1                 # one package's one function


@pytest.mark.parametrize("mode, bits", [("fp16", None), ("int8-pc", 8), ("lut4-g16-pc", 4), ("exact", None)])
def test_the_encoder_runs_on_the_cpu_as_the_interpreter_does(traced, mode, bits):
    """Its one function, emitted in float32: attention by Core ML's own operation, and projections as matrix products,
    but for exact codes', which are grouped convs."""
    module = lowered(traced, "/pictures", mode, bits)
    weights, data = P5.bind(module, traced["store/pictures"]), given(traced["encode/pictures"][0])
    f, instance = module.functions[1], module.templates[0].instances[0].name
    inputs = {p.value: ported(data[p.role], p.role) for p in f.args}
    want = interp.run(module, f.name, inputs, weights, instance=instance)[f.results[0].value]
    model = coreml.convert(coreml.emit(module, f.name, weights, instance, precision="fp32"), "fp32")
    ops = [op.type for b in model.get_spec().mlProgram.functions["main"].block_specializations.values()
           for op in b.operations]
    assert ops.count("scaled_dot_product_attention") == 2 and "softmax" not in ops
    convs = sum(op.kind == "ne.conv1x1" for op in f.ops)          # matrix products, as the GPU computes them faster
    assert convs and (ops.count("linear"), ops.count("conv") > 0) == ((0, True) if mode == "exact" else (convs, False))
    got = model.predict({n: inputs[p.value] for p, n in zip(f.args, coreml.names(f.args), strict=True)})
    np.testing.assert_allclose(got[coreml.output_names(f)[0]], want, rtol=0, atol=2e-5 * float(np.abs(want).max()))


@pytest.mark.parametrize("scale, rows", [(1.0, 1), (1 / 8, 1), (0.3, 6)])
def test_attention_s_scale_and_mask_reach_core_ml_as_the_op_means_them(scale, rows):
    """Its scores times any scale, with a mask of one row for every query or a row for each, or none."""
    rng = np.random.default_rng(0)
    for masked in (True, False):
        b = Builder()
        q, k, v = b.value((1, 2, 16, 6), "fp32"), b.value((1, 2, 16, 10), "fp32"), b.value((1, 2, 8, 10), "fp32")
        mask = [b.value((1, 1, rows, 10), "fp32")] if masked else []
        out = b.op("ne.attention", q, k, v, *mask, scale=scale)
        f = ir.Function("f", "block", [ir.Port(x, r) for x, r in zip([q, k, v, *mask], ["q", "k", "v", "key_mask"],
                                                                     strict=False)],
                        [ir.Port(out, "hidden_out")], [], b.values, b.ops)
        module = ir.Module("lowered", {}, [f], [])
        inputs = {p.value: rng.standard_normal(f.value_map()[p.value].shape).astype(np.float32) for p in f.args}
        if masked:
            inputs[mask[0]] = np.where(rng.random((1, 1, rows, 10)) < 0.3, MASKED, 0).astype(np.float32)
        scores = np.einsum("bhdl,bhds->bhls", inputs[q], inputs[k]) * scale + (inputs[mask[0]] if masked else 0)
        share = np.exp(scores - scores.max(-1, keepdims=True))
        want = np.einsum("bhls,bhds->bhdl", share / share.sum(-1, keepdims=True), inputs[v])
        np.testing.assert_allclose(interp.run(module, "f", inputs, {})[out], want, rtol=0, atol=1e-5)
        model = coreml.convert(coreml.emit(module, "f", {}, None, precision="fp32"), "fp32")
        got = model.predict({n: inputs[p.value] for p, n in zip(f.args, coreml.names(f.args), strict=True)})
        np.testing.assert_allclose(got[coreml.output_names(f)[0]], want, rtol=0, atol=1e-5)
