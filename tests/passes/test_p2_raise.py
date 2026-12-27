"""P2 `raise`: within fp32 tolerance of the interpreter on the tiny model's traced entry points (after P1), with the
qwen3_5 blocks' patterns raised into the semantic ops they stand for."""
from collections import Counter

import numpy as np
import pytest
from equivalence import ENTRIES, Builder, assert_equivalent

from soliton import interp, ir
from soliton.lower import canonicalize, raising


@pytest.mark.parametrize("entry", ENTRIES)
def test_raise_keeps_every_traced_entry_point_within_fp32_tolerance(traced, entry):
    module, weights = traced[entry]
    before = canonicalize.run(module)
    after = raising.run(before)
    assert_equivalent(before, after, weights, exact=False, rtol=2e-5, atol=2e-5)
    assert raising.run(after) == after                         # a fixed point


def census(module, name):
    return Counter(op.kind for op in module.function(name).ops)


def test_the_decode_blocks_raise_into_their_semantic_ops(traced):
    after = raising.run(canonicalize.run(traced["decode"][0]))
    linear = census(after, "block_linear")
    assert linear["soliton.glu_mlp"] == 1 and linear["soliton.gated_rms_norm"] == 1
    assert linear["soliton.l2_norm"] == 2 and linear["soliton.rms_norm"] == 2
    assert linear["soliton.residual_add"] == 2 and linear["soliton.gated_delta"] == 1
    assert linear["soliton.linear"] == 5                       # qkv, z, a, b and the output projection
    assert linear["soliton.causal_conv1d"] == 1 and "mlx.Convolution" not in linear
    full = census(after, "block_full")
    assert full["soliton.attention"] == 1 and full["soliton.kv_write"] == 2 and full["soliton.rope"] == 2
    assert full["soliton.linear"] == 4 and full["soliton.glu_mlp"] == 1 and full["soliton.rms_norm"] == 4
    assert all(op.provenance["passes"][-1:] == ["P2"] for f in after.functions for op in f.ops
               if op.kind.startswith("soliton.") and not op.composite)
    head = census(raising.run(canonicalize.run(traced["head"][0])), "head")
    assert head == Counter({"soliton.rms_norm": 1, "soliton.linear": 1})


def test_mlx_s_decomposed_attention_raises_like_the_fused_one(traced):
    """With head_dim 256, prefill attention traces as MLX's fallback; it raises to the same op as the fused form."""
    before = canonicalize.run(traced["prefill/hd256"][0])
    assert "mlx.Softmax" in census(before, "block_full")
    full = census(raising.run(before), "block_full")
    assert full["soliton.attention"] == 1 and "mlx.Softmax" not in full and "mlx.Matmul" not in full, full


def test_a_padded_prefill_s_conv_window_raises_with_its_lengths(traced):
    """At prefill the next window is gathered at mlx-lm's `lengths`; the index arithmetic is checked by running it,
    so the raised conv takes the lengths as its fourth operand."""
    after = raising.run(canonicalize.run(traced["prefill"][0]))
    f = after.function("block_linear")
    (conv,) = [op for op in f.ops if op.kind == "soliton.causal_conv1d"]
    lengths = next(p.value for p in f.args if p.role == "lengths")
    assert conv.operands[3] == lengths and "mlx.GatherAxis" not in census(after, "block_linear")


def test_the_gated_norm_leaves_mlx_lm_s_cast_back_in_place(traced):
    """On bfloat16 the norm is computed in float32 and cast back: the cast stays its own op after the raised one."""
    f = raising.run(canonicalize.run(traced["decode/bf16"][0])).function("block_linear")
    producer = {r: op for op in f.ops for r in op.results}
    (norm,) = [op for op in f.ops if op.kind == "soliton.gated_rms_norm"]
    assert f.value_map()[norm.results[0]].dtype == "fp32" and norm.attrs["dtype"] == "fp32"
    readers = [op for op in f.ops if norm.results[0] in op.operands]
    assert [(op.kind, op.attrs.get("dtype")) for op in readers] == [("mlx.AsType", "bf16")]
    assert producer[norm.operands[0]].kind == "soliton.rms_norm" or norm.operands[0] in producer


def test_patterns_name_every_parameter_they_read(traced):
    f = raising.run(canonicalize.run(traced["decode"][0])).function("block_linear")
    params = {op.kind: op.provenance["params"] for op in f.ops}
    mlp = {p.rsplit(".", 2)[-2] for p in params["soliton.glu_mlp"]}
    assert mlp == {"gate_proj", "up_proj", "down_proj"}
    assert any(p.endswith("conv1d.weight") for p in params["soliton.causal_conv1d"])
    assert any(p.endswith("linear_attn.norm.weight") for p in params["soliton.gated_rms_norm"])


def mlp(parents):
    """down(silu(gate(x)) · up(x)) with each projection's weight under the parent module given."""
    b = Builder()
    x = b.value((1, 2, 8))
    w = {n: b.weight(f"{parent}.{n}.weight", (8, 8)) for n, parent in zip(("gate", "up", "down"), parents, strict=True)}
    t = {n: b.op("mlx.Transpose", w[n], axes=[1, 0], params=[f"{parents[i]}.{n}.weight"])
         for i, n in enumerate(("gate", "up", "down"))}
    gate, up = (b.op("mlx.Matmul", x, t[n]) for n in ("gate", "up"))
    act = b.op("mlx.Multiply", gate, b.op("mlx.Sigmoid", gate))
    return b.module([x], [b.op("mlx.Matmul", b.op("mlx.Multiply", act, up), t["down"])])


def test_an_mlp_s_projections_must_be_one_module_s():
    same = raising.run(mlp(["layers.0.mlp"] * 3)).function("f")
    assert [op.kind for op in same.ops] == ["soliton.glu_mlp"]
    mixed = raising.run(mlp(["layers.0.mlp", "layers.0.mlp", "layers.1.mlp"])).function("f")
    assert "soliton.glu_mlp" not in [op.kind for op in mixed.ops]


def rows_projected(shape=(1, 5, 8), lead=None):
    """A dense projection as MLX multiplies it: x's rows flattened into one matrix, then given their axes back."""
    b = Builder()
    x, w = b.value(shape), b.weight("layers.0.proj.weight", (6, 8))
    flat = b.op("mlx.Flatten", x, start_axis=0, end_axis=len(shape) - 2)
    y = b.op("mlx.Matmul", flat, b.op("mlx.Transpose", w, axes=[1, 0], params=["layers.0.proj.weight"]))
    return b.module([x], [b.op("mlx.Unflatten", y, axis=0, shape=list(lead or shape[:-1]))])


@pytest.mark.parametrize("module, raised", [
    (rows_projected(), True), (rows_projected((2, 3, 8)), True), (rows_projected((1, 2, 3, 8)), True),
    (rows_projected((2, 3, 8), lead=(3, 2)), False),                  # the rows in other axes than they came in
], ids=["a batch of one", "two", "four axes", "regrouped"])
def test_a_projection_of_flattened_rows_is_one_of_the_rows(module, raised):
    before, after = module.function("f"), raising.run(module).function("f")
    linear = [op for op in after.ops if op.kind == "soliton.linear"]
    assert len(linear) == 1 and ([op.kind for op in after.ops] == ["soliton.linear"]) == raised
    if raised:
        assert linear[0].operands[0] == after.args[0].value
        assert linear[0].provenance["params"] == ["layers.0.proj.weight"]
    rng = np.random.default_rng(0)
    given = {before.args[0].value: rng.standard_normal(before.value_map()[before.args[0].value].shape, np.float32)}
    weights = {w.id: rng.standard_normal(w.shape, np.float32) for w in module.weights}
    a, b = (interp.run(m, "f", given, weights) for m in (module, raising.run(module)))
    want = a[before.results[0].value]                                 # the sums' order, so their last bit, may differ
    np.testing.assert_allclose(b[after.results[0].value], want, rtol=0, atol=1e-6 * float(np.abs(want).max()))


def fallback(expand=True, mask_dtype="fp32"):
    """MLX's attention fallback over q (1, 4, 3, 8) and k, v (1, 2, 5, 8); `expand` False drops the ExpandDims that
    puts the KV heads on the group's axis, so query head h would read KV head h mod 2."""
    b = Builder()
    q, k, v = b.value((1, 4, 3, 8)), b.value((1, 2, 5, 8)), b.value((1, 2, 5, 8))
    mask = b.value((1, 1, 3, 5), mask_dtype)
    grouped = b.op("mlx.Unflatten", b.op("mlx.Multiply", q, b.value((), const={"inline": 0.35})), axis=1,
                   shape=[2, 2])
    kk, vv = (b.op("mlx.ExpandDims", t, axes=[2]) if expand else t for t in (k, v))
    kt = b.op("mlx.Transpose", kk, axes=[0, 1, 2, 4, 3] if expand else [0, 1, 3, 2])
    scores = b.op("mlx.Matmul", grouped, kt)
    m = b.op("mlx.Unflatten", b.op("mlx.Broadcast", mask, shape=[1, 4, 3, 5]), axis=1, shape=[2, 2])
    p = b.op("mlx.Softmax", b.op("mlx.Add", scores, m), axes=[-1], precise=True)
    return b.module([q, k, v, mask], [b.op("mlx.Flatten", b.op("mlx.Matmul", p, vv), start_axis=1, end_axis=2)],
                    ["hidden", "hidden", "hidden", "mask"])


@pytest.mark.parametrize("module, raised", [
    (fallback(), True),
    (fallback(expand=False), False),            # tile order, not GQA: refused
    (fallback(mask_dtype="bool"), False),       # a 0/1 mask added is not a keep-mask: refused
], ids=["mlx's own", "no ExpandDims", "a boolean mask added"])
def test_the_attention_fallback_is_raised_only_as_mlx_writes_it(module, raised):
    kinds = [op.kind for op in raising.run(module).function("f").ops]
    assert ("soliton.attention" in kinds) == raised, kinds


def conv(flip=False, per_group=1):
    """[window; x] by a conv of 4 taps over 6 channels (depthwise when per_group is 1), SiLU, and the sliced window."""
    b = Builder()
    x, window = b.value((1, 1, 6)), b.value((1, 3, 6))
    w = b.weight("layers.0.conv1d.weight", (6, 4, per_group))
    rows = b.op("mlx.Concatenate", window, x, axis=1)
    c = b.op("mlx.Convolution", rows, w, strides=[1], padding_lo=[0], padding_hi=[0], kernel_dilation=[1],
             input_dilation=[1], groups=6 // per_group, flip=flip, params=["layers.0.conv1d.weight"])
    y = b.op("mlx.Multiply", c, b.op("mlx.Sigmoid", c))
    nxt = b.op("mlx.Slice", rows, start=[0, 1, 0], stop=[1, 4, 6], strides=[1, 1, 1])
    return b.module([x, window], [y, nxt])


@pytest.mark.parametrize("module, raised", [(conv(), True), (conv(flip=True), False), (conv(per_group=2), False)],
                         ids=["mlx-lm's", "flipped", "not depthwise"])
def test_the_conv_is_raised_only_when_depthwise_and_unflipped(module, raised):
    after = raising.run(module)
    assert ir.verify(after) == []
    assert ("soliton.causal_conv1d" in [op.kind for op in after.function("f").ops]) == raised


def window_index(batch, clamp_below=True):
    """mlx-lm's next-window rows for a padded chunk of 6: clip(lengths, 0, 6) + 0 … 2, per batch row."""
    b = Builder()
    lengths = b.value((batch,), "int32")
    low = b.op("mlx.Maximum", lengths, b.value((), "int32", const={"inline": 0})) if clamp_below else lengths
    ends = b.op("mlx.Minimum", low, b.value((), "int32", const={"inline": 6}))
    steps = b.op("mlx.Arange", start=0.0, stop=3.0, step=1.0, dtype="int32")
    rows = b.op("mlx.Add", b.op("mlx.ExpandDims", ends, axes=[1]), steps)
    index = b.op("mlx.ExpandDims", rows, axes=[2])
    module = b.module([lengths], [index], ["lengths"])
    return raising.Graph(module.function("f")), index, lengths


@pytest.mark.parametrize("batch", [1, 2])
def test_the_window_check_runs_for_any_batch(batch):
    g, index, lengths = window_index(batch)
    assert raising._selects_by_lengths(g, index, lengths, 6, 4)


def test_the_window_check_needs_the_lower_clamp():
    g, index, lengths = window_index(1, clamp_below=False)
    assert not raising._selects_by_lengths(g, index, lengths, 6, 4)
