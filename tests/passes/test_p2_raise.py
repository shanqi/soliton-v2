"""P2 `raise`: within fp32 tolerance of the interpreter on the tiny model's traced entry points (after P1), with the
qwen3_5 blocks' patterns raised into the semantic ops they stand for."""
from collections import Counter

import pytest
from equivalence import assert_equivalent

from soliton.lower import canonicalize, raising


@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "decode/hd256", "prefill/hd256"])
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
