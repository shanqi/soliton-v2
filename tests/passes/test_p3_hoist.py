"""P3 `hoist_host`: exact against the interpreter on the tiny model's entry points (after P1 and P2), with RoPE, the
conv window and mlx-lm's row masking moved into host ops."""
from collections import Counter

import pytest
from equivalence import assert_equivalent

from soliton.lower import canonicalize, hoist, raising


def lowered(module):
    return raising.run(canonicalize.run(module))


@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "decode/hd256", "prefill/hd256"])
def test_hoisting_is_exact_on_every_traced_entry_point(traced, entry):
    module, weights = traced[entry]
    before = lowered(module)
    after = hoist.run(before)
    assert_equivalent(before, after, weights)
    assert hoist.run(after) == after


def census(module, name):
    return Counter(op.kind for op in module.function(name).ops)


def test_rope_reads_host_tables_shared_by_q_and_k(traced):
    full = census(hoist.run(lowered(traced["decode"][0])), "block_full")
    assert full["soliton.rotate"] == 2 and full["host.rope_tables"] == 1 and "soliton.rope" not in full


def test_a_padded_chunk_s_conv_window_and_row_mask_come_from_the_host(traced):
    after = hoist.run(lowered(traced["prefill"][0]))
    f = after.function("block_linear")
    kinds = census(after, "block_linear")
    assert kinds["host.conv_select"] == 1 and kinds["host.row_mask"] == 1 and "mlx.Select" not in kinds
    (conv,) = [op for op in f.ops if op.kind == "soliton.causal_conv1d"]
    assert f.value_map()[conv.operands[3]].dtype == "fp32"
    assert all("P3" in op.provenance["passes"] for op in f.ops if op.kind.startswith("host."))
