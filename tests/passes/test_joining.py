"""P10b: a call's KV cache windows as one argument and its new cache rows as one result, over the tiny gemma4 stack
(tests/passes/test_shared_kv.py): the program's results the same bits, and what other calls read left apart."""
from collections import Counter

import numpy as np
import pytest
from test_shared_kv import lowered

from soliton import interp, ir
from soliton.lower import joining, partition, stage
from soliton.lower import weights as P5


def program_of(module):
    return module.functions[0]


def inputs_of(program, rng):
    """Random arguments by value id; a position past the window, and some padded rows."""
    values = program.value_map()
    S = next(values[p.value].shape[3] for p in program.args if p.role == "hidden")
    fixed = {"position": np.array(14, np.int32), "lengths": np.array([13 if S >= 16 else max(1, S - 3)], np.int32)}
    return {p.value: fixed[p.role] if p.role in fixed else
            (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float32) for p in program.args}


@pytest.mark.parametrize("periods", [1, 2])
@pytest.mark.parametrize("entry", ["decode/gemma4", "prefill/gemma4", "verify/gemma4", "decode/gemma4-bf16"])
def test_the_program_gives_the_same_bits(traced, entry, periods):
    before = lowered(traced[entry][0])
    weights = P5.bind(before, traced["store/" + entry.split("/")[1]])
    apart = partition.run(before, periods)
    joined = joining.run(apart)
    assert ir.verify(joined) == [], ir.verify(joined)[:5]
    a, b = program_of(apart), program_of(joined)
    assert [(p.value, p.role, p.state) for p in a.args] == [(p.value, p.role, p.state) for p in b.args]
    assert [(p.role, p.state) for p in a.results] == [(p.role, p.state) for p in b.results]
    inputs = inputs_of(a, np.random.default_rng(0))
    want, got = interp.run(apart, a.name, inputs, weights), interp.run(joined, b.name, inputs, weights)
    for p, q in zip(a.results, b.results, strict=True):
        np.testing.assert_array_equal(got[q.value], want[p.value], err_msg=p.state or p.role)


def test_what_only_one_call_reads_or_stores_is_joined(traced):
    """Two segments that own their caches, of blocks (sliding, sliding, full), run by one function. The blocks after
    them read the window of block 4 and the rows that blocks 4 and 5 add, the second call's last two, so of that
    function the first block's two windows and two results alone are joined."""
    apart = partition.run(lowered(traced["decode/gemma4"][0]))
    joined = joining.run(apart)
    before, after = (Counter(op.kind for op in program_of(m).ops) for m in (apart, joined))
    assert (before["host.kv_window"], after["host.kv_window"]) == (8, 6)
    assert (before["host.kv_store"], after["host.kv_store"]) == (12, 10)
    assert after["host.predict"] == before["host.predict"] == 4
    own, shared = joined.function("segment"), joined.function("segment_b")
    was = apart.function("segment")
    assert len(own.args) == len(was.args) - 1 and len(own.results) == len(was.results) - 1
    assert [p.role for p in own.args].count("kv_windows") == 1 and [p.role for p in own.results].count("kv_new") == 1
    assert shared is apart.function("segment_b")
    values = own.value_map()
    assert next(values[p.value].shape for p in own.args if p.role == "kv_windows") == (1, 2 * 64, 1, 12)
    stores = [op for op in program_of(joined).ops if op.kind == "host.kv_store" and "caches" in op.attrs]
    names = {p.value: p.state for p in program_of(joined).args}
    assert [[names[o] for o in op.operands[:2]] for op in stores] == [["kv_k[0]", "kv_v[0]"], ["kv_k[3]", "kv_v[3]"]]


def test_the_stage_joins_when_asked(traced):
    module = traced["decode/gemma4"][0]
    apart, joined = stage.lower_module(module, "exact"), stage.lower_module(module, "exact", join_caches=True)
    assert ir.verify(joined) == [] and len(program_of(joined).ops) < len(program_of(apart).ops)
    assert {v.dtype for v in joined.function("segment").values if v.const is None} == {"fp16"}
    head = traced["head/gemma4"][0]
    assert ir.dumps(stage.lower_module(head, "exact", join_caches=True)) == ir.dumps(stage.lower_module(head, "exact"))


def test_a_module_before_its_partition_is_refused(traced):
    with pytest.raises(ValueError, match="run P10 first"):
        joining.run(lowered(traced["decode/gemma4"][0]))
