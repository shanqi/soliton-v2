"""The layout clean-up: exact against the interpreter on the lowered entry points, and it removes the bridges P6 and
P7 leave where a value leaves one layout and comes back."""
from collections import Counter

import numpy as np
import pytest
from equivalence import Builder

from soliton import interp, ir
from soliton.lower import attention, canonicalize, hoist, layout, peephole, raising
from soliton.lower import weights as P5


def lowered(module):
    return attention.run(layout.run(P5.run(hoist.run(raising.run(canonicalize.run(module))), "fp16")))


@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "prefill/hd256", "decode/bf16", "prefill/bf16"])
def test_the_clean_up_is_exact(traced, entry):
    module, _ = traced[entry]
    before = lowered(module)
    after = peephole.run(before)
    assert ir.verify(after) == []
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    rng = np.random.default_rng(0)
    for f in before.functions:
        if f.entry == "reference":
            continue
        g = after.function(f.name)
        template = next((t for t in before.templates if t.function == f.name), None)
        values = f.value_map()
        inputs = {p.value: (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float32)
                  if values[p.value].dtype in ("fp32", "fp16", "bf16") else np.array(
                      [5] if values[p.value].shape else 5, np.int32) for p in f.args}
        inst = template.instances[0].name if template else None
        mine = interp.run(before, f.name, inputs, weights, instance=inst)
        theirs = interp.run(after, f.name, {q.value: inputs[p.value] for p, q in zip(f.args, g.args, strict=True)},
                            weights, instance=inst)
        for p, q in zip(f.results, g.results, strict=True):
            np.testing.assert_array_equal(mine[p.value], theirs[q.value], err_msg=f"{f.name} {p.role}")


def test_the_attention_output_reaches_its_rows_by_one_reshape(traced):
    before = lowered(traced["prefill"][0])
    after = peephole.run(before)
    moves = lambda m: Counter(op.kind for op in m.function("block_full").ops if "ranspose" in op.kind)  # noqa: E731
    assert sum(moves(after).values()) < sum(moves(before).values()), (moves(before), moves(after))
    assert "mlx.Transpose" not in moves(after)


@pytest.mark.parametrize("shape, perm, keeps_order", [((1, 6, 1), [0, 2, 1], True), ((1, 6, 1), [1, 0, 2], True),
                                                       ((2, 3, 1), [1, 0, 2], False)])
def test_a_transpose_of_unit_axes_is_a_reshape(shape, perm, keeps_order):
    b = Builder()
    x = b.value(shape)
    y = b.op("ne.transpose", x, perm=perm)
    after = peephole.run(b.module([x], [y]))
    assert [op.kind for op in after.function("f").ops] == (["ne.reshape"] if keeps_order else ["ne.transpose"])
