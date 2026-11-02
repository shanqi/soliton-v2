"""P6 `layout_bc1s`: within tolerance of the interpreter on the tiny model's entry points (after P1–P3 and P5 in fp16
mode), the hidden ports converted between layouts, and the blocks' dense work in Neural Engine ops over BC1S."""
from collections import Counter

import numpy as np
import pytest
from equivalence import ENTRIES, random_inputs, runs

from soliton import interp, ir
from soliton.lower import canonicalize, hoist, layout, raising
from soliton.lower import weights as P5


def lowered(module):
    return P5.run(hoist.run(raising.run(canonicalize.run(module))), "fp16")


def to_port(array, value):
    """A standard (B, S, C) array in a port's layout."""
    return np.transpose(array, (0, 2, 1))[:, :, None, :] if value.layout == "bc1s" else array


def from_port(array, value):
    return np.transpose(array[:, :, 0, :], (0, 2, 1)) if value.layout == "bc1s" else array


@pytest.mark.parametrize("entry", ENTRIES)
def test_bc1s_keeps_every_entry_point_within_tolerance(traced, entry):
    """fp32 tolerance; for bfloat16 rows, bfloat16 rounding: P6 casts a lowered value to its declared dtype where
    the ne ops promoted it (RoPE's float32 tables), and the interpreter rounds at casts only."""
    module, _ = traced[entry]
    before = lowered(module)
    after = layout.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    rng = np.random.default_rng(0)
    for name, instance in runs(before):
        f, g = before.function(name), after.function(name)
        inputs = random_inputs(f, rng)
        fv, gv = f.value_map(), g.value_map()
        mine = interp.run(before, name, inputs, weights, instance=instance)
        theirs = interp.run(after, name, {q.value: to_port(inputs[p.value], gv[q.value])
                                          for p, q in zip(f.args, g.args, strict=True)}, weights, instance=instance)
        for p, q in zip(f.results, g.results, strict=True):
            a, b = mine[p.value], from_port(theirs[q.value], gv[q.value])
            tolerance = 1e-2 if entry.endswith("bf16") else 1e-4
            np.testing.assert_allclose(b, a, rtol=tolerance, atol=tolerance * max(1.0, float(np.abs(a).max())),
                                       err_msg=f"{name} {instance} {p.role}")
        assert all(fv[p.value].layout == "std" for p in f.args)


def test_the_dense_work_runs_in_ne_ops_over_bc1s(traced):
    after = layout.run(lowered(traced["decode"][0]))
    for name in ("block_linear", "block_full"):
        f = after.function(name)
        kinds = Counter(op.kind for op in f.ops)
        assert not {"soliton.linear", "soliton.glu_mlp", "soliton.rms_norm", "soliton.residual_add"} & set(kinds)
        assert kinds["ne.conv1x1"] >= 7, kinds
        hidden = next(p for p in f.args if p.role == "hidden")
        assert f.value_map()[hidden.value].layout == "bc1s"
    f = after.function("block_full")
    producer = {r: op for op in f.ops for r in op.results}
    assert not any(op.kind == "soliton.rotate" for op in f.ops)
    left = [op for op in f.ops if op.kind == "mlx.Transpose"]          # only attention's output, until P7
    assert len(left) == 1 and producer[left[0].operands[0]].kind == "soliton.attention"
