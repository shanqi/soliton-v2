"""P6 `layout_bc1s`: within tolerance of the interpreter on the tiny model's entry points (after P1–P3 and P5 in fp16
mode), the hidden ports converted between layouts, and the blocks' dense work in Neural Engine ops over BC1S."""
from collections import Counter

import numpy as np
import pytest
from equivalence import ENTRIES, random_inputs, runs

from soliton import interp, ir
from soliton.ir.verify import unsafe_constant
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
    """Relative to each result's largest value: 5e-6 in float32. In bfloat16, 1e-4: a path through mlx-lm's cast back
    to bfloat16 may flip a rounding where the float32 arithmetic differs by an ulp. The attention block takes 5e-3:
    P6 casts RoPE's result (float32, from the float32 tables) back to its declared bfloat16, as MLX's RoPE rounds,
    while the interpreter rounds at casts only."""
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
            tolerance = (5e-3 if name == "block_full" else 1e-4) if entry.endswith("bf16") else 5e-6
            np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * float(np.abs(a).max()),
                                       err_msg=f"{name} {instance} {p.role}")
        assert all(fv[p.value].layout == "std" for p in f.args)


@pytest.mark.parametrize("entry", ENTRIES)
def test_every_inline_constant_is_safe_in_fp16(traced, entry):
    """The verifier's rule for Neural Engine regions holds before P10 assigns them: the norms carry no ε below fp16's
    smallest normal (M0's norm form)."""
    after = layout.run(lowered(traced[entry][0]))
    unsafe = [(f.name, v.id, v.const["inline"]) for f in after.functions if f.entry != "reference"
              for v in f.values if v.const and "inline" in v.const and unsafe_constant(v)]
    assert unsafe == []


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
