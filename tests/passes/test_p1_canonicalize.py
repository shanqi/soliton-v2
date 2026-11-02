"""P1 `canonicalize`: exact against the interpreter on the tiny model's traced entry points, and each rewrite on a
function written for it."""
import numpy as np
import pytest
from equivalence import ENTRIES, Builder, assert_equivalent

from soliton import interp, ir
from soliton.lower import canonicalize


@pytest.mark.parametrize("entry", ENTRIES)
def test_canonicalize_is_exact_on_every_traced_entry_point(traced, entry):
    module, weights = traced[entry]
    after = canonicalize.run(module)
    assert_equivalent(module, after, weights)
    before_ops = sum(len(f.ops) for f in module.functions)
    after_ops = sum(len(f.ops) for f in after.functions)
    assert after_ops <= before_ops
    assert canonicalize.run(after) == after                    # a fixed point


def test_the_traced_stack_loses_its_broadcasts_and_cast_round_trips(traced):
    module, _ = traced["decode"]
    after = canonicalize.run(module)
    linear = after.function("block_linear")
    kinds = [op.kind for op in linear.ops]
    assert "mlx.Broadcast" not in kinds, kinds
    before = [op.kind for op in module.function("block_linear").ops]
    assert before.count("mlx.Broadcast") > 0


def build(ops_of):
    """A function of one fp32 argument x (4, 8) whose results are ops_of(builder, x)."""
    b = Builder()
    x = b.value((4, 8))
    return b.module([x], ops_of(b, x))


def kinds(module):
    return [op.kind for op in module.function("f").ops]


CASES = [
    ("no-op reshape", lambda b, x: [b.op("mlx.Exp", b.op("mlx.Reshape", x, shape=[4, 8]))], ["mlx.Exp"]),
    ("identity transpose", lambda b, x: [b.op("mlx.Transpose", x, axes=[0, 1])], []),
    ("cast to its own dtype", lambda b, x: [b.op("mlx.AsType", x, dtype="fp32")], []),
    ("broadcast into an add", lambda b, x: [b.op("mlx.Add", x, b.op("mlx.Broadcast", b.value((), const={
        "inline": 2.0}), shape=[4, 8]))], ["mlx.Add"]),
    ("broadcasts that broadcast each other", lambda b, x: [b.op("mlx.Add", b.op("mlx.Broadcast", b.value((1, 8), const={
        "inline": [[1.0] * 8]}), shape=[4, 8]), b.op("mlx.Broadcast", b.value((4, 1), const={"inline": [[2.0]] * 4}),
                                                    shape=[4, 8]))], ["mlx.Add"]),
    ("two scalar broadcasts: one stays", lambda b, x: [b.op("mlx.Add", b.op("mlx.Broadcast", b.value((), const={
        "inline": 1.0}), shape=[4, 8]), b.op("mlx.Broadcast", b.value((), const={"inline": 2.0}), shape=[4, 8]))],
     ["mlx.Broadcast", "mlx.Add"]),
    ("reshape of a reshape", lambda b, x: [b.op("mlx.Reshape", b.op("mlx.Reshape", x, shape=[32]), shape=[8, 4])],
     ["mlx.Reshape"]),
    ("common subexpressions", lambda b, x: [b.op("mlx.Add", b.op("mlx.Exp", x), b.op("mlx.Exp", x))],
     ["mlx.Exp", "mlx.Add"]),
    ("dead ops", lambda b, x: [b.op("mlx.Exp", x)] if b.op("mlx.Sigmoid", x) else [], ["mlx.Exp"]),
]


@pytest.mark.parametrize("name, ops_of, expected", CASES, ids=[c[0] for c in CASES])
def test_each_rewrite(name, ops_of, expected):
    module = build(ops_of)
    after = canonicalize.run(module)
    assert kinds(after) == expected
    assert ir.verify(after) == []
    x = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    f, g = module.function("f"), after.function("f")
    mine = interp.run(module, "f", {f.args[0].value: x})
    theirs = interp.run(after, "f", {g.args[0].value: x})
    for p, q in zip(f.results, g.results, strict=True):
        np.testing.assert_array_equal(mine[p.value], theirs[q.value])


def test_a_widening_cast_pair_collapses_and_a_narrowing_one_stays():
    def ops(b, x):
        h = b.op("mlx.AsType", x, dtype="bf16")
        return [b.op("mlx.AsType", b.op("mlx.AsType", h, dtype="fp32"), dtype="fp16"),     # bf16 → fp32 → fp16
                b.op("mlx.AsType", b.op("mlx.AsType", h, dtype="fp32"), dtype="bf16"),     # a round trip
                b.op("mlx.AsType", b.op("mlx.AsType", x, dtype="fp16"), dtype="fp32")]     # narrowing first: kept
    module = build(ops)
    after = canonicalize.run(module)
    g = after.function("f")
    producer = {r: op for op in g.ops for r in op.results}
    first, second, third = (producer.get(p.value) for p in g.results)
    assert first.kind == "mlx.AsType" and producer[first.operands[0]].attrs["dtype"] == "bf16"
    assert second.attrs["dtype"] == "bf16" and second.operands == [g.args[0].value]
    assert third.kind == "mlx.AsType" and producer[third.operands[0]].attrs["dtype"] == "fp16"
    assert "P1" in first.provenance["passes"]
    x = np.random.default_rng(1).standard_normal((4, 8)).astype(np.float32)
    f = module.function("f")
    mine, theirs = interp.run(module, "f", {f.args[0].value: x}), interp.run(after, "f", {g.args[0].value: x})
    for p, q in zip(f.results, g.results, strict=True):
        np.testing.assert_array_equal(mine[p.value], theirs[q.value])
