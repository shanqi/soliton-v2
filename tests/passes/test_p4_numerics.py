"""P4 `numerics`: the DeltaNet recurrence's v scaled by a power of two and its gated norm's ε by the square (ADR-026):
exact against the interpreter at decode and prefill, the recurrent state holding c·S; nothing changes where the
recurrence's output has another reader."""
import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import canonicalize, hoist, numerics, raising
from soliton.lower import weights as P5


def raised(module):
    return hoist.run(raising.run(canonicalize.run(module)))


@pytest.mark.parametrize("entry", ["decode", "prefill", "decode/bf16", "prefill/bf16", "prefill/gdn"])
def test_the_scaled_recurrence_computes_the_same_function(traced, entry):
    """Exactly (the scale is a power of two), with the recurrent state passed in and returned as c·S; the conv window
    does not change."""
    c = numerics.V_SCALE
    before = raised(traced[entry][0])
    after = numerics.run(before)
    assert ir.verify(after) == []
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    f = before.function("block_linear")
    fv = f.value_map()
    rng = np.random.default_rng(2)
    data = {p.value: np.array([13], np.int32) if p.role == "lengths" else
            (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
    scaled = {p.value: data[p.value] * c if p.role == "recurrent" else data[p.value] for p in f.args}
    template = next(t for t in before.templates if t.function == "block_linear")
    for inst in template.instances:
        mine = interp.run(before, "block_linear", data, weights, instance=inst.name)
        theirs = interp.run(after, "block_linear", scaled, weights, instance=inst.name)
        for p in f.results:
            a, b = mine[p.value], theirs[p.value] / (c if p.role == "recurrent_out" else 1.0)
            np.testing.assert_array_equal(b, a, err_msg=f"{inst.name} {p.role}")


def test_the_rewrite_scales_v_and_the_norms_epsilon(traced):
    before = raised(traced["decode"][0])
    after = numerics.run(before, v_scale=2.0 ** 7)
    f, g = before.function("block_linear"), after.function("block_linear")
    (delta,) = [op for op in g.ops if op.kind == "soliton.gated_delta"]
    scale = next(op for op in g.ops if delta.operands[2] in op.results)
    assert scale.kind == "mlx.Multiply" and g.value_map()[scale.operands[1]].const == {"inline": 2.0 ** 7}
    norm = next(op for op in g.ops if op.kind == "soliton.gated_rms_norm")
    assert norm.attrs["eps"] == pytest.approx(next(op for op in f.ops if op.id == norm.id).attrs["eps"] * 2.0 ** 14)
    assert numerics.run(before, v_scale=1.0).function("block_linear").ops == f.ops


def test_a_recurrence_whose_output_has_another_reader_is_not_scaled(traced):
    """Scaling is exact only where the gated norm alone reads the output."""
    before = raised(traced["decode"][0])
    f = before.function("block_linear")
    (delta,) = [op for op in f.ops if op.kind == "soliton.gated_delta"]
    y = f.value_map()[delta.results[0]]
    extra = ir.Value(f"{y.id}.extra", y.shape, y.dtype)
    g = ir.Function(f.name, f.entry, f.args, [*f.results, ir.Port(extra.id, "extra")], f.states, [*f.values, extra],
                    [*f.ops, ir.Op("extra.op", "mlx.Exp", [y.id], [extra.id])], f.regions)
    module = ir.Module(before.stage, before.metadata, [g if x.name == f.name else x for x in before.functions],
                       before.weights, before.states, before.templates)
    assert numerics.run(module).function("block_linear").ops == g.ops


def test_the_scale_is_recorded_on_every_blocks_state_at_every_entry_point(traced):
    """Decode and prefill scale alike, so the buffers they share hold the same c·S; the conv window keeps 1."""
    for entry in ("decode", "prefill"):
        after = numerics.run(raised(traced[entry][0]))
        scales = {s.name: s.scale for s in after.states}
        assert {n: v for n, v in scales.items() if n.startswith("recurrent")} == {
            f"recurrent[{i}]": numerics.V_SCALE for i in range(3)}
        assert all(v == 1.0 for n, v in scales.items() if not n.startswith("recurrent"))
        assert ir.loads(ir.dumps(after)).states == after.states


@pytest.mark.parametrize("which", ["old", "next"])
def test_a_state_another_op_reads_is_not_scaled(traced, which):
    """Another reader of the old state, or of the next one, would see c·S: the recurrence keeps its scale of 1."""
    before = raised(traced["decode"][0])
    f = before.function("block_linear")
    (delta,) = [op for op in f.ops if op.kind == "soliton.gated_delta"]
    state = delta.operands[7] if which == "old" else delta.results[1]
    v = f.value_map()[state]
    extra = ir.Value(f"{state}.extra", v.shape, v.dtype)
    g = ir.Function(f.name, f.entry, f.args, [*f.results, ir.Port(extra.id, "extra")], f.states, [*f.values, extra],
                    [*f.ops, ir.Op("extra.op", "mlx.Abs", [state], [extra.id])], f.regions)
    module = ir.Module(before.stage, before.metadata, [g if x.name == f.name else x for x in before.functions],
                       before.weights, before.states, before.templates)
    after = numerics.run(module)
    assert after.function("block_linear").ops == g.ops
    assert all(s.scale == 1.0 for s in after.states)
