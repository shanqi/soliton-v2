"""P8b `lower_linear_attention`: the DeltaNet blocks after P1–P7 against the interpreter at decode and prefill, their
states compared through their realizations (the conv's 4-tap window, the recurrent state's grouped mmGy layout) and
prefill's outputs on its real rows; EXP-0012's rules on the lowered states."""
from collections import Counter

import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import PIPELINE, linear_attention, peephole
from soliton.lower import weights as P5


def lowered(module):
    """The module through the pipeline up to P8b (fp16 weights), then the clean-up."""
    for pid, run in PIPELINE:
        if pid == "P8b":
            break
        module = P5.run(module, "fp16") if pid == "P5" else run(module)
    return peephole.run(module)


def taps(window):
    """A standard window (1, K − 1, C) as the 4-tap state (1, K, 1, C), its first row free (filled with noise)."""
    noise = np.random.default_rng(9).standard_normal((1, 1, window.shape[2])).astype(np.float32)
    return np.concatenate([noise, window], axis=1)[:, :, None, :]


def mmgy(state, hk):
    """A standard state (1, hv, dv, dk) as (1, hk, dk, r·dv): S'[j, d, r'·dv + v] = S[j·r + r', v, d]."""
    _, hv, dv, dk = state.shape
    r = hv // hk
    return state.reshape(1, hk, r, dv, dk).transpose(0, 1, 4, 2, 3).reshape(1, hk, dk, r * dv)


def from_mmgy(state, hv, dv):
    _, hk, dk, _ = state.shape
    return state.reshape(1, hk, dk, hv // hk, dv).transpose(0, 1, 3, 4, 2).reshape(1, hv, dv, dk)


@pytest.mark.parametrize("entry", ["decode", "decode/bf16", "decode/gdn"])
def test_the_decode_formulation_matches_on_its_realized_states(traced, entry):
    """Within 1e-6 of each result's largest value: the tiny model (3 value heads per key head, dk = dv), in bfloat16,
    and with one value head per key head and dv < dk."""
    tolerance = 1e-6
    module, _ = traced[entry]
    before = lowered(module)
    after = linear_attention.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    f, g = before.function("block_linear"), after.function("block_linear")
    fv, gv = f.value_map(), g.value_map()
    rng = np.random.default_rng(0)
    mine_in = {p.value: (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
    by_role = {p.role: mine_in[p.value] for p in f.args}
    _, hv, dv, dk = fv[next(p.value for p in f.args if p.role == "recurrent")].shape
    hk = gv[next(p.value for p in g.args if p.role == "recurrent")].shape[1]
    theirs_in = {q.value: taps(by_role["conv"]) if q.role == "conv" else mmgy(by_role["recurrent"], hk)
                 if q.role == "recurrent" else by_role[q.role] for q in g.args}
    template = next(t for t in before.templates if t.function == "block_linear")
    for inst in template.instances:
        mine = interp.run(before, "block_linear", mine_in, weights, instance=inst.name)
        theirs = interp.run(after, "block_linear", theirs_in, weights, instance=inst.name)
        for p, q in zip(f.results, g.results, strict=True):
            a, b = mine[p.value], theirs[q.value]
            b = b[:, 1:, 0, :] if q.role == "conv_out" else from_mmgy(b, hv, dv) if q.role == "recurrent_out" else b
            np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * float(np.abs(a).max()),
                                       err_msg=f"{inst.name} {p.role}")


def test_decode_holds_no_composite_and_its_states_their_realized_shapes(traced):
    after = linear_attention.run(lowered(traced["decode"][0]))
    f = after.function("block_linear")
    kinds = Counter(op.kind for op in f.ops)
    assert not {"soliton.gated_delta", "soliton.causal_conv1d"} & set(kinds), kinds
    assert kinds["ne.matmul"] == 2
    assert not any(fn.entry == "reference" for fn in after.functions)
    shapes = {s.name.split("[")[0]: s.shape for s in after.states}
    assert shapes["conv"] == (1, 4, 1, 2 * 2 * 32 + 6 * 32) and shapes["recurrent"] == (1, 2, 32, 3 * 32)


def test_the_lowered_module_is_valid_soliton_ir(traced):
    """It validates against the format's schema, the conv kernel's permuted weight constant included."""
    import json
    import pathlib

    import jsonschema

    schema = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json")
                        .read_text())
    after = linear_attention.run(lowered(traced["decode"][0]))
    assert any("perm" in (v.const or {}) for v in after.function("block_linear").values)
    jsonschema.validate(ir.to_dict(after), schema)


def realized(by_role, g, hk):
    """The standard state arguments `by_role` as the lowered function g's realized ones."""
    return {q.value: taps(by_role["conv"]) if q.role == "conv" else mmgy(by_role["recurrent"], hk)
            if q.role == "recurrent" else by_role[q.role] for q in g.args}


@pytest.mark.parametrize("entry", ["prefill", "prefill/bf16", "prefill/gdn", "prefill/slow", "prefill/gdn/slow"])
@pytest.mark.parametrize("n, block", [(16, 16), (16, 4), (13, 4), (13, 16), (13, 5), (5, 8), (1, 4), (0, 16),
                                      (17, 4), (-1, 16)])
def test_the_chunked_formulation_matches_on_real_rows_and_realized_states(traced, entry, n, block):
    """Within 1e-5 of each result's largest value (1e-4 in bfloat16, where a cast back to bfloat16 may flip a rounding
    that the float32 arithmetic moved by an ulp, as in P6) for a full chunk, right-padded ones, an empty one and lengths
    beyond the chunk's ends, with the solve in one diagonal block or several (a block of 5 takes 4, which divides 16):
    the outputs of the real rows, the conv's last K − 1 inputs and the state, before and after the clean-up. The tiny
    model's decays are fast; "/slow" sets exp(A_log) between 1e-4 and 1e-2 per head, so that the old state carries
    through the chunk."""
    tolerance = 1e-4 if "bf16" in entry else 1e-5
    slow = entry.endswith("/slow")
    entry = entry.removesuffix("/slow")
    module, _ = traced[entry]
    before = lowered(module)
    after = linear_attention.run(before, block=block)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    cleaned = peephole.run(after)
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    if slow:
        weights = {w: np.log(np.geomspace(1e-4, 1e-2, np.size(x))).reshape(np.shape(x)).astype(np.float32)
                   if w.endswith("A_log") else x for w, x in weights.items()}
        assert any(w.endswith("A_log") for w in weights)
    f, g = before.function("block_linear"), after.function("block_linear")
    fv, gv = f.value_map(), g.value_map()
    rng = np.random.default_rng(n + 1)
    mine_in = {p.value: np.array([n], np.int32) if p.role == "lengths" else
               (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
    by_role = {p.role: mine_in[p.value] for p in f.args}
    _, hv, dv, dk = fv[next(p.value for p in f.args if p.role == "recurrent")].shape
    hk = gv[next(p.value for p in g.args if p.role == "recurrent")].shape[1]
    theirs_in = realized(by_role, g, hk)
    template = next(t for t in before.templates if t.function == "block_linear")
    real = min(max(n, 0), fv[next(p.value for p in f.args if p.role == "hidden")].shape[3])
    for inst in template.instances:
        mine = interp.run(before, "block_linear", mine_in, weights, instance=inst.name)
        for name, module_after in (("P8b", after), ("clean-up", cleaned)):
            h = module_after.function("block_linear")
            theirs = interp.run(module_after, "block_linear", {q.value: theirs_in[r.value] for q, r in
                                                               zip(h.args, g.args, strict=True)}, weights,
                                instance=inst.name)
            for p, q in zip(f.results, h.results, strict=True):
                a, b = mine[p.value], theirs[q.value]
                if q.role == "conv_out":
                    b = b[:, 1:, 0, :]
                elif q.role == "recurrent_out":
                    b = from_mmgy(b, hv, dv)
                else:
                    a, b = a[..., :real], b[..., :real]                 # padded rows' outputs are not used
                if a.size:
                    np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * float(np.abs(a).max()),
                                               err_msg=f"{name} {inst.name} {p.role}")


def test_prefill_holds_no_composite_and_its_states_match_decodes(traced):
    """Prefill's states take decode's realized shapes, so both entry points share the buffers; after the clean-up the
    one transpose left is the conv window's channels-first view."""
    decode = linear_attention.run(lowered(traced["decode"][0]))
    prefill = peephole.run(linear_attention.run(lowered(traced["prefill"][0])))
    f = prefill.function("block_linear")
    kinds = Counter(op.kind for op in f.ops)
    assert not {"soliton.gated_delta", "soliton.causal_conv1d"} & set(kinds), kinds
    assert not any(fn.entry == "reference" for fn in prefill.functions)
    assert {s.name: s.shape for s in prefill.states} == {s.name: s.shape for s in decode.states}
    values = f.value_map()
    transposes = [op for op in f.ops if op.kind in ("ne.transpose", "mlx.Transpose")]
    assert [values[op.operands[0]].shape for op in transposes] == [(1, 3, 1, 2 * 2 * 32 + 6 * 32)], transposes
    for op in f.ops:
        if op.kind == "ne.matmul":
            a, b = (values[o].shape for o in op.operands)
            assert len(a) == len(b) == 4 and a[:2] == b[:2], (op.id, a, b)


@pytest.mark.parametrize("entry", ["decode", "prefill"])
def test_the_states_keep_the_neural_engines_rules(traced, entry):
    """EXP-0012: each written state has a consumer besides its write, and every read of an old state is an ancestor
    of the written value."""
    f = linear_attention.run(lowered(traced[entry][0])).function("block_linear")
    producer = {r: op for op in f.ops for r in op.results}
    readers = Counter(o for op in f.ops for o in op.operands)

    def ancestors(v):
        seen, stack = set(), [v]
        while stack:
            op = producer.get(stack.pop())
            if op is not None and op.id not in seen:
                seen.add(op.id)
                stack.extend(op.operands)
        return seen
    for arg in (p for p in f.args if p.state is not None):
        written = next(p.value for p in f.results if p.state == arg.state)
        assert readers[written] >= 1, f"{arg.state}: the written value feeds only its write"
        before_write = ancestors(written)
        assert all(op.id in before_write for op in f.ops if arg.value in op.operands), arg.state


@pytest.mark.parametrize("block", [5, 7, 3])
def test_a_block_that_does_not_divide_the_chunk_takes_the_largest_that_does(traced, block):
    """16 rows in blocks of at most 5 or 7 take blocks of 4, of at most 3 blocks of 2: the recurrence is lowered and
    the states take decode's layouts, so the entry points still share their buffers."""
    after = linear_attention.run(lowered(traced["prefill"][0]), block=block)
    f = after.function("block_linear")
    assert not {"soliton.gated_delta", "soliton.causal_conv1d"} & {op.kind for op in f.ops}
    inverses = [f.value_map()[op.results[0]].shape for op in f.ops
                if op.kind == "ne.concat" and op.attrs["axis"] == 2 and op.id.startswith("op31")]
    assert (1, 6 * 16 // (4 if block > 3 else 2), 4 if block > 3 else 2, 4 if block > 3 else 2) in inverses
    shapes = {s.name.split("[")[0]: s.shape for s in after.states}
    assert shapes["recurrent"] == (1, 2, 32, 3 * 32) and shapes["conv"] == (1, 4, 1, 2 * 2 * 32 + 6 * 32)


def _with_extra_reader(module, role):
    """The module with the block's old `role` state also read by an op that feeds a result of its own."""
    f = module.function("block_linear")
    state = next(p.value for p in f.args if p.role == role)
    v = f.value_map()[state]
    out, two = ir.Value(f"{state}.extra", v.shape, v.dtype), ir.Value(f"{state}.two", (), "fp32", const={"inline": 2.0})
    g = ir.Function(f.name, f.entry, f.args, [*f.results, ir.Port(out.id, f"extra_{role}")], f.states,
                    [*f.values, out, two], [*f.ops, ir.Op(f"{state}.extra.op", "ne.mul", [state, two.id], [out.id])],
                    f.regions)
    return ir.Module(module.stage, module.metadata, [g if x.name == f.name else x for x in module.functions],
                     module.weights, module.states, module.templates)


def _with_mask(module, kind):
    """The module with the recurrence's mask computed by `kind` in place of `rows < lengths`."""
    f = module.function("block_linear")
    masks = {op.operands[8] for op in f.ops if op.kind == "soliton.gated_delta" and len(op.operands) > 8}
    ops = [ir.Op(op.id, kind, op.operands, op.results, op.attrs, op.provenance) if op.kind == "mlx.Less" and
           op.results[0] in masks else op for op in f.ops]
    g = ir.Function(f.name, f.entry, f.args, f.results, f.states, f.values, ops, f.regions)
    return ir.Module(module.stage, module.metadata, [g if x.name == f.name else x for x in module.functions],
                     module.weights, module.states, module.templates)


@pytest.mark.parametrize("entry", ["decode", "prefill"])
@pytest.mark.parametrize("role, kind", [("recurrent", "soliton.gated_delta"), ("conv", "soliton.causal_conv1d")])
def test_a_state_another_op_reads_is_left_as_it_is(traced, entry, role, kind):
    """The pass swaps a realized argument in for the old state, so a state with another reader declines (EXP-0012's
    rule that every read of an old state precedes its write holds for the realized one only)."""
    before = _with_extra_reader(lowered(traced[entry][0]), role)
    after = linear_attention.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:3]
    f = after.function("block_linear")
    assert kind in {op.kind for op in f.ops}
    shapes = {s.name.split("[")[0]: s.shape for s in after.states}
    assert shapes[role] == {s.name.split("[")[0]: s.shape for s in before.states}[role]


@pytest.mark.parametrize("kind", ["mlx.GreaterEqual", "mlx.LessEqual"])
def test_a_mask_that_is_not_right_padding_is_left_as_it_is(traced, kind):
    """Rows ≥ n, or rows ≤ n, are not the row mask the host builds: the recurrence keeps its composite."""
    after = linear_attention.run(_with_mask(lowered(traced["prefill"][0]), kind))
    assert ir.verify(after) == []
    assert "soliton.gated_delta" in {op.kind for op in after.function("block_linear").ops}


@pytest.mark.parametrize("length", [-1, 0, 1, 7, 16, 17])
def test_the_hosts_selection_of_the_4_tap_window(length):
    """The K rows of [window ; rows] ending at the real length; with no real row, the window's own K − 1 and a free
    first tap."""
    from soliton.interp import lowered as host

    window, chunk = 3, 16
    (out,) = host.conv_select([np.array([length], np.int32)], {"window": window, "chunk": chunk, "taps": 4})
    rows = np.arange(window + chunk, dtype=np.float32)
    picked = rows @ out[0, 0]
    end = min(max(length, 0), chunk)
    want = np.arange(end - 1, end + window, dtype=np.float32)
    assert out.shape == (1, 1, window + chunk, 4) and (out.sum(axis=2) <= 1).all()
    assert (picked[1:] == want[1:]).all() and (picked[0] == want[0] if end else out[0, 0, :, 0].sum() == 0)
