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


@pytest.mark.parametrize("entry", ["prefill", "prefill/bf16", "prefill/gdn", "prefill/slow"])
@pytest.mark.parametrize("n, block", [(16, 16), (16, 4), (13, 4), (13, 16), (5, 8), (1, 4), (0, 16)])
def test_the_chunked_formulation_matches_on_real_rows_and_realized_states(traced, entry, n, block):
    """Within 1e-5 of each result's largest value for a full chunk, right-padded ones and an empty one, with the solve
    in one diagonal block or several: the outputs of the n real rows, the conv's last K − 1 inputs and the state. The
    tiny model's decays are fast; "/slow" sets exp(A_log) to 1e-3, so that the old state carries through the chunk."""
    tolerance = 1e-5
    slow = entry.endswith("/slow")
    entry = entry.removesuffix("/slow")
    module, _ = traced[entry]
    before = lowered(module)
    after = linear_attention.run(before, block=block)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    if slow:
        weights = {w: np.full_like(np.asarray(x), np.log(1e-3)) if w.endswith("A_log") else x
                   for w, x in weights.items()}
        assert any(w.endswith("A_log") for w in weights)
    f, g = before.function("block_linear"), after.function("block_linear")
    fv, gv = f.value_map(), g.value_map()
    rng = np.random.default_rng(n)
    mine_in = {p.value: np.array([n], np.int32) if p.role == "lengths" else
               (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
    by_role = {p.role: mine_in[p.value] for p in f.args}
    _, hv, dv, dk = fv[next(p.value for p in f.args if p.role == "recurrent")].shape
    hk = gv[next(p.value for p in g.args if p.role == "recurrent")].shape[1]
    theirs_in = realized(by_role, g, hk)
    template = next(t for t in before.templates if t.function == "block_linear")
    for inst in template.instances:
        mine = interp.run(before, "block_linear", mine_in, weights, instance=inst.name)
        theirs = interp.run(after, "block_linear", theirs_in, weights, instance=inst.name)
        for p, q in zip(f.results, g.results, strict=True):
            a, b = mine[p.value], theirs[q.value]
            if q.role == "conv_out":
                b = b[:, 1:, 0, :]
            elif q.role == "recurrent_out":
                b = from_mmgy(b, hv, dv)
            else:
                a, b = a[..., :n], b[..., :n]                           # padded rows' outputs are not used
            if a.size:
                np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * float(np.abs(a).max()),
                                           err_msg=f"{inst.name} {p.role}")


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


def test_a_block_that_does_not_divide_the_chunk_declines(traced):
    after = linear_attention.run(lowered(traced["prefill"][0]), block=5)
    kinds = Counter(op.kind for op in after.function("block_linear").ops)
    assert kinds["soliton.gated_delta"] == 1 and not kinds["soliton.causal_conv1d"], kinds
    shapes = {s.name.split("[")[0]: s.shape for s in after.states}
    assert shapes["recurrent"] == (1, 6, 32, 32) and shapes["conv"] == (1, 4, 1, 2 * 2 * 32 + 6 * 32)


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
