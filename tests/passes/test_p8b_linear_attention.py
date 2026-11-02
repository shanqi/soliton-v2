"""P8b `lower_linear_attention`, decode: the DeltaNet blocks after P1–P7 against the interpreter, their states compared
through their realizations (the conv's 4-tap window, the recurrent state's grouped mmGy layout)."""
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


def test_prefill_is_left_for_the_chunked_form(traced):
    before = lowered(traced["prefill"][0])
    after = linear_attention.run(before)
    assert after.function("block_linear").ops == before.function("block_linear").ops
