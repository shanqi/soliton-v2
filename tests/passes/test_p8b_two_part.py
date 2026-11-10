"""P8b with `decay` "two_part" (ADR-052): each recurrent state as two fp16 halves, hi + lo, the decay as S − c·S with
c = 1 − g at fp16's relative precision. Against the interpreter at decode, prefill and the verify's `states` variant on
realized states (hi + lo compared with the standard state); EXP-0012's rules on both halves; the halves' declarations;
and the reason for it all: through many fp16 decode steps, the declared rounding's emulation of the device, a slowly
decaying state keeps its decay, where plain decay, whose g rounds to 1, does not."""
import numpy as np
import pytest
from test_p8b_linear_attention import from_mmgy, lowered, mmgy, recurrence_alone, taps

from soliton import interp, ir
from soliton.lower import linear_attention, peephole, precision, stage
from soliton.lower import weights as P5


def split(state):
    """A float32 state as its two fp16 halves, hi (rounded to fp16) and lo (the rest): hi + lo = state exactly."""
    hi = state.astype(np.float16).astype(np.float32)
    return hi, (state - hi).astype(np.float32)


def two_part_inputs(f, g, by_role, hk):
    """The lowered function g's realized arguments for the standard ones `by_role`: the window as the 4-tap state,
    the recurrent state split into its halves on the mmGy layout."""
    hi, lo = split(mmgy(by_role["recurrent"], hk))
    realized = {"conv": lambda: taps(by_role["conv"]), "recurrent": lambda: hi, "recurrent_lo": lambda: lo}
    return {q.value: realized[q.role]() if q.role in realized else by_role[q.role] for q in g.args}


def store_of(traced, entry):
    return traced["store" + entry[entry.index("/"):] if "/" in entry else "store"]


def check(f, g, mine, theirs, hv, dv, real, tolerance, where):
    """f's results against g's: the conv window's last K − 1 rows, hi + lo against the standard state, the real rows'
    outputs, each within `tolerance` of its largest value."""
    out = {q.role: theirs[q.value] for q in g.results}
    for p in f.results:
        a = mine[p.value]
        if p.role == "conv_out":
            b = out["conv_out"][:, 1:, 0, :]
        elif p.role == "recurrent_out":
            b = from_mmgy(out["recurrent_out"] + out["recurrent_lo_out"], hv, dv)
        else:
            a, b = a[..., :real], out[p.role][..., :real]
        if a.size:
            np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * float(np.abs(a).max()),
                                       err_msg=f"{where} {p.role}")


@pytest.mark.parametrize("entry", ["decode", "decode/bf16", "decode/gdn", "decode/ratio2"])
def test_the_two_part_step_matches_on_its_realized_states(traced, entry):
    """Within 1e-6 of each result's largest value, as plain decay's step (test_p8b_linear_attention), lo nonzero."""
    module, _ = traced[entry]
    before = lowered(module)
    after = linear_attention.run(before, decay="two_part")
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, store_of(traced, entry))
    f, g = before.function("block_linear"), after.function("block_linear")
    fv, gv = f.value_map(), g.value_map()
    rng = np.random.default_rng(0)
    mine_in = {p.value: (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
    by_role = {p.role: mine_in[p.value] for p in f.args}
    _, hv, dv, _ = fv[next(p.value for p in f.args if p.role == "recurrent")].shape
    hk = gv[next(p.value for p in g.args if p.role == "recurrent")].shape[1]
    theirs_in = two_part_inputs(f, g, by_role, hk)
    for inst in next(t for t in before.templates if t.function == "block_linear").instances:
        mine = interp.run(before, "block_linear", mine_in, weights, instance=inst.name)
        theirs = interp.run(after, "block_linear", theirs_in, weights, instance=inst.name)
        check(f, g, mine, theirs, hv, dv, None, 1e-6, inst.name)


@pytest.mark.parametrize("entry", ["prefill", "prefill/bf16", "prefill/slow", "prefill/ratio2/slow"])
@pytest.mark.parametrize("n, block", [(16, 16), (13, 4), (1, 4), (0, 16)])
def test_the_two_part_chunk_matches_on_real_rows_and_realized_states(traced, entry, n, block):
    """As plain decay's chunk (1e-5 of each result's largest value, 1e-4 in bfloat16), before and after the clean-up,
    lo nonzero; "/slow" sets exp(A_log) between 1e-4 and 1e-2 per head."""
    tolerance = 1e-4 if "bf16" in entry else 1e-5
    slow = entry.endswith("/slow")
    entry = entry.removesuffix("/slow")
    before = lowered(traced[entry][0])
    after = linear_attention.run(before, block=block, decay="two_part")
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, store_of(traced, entry))
    if slow:
        weights = {w: np.log(np.geomspace(1e-4, 1e-2, np.size(x))).reshape(np.shape(x)).astype(np.float32)
                   if w.endswith("A_log") else x for w, x in weights.items()}
    f = before.function("block_linear")
    fv = f.value_map()
    rng = np.random.default_rng(n + 1)
    mine_in = {p.value: np.array([n], np.int32) if p.role == "lengths" else
               (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
    by_role = {p.role: mine_in[p.value] for p in f.args}
    _, hv, dv, _ = fv[next(p.value for p in f.args if p.role == "recurrent")].shape
    real = min(max(n, 0), fv[next(p.value for p in f.args if p.role == "hidden")].shape[3])
    for name, module_after in (("P8b", after), ("clean-up", peephole.run(after))):
        g = module_after.function("block_linear")
        hk = g.value_map()[next(p.value for p in g.args if p.role == "recurrent")].shape[1]
        theirs_in = two_part_inputs(f, g, by_role, hk)
        for inst in next(t for t in before.templates if t.function == "block_linear").instances:
            mine = interp.run(before, "block_linear", mine_in, weights, instance=inst.name)
            theirs = interp.run(module_after, "block_linear", theirs_in, weights, instance=inst.name)
            check(f, g, mine, theirs, hv, dv, real, tolerance, f"{name} {inst.name}")


def test_the_states_variant_writes_the_pair_and_returns_hi_rows(traced):
    """The verify's `states` variant (P8b's `positions`): its written hi + lo is the plain variant's written state
    from S = hi + lo (1e-5 of the largest value); with lo zero its rows are the plain variant's exactly."""
    before = lowered(traced["verify"][0])
    plain = linear_attention.run(before, positions=True)
    two = linear_attention.run(before, positions=True, decay="two_part")
    assert ir.verify(two) == [], ir.verify(two)[:5]
    weights = P5.bind(before, traced["store"])
    f, p, g = (m.function("block_linear") for m in (before, plain, two))
    fv = f.value_map()
    rng = np.random.default_rng(5)
    by_role = {q.role: np.array([8], np.int32) if q.role == "lengths" else
               (rng.standard_normal(fv[q.value].shape) * 0.5).astype(np.float32) for q in f.args}
    hk = g.value_map()[next(q.value for q in g.args if q.role == "recurrent")].shape[1]
    hi, lo = split(mmgy(by_role["recurrent"], hk))
    whole = {"conv": taps(by_role["conv"]), "recurrent": hi + lo}
    inst = next(t for t in before.templates if t.function == "block_linear").instances[0].name
    want = interp.run(plain, "block_linear", {q.value: whole.get(q.role, by_role.get(q.role)) for q in p.args},
                      weights, instance=inst)
    halves = {"conv": whole["conv"], "recurrent": hi, "recurrent_lo": lo}
    got = interp.run(two, "block_linear", {q.value: halves.get(q.role, by_role.get(q.role)) for q in g.args},
                     weights, instance=inst)
    a = want[next(q.value for q in p.results if q.role == "recurrent_out")]
    b = sum(got[next(q.value for q in g.results if q.role == role)] for role in ("recurrent_out", "recurrent_lo_out"))
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-5 * float(np.abs(a).max()))
    halves["recurrent_lo"] = np.zeros_like(lo)
    whole["recurrent"] = hi
    want = interp.run(plain, "block_linear", {q.value: whole.get(q.role, by_role.get(q.role)) for q in p.args},
                      weights, instance=inst)
    got = interp.run(two, "block_linear", {q.value: halves.get(q.role, by_role.get(q.role)) for q in g.args},
                     weights, instance=inst)
    rows = next(q.value for q in p.results if q.role == "recurrent_rows")
    assert np.array_equal(got[next(q.value for q in g.results if q.role == "recurrent_rows")], want[rows])


@pytest.mark.parametrize("entry, positions", [("decode", False), ("prefill", False), ("verify", True)])
def test_both_halves_keep_the_neural_engines_rules(traced, entry, positions):
    """EXP-0012, for hi and lo alike: each written state has a consumer besides its write, and every read of an old
    state is an ancestor of the written value (a TwoSum that wrote s back broke the second, EXP-0065)."""
    f = linear_attention.run(lowered(traced[entry][0]), positions=positions, decay="two_part").function("block_linear")
    producer = {r: op for op in f.ops for r in op.results}
    readers = {}
    for op in f.ops:
        for o in op.operands:
            readers[o] = readers.get(o, 0) + 1

    def ancestors(v):
        seen, stack = set(), [v]
        while stack:
            op = producer.get(stack.pop())
            if op is not None and op.id not in seen:
                seen.add(op.id)
                stack.extend(op.operands)
        return seen
    halves = [p for p in f.args if p.state is not None and p.state.startswith("recurrent")]
    assert sorted(p.role for p in halves) == ["recurrent", "recurrent_lo"]
    for arg in (p for p in f.args if p.state is not None):
        written = next(p.value for p in f.results if p.state == arg.state)
        assert readers.get(written, 0) >= 1, f"{arg.state}: the written value feeds only its write"
        before_write = ancestors(written)
        assert all(op.id in before_write for op in f.ops if arg.value in op.operands), arg.state


def test_each_low_half_is_declared_as_its_high_halfs_copy(traced):
    """Every block's recurrent[i] gains recurrent_lo[i], its kind, shape, dtype, capacity, update and scale; prefill's
    and decode's declarations agree, so the entry points share both buffers; the module records the decay, and plain
    decay declares no low half and records none."""
    decode = linear_attention.run(lowered(traced["decode"][0]), decay="two_part")
    prefill = linear_attention.run(lowered(traced["prefill"][0]), decay="two_part")
    states = {s.name: s for s in decode.states}
    highs = [n for n in states if n.startswith("recurrent[")]
    assert highs and sorted(n for n in states if n.startswith("recurrent_lo[")) == \
        sorted(n.replace("[", "_lo[") for n in highs)
    for n in highs:
        lo = states[n.replace("[", "_lo[")]
        assert (lo.kind, lo.shape, lo.dtype, lo.capacity, lo.update, lo.scale) == \
            (states[n].kind, states[n].shape, states[n].dtype, states[n].capacity, states[n].update, states[n].scale)
    stage.shared_states({"decode": decode, "prefill": prefill})
    assert {s.name: s.shape for s in prefill.states} == {s.name: s.shape for s in decode.states}
    assert decode.metadata["lowering"]["decay"] == "two_part"
    plain = linear_attention.run(lowered(traced["decode"][0]))
    assert not any("_lo[" in s.name for s in plain.states) and "lowering" not in plain.metadata


def test_an_unknown_decay_is_refused(traced):
    with pytest.raises(ValueError, match="no decay 'scaled'"):
        linear_attention.run(lowered(traced["decode"][0]), decay="scaled")


def slow_steps(traced, decay, n):
    """The decode block's recurrence alone through P8b with `decay`, at the device's precision, run n steps under the
    declared rounding (every value fp16, subnormals flushed, the matrix unit's grid) from a zero state, beside the
    float32 interpreter's reference on the same inputs: (the state's relative error, the last 32 outputs' largest
    relative error). The decays are slow, 1 − g from 1e-5 to 2e-3 by head (A_log so that exp(A_log)·softplus(0) is
    that), most below fp16's 2.4e-4 at 1; the keys unit vectors, the values P4's v-scale (256) times N(0, 1)."""
    sub = recurrence_alone(lowered(traced["decode"][0]))
    after = linear_attention.run(sub, decay=decay)
    g = after.function("recurrence")
    device = precision.device(g)
    fp16 = ir.Module(after.stage, after.metadata, [device], after.weights, after.states, [])
    gv = g.value_map()
    _, _, hk, dk = gv[g.args[0].value].shape
    hv, dv = gv[g.args[2].value].shape[2:]
    rates = np.geomspace(1e-5, 2e-3, hv)
    weights = {w: (np.log(rates / np.log(2.0)).reshape(np.shape(x)) if w.endswith("A_log") else np.zeros(np.shape(x)))
               .astype(np.float32) for w, x in P5.bind(sub, traced["store"]).items()}
    rng = np.random.default_rng(11)
    state_ref = np.zeros(sub.function("recurrence").value_map()[sub.function("recurrence").args[5].value].shape,
                         np.float32)
    dv_ = device.value_map()
    held = {p.value: np.zeros(dv_[p.value].shape, np.float32) for p in device.args if p.state is not None}
    worst = 0.0
    for t in range(n):
        q = rng.standard_normal((1, 1, hk, dk))
        k = rng.standard_normal((1, 1, hk, dk))
        inputs = {"q": (q / np.linalg.norm(q, axis=-1, keepdims=True) / np.sqrt(dk)).astype(np.float32),
                  "k": (k / np.linalg.norm(k, axis=-1, keepdims=True)).astype(np.float32),
                  "v": (256.0 * rng.standard_normal((1, 1, hv, dv))).astype(np.float32),
                  "a": np.zeros((1, 1, hv), np.float32), "b": rng.standard_normal((1, 1, hv)).astype(np.float32)}
        inputs = {r: interp.declared(x, "fp16") for r, x in inputs.items()}
        ref = interp.run(sub, "recurrence", {**{p.value: inputs[p.role] for p in sub.function("recurrence").args
                                                if p.role in inputs},
                                             sub.function("recurrence").args[5].value: state_ref}, weights)
        f = sub.function("recurrence")
        y_ref, state_ref = ref[f.results[0].value], ref[f.results[1].value]
        got = interp.run(fp16, "recurrence", {**{p.value: inputs[p.role] for p in device.args if p.role in inputs},
                                              **held}, weights, rounding="declared")
        for p in device.args:
            if p.state is not None:
                held[p.value] = got[next(q.value for q in device.results if q.state == p.state)]
        if t >= n - 32:
            y = got[device.results[0].value]
            worst = max(worst, float(np.abs(y - y_ref).max() / np.abs(y_ref).max()))
    total = sum(held[p.value] for p in device.args if p.state is not None)
    return float(np.linalg.norm(from_mmgy(total, hv, dv) - state_ref) / np.linalg.norm(state_ref)), worst


def test_slow_decay_survives_fp16_in_two_parts(traced):
    """Regression (EXP-0065): through 512 decode steps in fp16, plain decay leaves g = 1 for the slow heads and the
    state drifts from the reference; two parts keep it at least four times closer, within 2e-3."""
    plain, plain_out = slow_steps(traced, "plain", 512)
    two, two_out = slow_steps(traced, "two_part", 512)
    assert two < 2e-3 and two * 4 < plain, (two, plain)
    assert two_out < plain_out, (two_out, plain_out)
