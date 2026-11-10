"""The verify entry point on the tiny model (ADR-042, step 2.7): S = 8 rows, the last accepted token and up to seven
drafts, a host row mask for 1 to 8 live rows. After a prefill, a verify call through the lowered step program equals
the traced blocks run with mlx-lm's states, and so does the decode step after it; a verify call equals as many decode
steps; the `states` variant returns each row's DeltaNet states, which are those a verify call with that many live rows
leaves, and is otherwise the plain call; the head at verify's eight rows is the head at one, row by row; and every
function the variants call runs on Core ML's CPU as the interpreter does. Nothing runs on the Neural Engine here."""
import numpy as np
import pytest
from conftest import VERIFY
from test_end_to_end import partitioned, rows, run_program, run_traced
from test_p11_device import runs_in_fp16_as_declared
from test_p11_emit import runs_as_the_interpreter_does

from soliton import interp, ir
from soliton.lower import PIPELINE, linear_attention, partition, stage
from soliton.lower import weights as P5

PROMPT = 13                                       # real rows of the 16-row prefill chunk, at position 0
MODES = [("exact", None, 1e-5), ("fp16", None, 2e-3), ("exact", "declared", 2e-2), ("fp16", "declared", 2e-2)]
_LOWERED = {}


def lowered(traced, entry, mode, rounding, variant=None):
    """The traced module through the lower stage (`declared`: with the device's precision) or up to the partition, once
    per test session."""
    key = (entry, mode, rounding, variant)
    if key not in _LOWERED:
        module = traced[entry][0]
        _LOWERED[key] = stage.lower_module(module, mode, variant=variant) if rounding == "declared" else \
            partitioned_variant(module, mode, variant)
    return _LOWERED[key]


def partitioned_variant(module, mode, variant):
    """As test_end_to_end's `partitioned`, for the `states` variant too (P8b with `positions`)."""
    if variant is None:
        return partitioned(module, mode)
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else linear_attention.run(module, positions=True) \
            if run is linear_attention.run else run(module)
    module = partition.run(module)
    return ir.Module(module.stage, {**module.metadata, "lowering": {"variant": variant}}, module.functions,
                     module.weights, module.states, module.templates)


def split(variant):
    """The traced checkpoint of a variant and whether its decays are slow: "/gdn/slow" → ("/gdn", True)."""
    return variant.removesuffix("/slow"), variant.endswith("/slow")


def slowed(weights):
    """The weights with every DeltaNet's exp(A_log) between 1e-4 and 1e-2 per head, as P8b's "/slow" tests take them:
    the tiny model's own decays are fast (g about 0.02 and below), so that the old state hardly carries past a few rows;
    these carry it through all eight, as the 27B's slow heads do."""
    out = {w: np.log(np.geomspace(1e-4, 1e-2, np.size(x))).reshape(np.shape(x)).astype(np.float32)
           if w.endswith("A_log") else x for w, x in weights.items()}
    assert any(w.endswith("A_log") for w in out)
    return out


def weights_of(traced, variant, mode, *modules):
    base, slow = split(variant)
    store = traced["store" + base]
    out = {}
    for m in modules:
        out.update(store.bind(m) if mode == "exact" else P5.bind(m, store))
    return slowed(out) if slow else out


BF16_ULP = 2.0 ** -7     # bfloat16's spacing relative to a value, at most: 8 significant bits, just above a power of 2


def budget_for(variant, rounding, budget):
    """A float32 budget of two computations that sum in their own orders (verify's chunk against the traced blocks or
    decode's recurrence), for the bfloat16 checkpoint one bfloat16 ulp of the largest value: a value mlx-lm holds in
    bfloat16 (the KV caches, the hidden rows) may round the other way, by one ulp, at most 2^-7 of its magnitude
    (measured 1.2e-3 of the largest key)."""
    return max(budget, BF16_ULP) if "bf16" in variant and rounding is None else budget


def program_out(module, weights, hidden, position, n, states, rounding):
    """The step program's results by role (states by name) and its next states."""
    f = module.functions[0]
    fixed = {"hidden": hidden, "position": np.array(position, np.int32), "lengths": np.array([n], np.int32)}
    out = interp.run(module, f.name, {p.value: fixed[p.role] if p.role in fixed else states[p.state]
                                      for p in f.args}, weights, rounding=rounding)
    return {p.state or p.role: out[p.value] for p in f.results}, \
        {p.state: out[p.value] for p in f.results if p.state is not None}


def relative(a, b):
    return float(np.abs(np.asarray(a, np.float64) - b).max() / max(np.abs(np.asarray(b, np.float64)).max(), 1e-30))


def inputs(traced, variant, seed=7):
    """A prefill chunk, verify's eight rows and a decode step after them, as (1, S, D) rows."""
    prefill = traced["prefill" + split(variant)[0]][0]
    f = prefill.function("block_linear")
    D = f.value_map()[f.args[0].value].shape[2]
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((1, S, D)) * 0.5).astype(np.float32) for S in (16, VERIFY, 1)]


def entries(traced, variant, mode, rounding, *names, states=False):
    """The lowered modules of the variant's checkpoint, by entry point name."""
    base = split(variant)[0]
    return [lowered(traced, n + base, mode, rounding, "states" if states and n == "verify" else None) for n in names]


def after_prefill(traced, variant, mode, rounding, chunk):
    """The lowered prefill program's states after the chunk's real rows."""
    (lp,) = entries(traced, variant, mode, rounding, "prefill")
    states = {s.name: np.zeros(s.shape, np.float32) for s in lp.states}
    return run_program(lp, weights_of(traced, variant, mode, lp), rows(chunk), 0, PROMPT, states, rounding)[1]


LIVE = range(1, VERIFY + 1)
CHECKPOINTS = ["", "/gdn", "/deep", "/slow", "/gdn/slow", "/hd256", "/bf16", "/ratio2", "/ratio2/slow"]


@pytest.mark.parametrize("mode, rounding, budget", MODES)
@pytest.mark.parametrize("variant", CHECKPOINTS)
@pytest.mark.parametrize("live", LIVE)
def test_a_verify_call_after_a_prefill_matches_the_traced_blocks(traced, variant, live, mode, rounding, budget):
    """Its live rows against the traced modules run block by block, relative to the largest value, within the budgets
    of the prefill-then-decode test (test_end_to_end; in bfloat16 as budget_for says); and the decode step after it is
    the decode step after its rows taken by decode steps: within 1e-5 before the device's precision (5e-4 in bfloat16),
    within fp16's budget with it, as the two round differently. (That decode step's own error is decode's: with fp16
    weights the deep model's after three rows is 2.1e-3 either way, past the 2e-3 a single call's weights take.)"""
    chunk, rows8, step = inputs(traced, variant)
    base, slow = split(variant)
    store = traced["store" + base]
    prefill, verify = (traced[e + base][0] for e in ("prefill", "verify"))

    def bound(module):
        return slowed(store.bind(module)) if slow else store.bind(module)
    reference = {s.name: np.zeros(s.shape, np.float32) for s in prefill.states}
    _, reference = run_traced(prefill, bound(prefill), chunk, 0, PROMPT, reference)
    want, _ = run_traced(verify, bound(verify), rows8, PROMPT, live, reference)
    lv, ld, lp = entries(traced, variant, mode, rounding, "verify", "decode", "prefill")
    stage.shared_states({"verify": lv, "decode": ld, "prefill": lp})
    weights = weights_of(traced, variant, mode, lv, ld)
    start = after_prefill(traced, variant, mode, rounding, chunk)
    got, states = run_program(lv, weights, rows(rows8), PROMPT, live, dict(start), rounding)
    assert relative(got[..., :live], rows(want)[..., :live]) <= budget_for(variant, rounding, budget)
    after_verify, _ = run_program(ld, weights, rows(step), PROMPT + live, 1, states, rounding)
    states = dict(start)
    for i in range(live):
        _, states = run_program(ld, weights, rows(rows8[:, i:i + 1]), PROMPT + i, 1, states, rounding)
    after_decodes, _ = run_program(ld, weights, rows(step), PROMPT + live, 1, states, rounding)
    assert relative(after_verify, after_decodes) <= (2e-2 if rounding == "declared" else
                                                     budget_for(variant, rounding, 1e-5))


@pytest.mark.parametrize("mode, rounding, budget", [("exact", None, 1e-5), ("exact", "declared", 2e-2)])
@pytest.mark.parametrize("variant", CHECKPOINTS)
@pytest.mark.parametrize("live", LIVE)
def test_a_verify_call_is_as_many_decode_steps(traced, variant, live, mode, rounding, budget):
    """From one prefill's states: the rows' hidden results and every state after them (KV columns included), verify's
    chunk form against the decode recurrence, relative to each value's largest (in bfloat16 as budget_for says)."""
    chunk, rows8, _ = inputs(traced, variant)
    lv, ld = entries(traced, variant, mode, rounding, "verify", "decode")
    weights = weights_of(traced, variant, mode, lv, ld)
    start = after_prefill(traced, variant, mode, rounding, chunk)
    got, by_verify = run_program(lv, weights, rows(rows8), PROMPT, live, dict(start), rounding)
    states = dict(start)
    budget = budget_for(variant, rounding, budget)
    for i in range(live):
        want, states = run_program(ld, weights, rows(rows8[:, i:i + 1]), PROMPT + i, 1, states, rounding)
        assert relative(got[..., i:i + 1], want) <= budget, f"row {i}"
    for name, value in by_verify.items():
        assert relative(value, states[name]) <= budget, name


def realized_window(conv_rows, t, taps):
    """Row t's conv window from the `states` variant's rows (1, C, 1, K − 1 + S): the K rows from t, as the realized
    state (1, K, 1, C)."""
    return np.transpose(conv_rows[:, :, :, t:t + taps], (0, 3, 2, 1))


@pytest.mark.parametrize("mode, rounding, budget", [("exact", None, 1e-6), ("fp16", None, 1e-6),
                                                    ("exact", "declared", 2e-2)])
@pytest.mark.parametrize("variant", CHECKPOINTS)
@pytest.mark.parametrize("live", LIVE)
def test_the_states_variant_returns_each_rows_states(traced, variant, live, mode, rounding, budget):
    """Row t's states (t < live) are those a plain verify call over t + 1 live rows leaves; a padded row's recurrent
    state is the last live row's, bit for bit (its window, which would hold padded inputs, is read at the last live
    row); and the variant's every other result is the plain call's. Before the device's precision within 1e-6 of each
    value's largest, the bfloat16 checkpoint too (both sides are lowered modules over the same sums: the variant writes
    its recurrent state from the row states); with it, within fp16's budget. "/slow" carries the old state through
    every row."""
    chunk, rows8, _ = inputs(traced, variant)
    plain, each = entries(traced, variant, mode, rounding, "verify"), entries(traced, variant, mode, rounding, "verify",
                                                                            states=True)
    plain, each = plain[0], each[0]
    assert each.metadata["lowering"] == {"variant": "states"} and each.entry_name == "verify_states_t32"
    weights = weights_of(traced, variant, mode, plain, each)
    start = after_prefill(traced, variant, mode, rounding, chunk)
    results, _ = program_out(each, weights, rows(rows8), PROMPT, live, dict(start), rounding)
    whole, _ = program_out(plain, weights, rows(rows8), PROMPT, live, dict(start), rounding)
    for name, value in whole.items():
        assert relative(results[name], value) <= budget, name
    layers = sorted(int(n.rsplit("_", 1)[1]) for n in results if n.startswith("recurrent_rows_"))
    assert layers and all(f"conv_rows_{L}" in results for L in layers)
    taps = start[f"conv[{layers[0]}]"].shape[1]
    for t in range(VERIFY):
        shorter, _ = program_out(plain, weights, rows(rows8), PROMPT, min(t, live - 1) + 1, dict(start), rounding)
        for L in layers:
            recurrent, conv = results[f"recurrent_rows_{L}"], results[f"conv_rows_{L}"]
            width = recurrent.shape[-1] // VERIFY
            got_r, got_c = recurrent[..., t * width:(t + 1) * width], realized_window(conv, min(t, live - 1), taps)
            assert relative(got_r, shorter[f"recurrent[{L}]"]) <= budget, (L, t)
            assert relative(got_c, shorter[f"conv[{L}]"]) <= budget, (L, t)
            if t >= live:
                last = recurrent[..., (live - 1) * width:live * width]
                np.testing.assert_array_equal(got_r, last, err_msg=f"layer {L}, padded row {t}")


def test_each_rows_result_is_its_blocks(traced):
    """In the deep model's two segments the program names a segment's j-th DeltaNet block's rows by that block, layer
    4s + j for segment s (the schedule [linear × 3, full]), whatever their outputs' numbers inside the segment."""
    module = lowered(traced, "verify/deep", "exact", "declared", "states")
    program = module.functions[0]
    named = {p.value: p.role for p in program.results}
    calls = [op for op in program.ops if op.kind == "host.predict"]
    assert len(calls) == 2
    for op in calls:
        s = int(op.attrs["instance"].removeprefix("segment"))
        segment = module.function(op.attrs["function"])
        for kind in ("conv_rows", "recurrent_rows"):
            outs = [r for r, q in zip(op.results, segment.results, strict=True) if q.role == kind]
            assert [named[r] for r in outs] == [f"{kind}_{4 * s + j}" for j in range(3)]


def test_the_variant_is_a_verify_modules_alone(traced):
    with pytest.raises(ValueError, match="variant is a verify module's, not prefill's"):
        stage.lower_module(traced["prefill"][0], "exact", variant="states")
    with pytest.raises(ValueError, match="no variant 'rows': a verify module's variant is `states`"):
        stage.lower_module(traced["verify"][0], "exact", variant="rows")


@pytest.mark.parametrize("mode", ["exact", "fp16"])
@pytest.mark.parametrize("variant", ["", "/bf16"])
def test_the_head_at_verifys_rows_is_the_head_at_one_row_by_row(traced, variant, mode):
    """Both in two vocabulary shards, merged by the program; within 1e-5 of the largest logit, the two programs' matmuls
    summing in their own order."""
    one = stage.lower_module(traced["head" + variant][0], mode, head_shards=2)
    eight = stage.lower_module(traced["head_s8" + variant][0], mode, head_shards=2)
    assert (one.entry_name, eight.entry_name) == ("head", "head_s8")
    weights = weights_of(traced, variant, mode, one, eight) if mode == "exact" else \
        {**P5.bind(one, traced["store" + variant]), **P5.bind(eight, traced["store" + variant])}
    f8, f1 = eight.functions[0], one.functions[0]
    D = f8.value_map()[f8.args[0].value].shape[1]
    hidden = (np.random.default_rng(3).standard_normal((1, D, 1, VERIFY)) * 0.5).astype(np.float32)
    logits = interp.run(eight, f8.name, {f8.args[0].value: hidden}, weights)[f8.results[0].value]
    assert logits.shape[0] == VERIFY
    for t in range(VERIFY):
        row = interp.run(one, f1.name, {f1.args[0].value: hidden[..., t:t + 1]}, weights)[f1.results[0].value]
        assert relative(logits[t:t + 1], row) <= 1e-5, t


@pytest.mark.parametrize("mode", ["fp16", "exact", "lut4-g32"])
@pytest.mark.parametrize("entry, variant", [("verify", None), ("verify", "states"), ("verify/gdn", "states"),
                                            ("head_s8", None)])
def test_each_called_function_runs_on_the_cpu_as_the_interpreter_does(traced, entry, variant, mode):
    """P11's float32 check (test_p11_emit) for verify's functions, the variant's and the head's at eight rows."""
    runs_as_the_interpreter_does(traced, entry, mode, variant=variant)


@pytest.mark.parametrize("mode", ["exact", "lut4-g32"])
@pytest.mark.parametrize("entry, variant", [("verify", None), ("verify", "states"), ("head_s8", None)])
def test_each_called_function_runs_on_the_cpu_in_fp16_as_the_declared_rounding_does(traced, entry, variant, mode):
    """P11's device build (test_p11_device), which the Neural Engine takes, for the same functions."""
    runs_in_fp16_as_declared(traced, entry, mode, variant=variant)
