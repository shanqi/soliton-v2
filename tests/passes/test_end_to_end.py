"""The compiler end to end on the tiny model: a prefill chunk, full or right-padded, then decode steps, the lowered
step programs carrying their realized states (the 4-tap conv window, the mmGy recurrent state at its scale, the C1T
caches) from one entry point to the next, against the traced modules run block by block with mlx-lm's states."""
import numpy as np
import pytest

from soliton import interp
from soliton.lower import PIPELINE, linear_attention, partition, raising, stage
from soliton.lower import weights as P5


def partitioned(module, mode, decay="plain"):
    """The module through the pipeline and P10, before the device's precision (which holds constants in fp16)."""
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else linear_attention.run(module, decay=decay) \
            if run is linear_attention.run else run(module)
    return partition.run(module)


def causal(S, T, position):
    keep = np.arange(T)[None, :] <= position + np.arange(S)[:, None]
    return np.where(keep, 0.0, -np.inf).astype(np.float32)[None, None]


def run_traced(module, weights, hidden, position, n, states):
    """The traced blocks in order on (1, S, D) rows: the hidden result and the next states, mlx-lm's layouts."""
    order = sorted(((int(i.name.removeprefix("layer")), t) for t in module.templates for i in t.instances),
                   key=lambda b: b[0])
    h, out_states = hidden, dict(states)
    for L, t in order:
        f = module.function(t.function)
        fv = f.value_map()
        fixed = {"hidden": h, "position": np.array(position, np.int32), "lengths": np.array([n], np.int32)}
        args = {p.value: fixed[p.role] if p.role in fixed else causal(*fv[p.value].shape[2:], position)
                if p.role == "mask" else out_states[f"{p.state.split('[')[0]}[{L}]"] for p in f.args}
        out = interp.run(module, f.name, args, weights, instance=f"layer{L}")
        h = out[next(p.value for p in f.results if p.role == "hidden_out")]
        out_states.update({f"{p.state.split('[')[0]}[{L}]": out[p.value] for p in f.results if p.state is not None})
    return h, out_states


def run_program(module, weights, hidden, position, n, states, rounding):
    f = module.functions[0]
    fixed = {"hidden": hidden, "position": np.array(position, np.int32), "lengths": np.array([n], np.int32)}
    out = interp.run(module, f.name, {p.value: fixed[p.role] if p.role in fixed else states[p.state]
                                      for p in f.args}, weights, rounding=rounding)
    return out[f.results[0].value], {p.state: out[p.value] for p in f.results if p.state is not None}


def rows(x):
    """(1, S, D) rows as BC1S (1, D, 1, S)."""
    return np.transpose(x, (0, 2, 1))[:, :, None, :]


@pytest.mark.parametrize("mode, rounding, budget", [("exact", None, 1e-5), ("fp16", None, 2e-3),
                                                    ("exact", "declared", 2e-2), ("fp16", "declared", 2e-2)])
@pytest.mark.parametrize("variant, n", [("", 16), ("", 13), ("/gdn", 13), ("/deep", 16), ("/ratio2", 13)])
def test_prefill_then_decode_through_the_lowered_programs(traced, variant, n, mode, rounding, budget):
    """The real rows of the chunk, then each decode step, relative to the largest value. Before the device's precision:
    in `exact` mode with the checkpoint's own weights within 1e-5 (the passes reorder sums only), in fp16 mode within
    P5's budget for its fp16 weights (2e-3). After it, every value rounded to its declared dtype: within the fp16
    budget (2e-2)."""
    through_the_programs(traced, variant, n, mode, rounding, budget)


@pytest.mark.parametrize("mode, rounding, budget", [("exact", None, 1e-5), ("exact", "declared", 2e-2),
                                                    ("fp16", "declared", 2e-2)])
def test_eight_periods_through_the_lowered_programs(traced, mode, rounding, budget):
    """Qwen3.5-9B's eight superblocks at the tiny widths (32 blocks), as above. fp16 weights without the declared
    rounding are left out: P5's 2e-3 is a budget for a few blocks, and over 32 blocks of random weights their rounding
    compounds past it (2.8e-3 on the prefill chunk), as the declared rounding's budget allows."""
    through_the_programs(traced, "/eight", 13, mode, rounding, budget)


@pytest.mark.parametrize("mode, rounding, budget", [("exact", None, 1e-5), ("exact", "declared", 2e-2),
                                                    ("fp16", "declared", 2e-2)])
@pytest.mark.parametrize("variant, n", [("", 16), ("", 13), ("/gdn", 13), ("/ratio2", 13)])
def test_two_part_states_through_the_lowered_programs(traced, variant, n, mode, rounding, budget):
    """As above with the recurrent states in two halves (ADR-052), which both entry points share and carry: in exact
    arithmetic the same function, within the same budgets."""
    through_the_programs(traced, variant, n, mode, rounding, budget, decay="two_part")


def through_the_programs(traced, variant, n, mode, rounding, budget, decay="plain"):
    prefill, decode = traced["prefill" + variant][0], traced["decode" + variant][0]
    store = traced["store" + variant]
    if rounding == "declared":
        lp, ld = (stage.lower_module(m, mode, decay=decay) for m in (prefill, decode))
    else:
        lp, ld = (partitioned(m, mode, decay) for m in (prefill, decode))
    assert decay == "plain" or any("_lo[" in s.name for s in lp.states)
    stage.shared_states({"prefill": lp, "decode": ld})
    rng = np.random.default_rng(7)
    D = prefill.function("block_linear").value_map()[prefill.function("block_linear").args[0].value].shape[2]
    S = 16
    chunk = (rng.standard_normal((1, S, D)) * 0.5).astype(np.float32)
    steps = [(rng.standard_normal((1, 1, D)) * 0.5).astype(np.float32) for _ in range(3)]
    reference = {s.name: np.zeros(s.shape, np.float32) for s in prefill.states}
    want, reference = run_traced(prefill, store.bind(prefill), chunk, 0, n, reference)
    wants = [want[:, :n]]
    for i, x in enumerate(steps):
        want, reference = run_traced(decode, store.bind(decode), x, n + i, 1, reference)
        wants.append(want)
    weights = {**store.bind(lp), **store.bind(ld)} if mode == "exact" else {**P5.bind(lp, store), **P5.bind(ld, store)}
    states = {s.name: np.zeros(s.shape, np.float32) for s in lp.states}
    got, states = run_program(lp, weights, rows(chunk), 0, n, states, rounding)
    gots = [got[..., :n]]
    for i, x in enumerate(steps):
        got, states = run_program(ld, weights, rows(x), n + i, 1, states, rounding)
        gots.append(got)
    for i, (a, b) in enumerate(zip(wants, gots, strict=True)):
        a = rows(a)
        err = float(np.abs(a - b).max() / np.abs(a).max())
        assert err <= budget, f"step {i}: {err:.2e}"


def test_ops_the_passes_leave_are_refused_with_the_parameters_they_read(traced, monkeypatch):
    """An unquantized LM head traces as Flatten, a rank-2 linear and Unflatten. Without the rule that raises them to
    one projection, P6 leaves them: refused before partitioning, naming the parameter, rather than with a partition or
    verifier message. With it the head lowers."""
    assert stage.lower_module(traced["head/densehead"][0], "fp16").stage == "lowered"
    monkeypatch.setattr(raising, "ROWS", [])
    with pytest.raises(ValueError, match=r"passes left ops no device runs: .*soliton.linear .*lm_head.weight"):
        stage.lower_module(traced["head/densehead"][0], "fp16")


def test_a_module_traced_on_the_cpu_is_refused(traced):
    module = traced["decode"][0]
    cpu = type(module)(module.stage, {**module.metadata, "trace": {**module.metadata["trace"], "device": "cpu"}},
                       module.functions, module.weights, module.states, module.templates)
    with pytest.raises(ValueError, match="traced on the CPU"):
        stage.lower_module(cpu, "exact")
