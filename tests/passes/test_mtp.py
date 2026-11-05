"""The mtp drafter on the tiny model end to end (ADR-045, step 2.8's conformance): a prompt's chunk, a verify call's
accepted rows and draft steps through the lowered step programs, their KV state carried from call to call, and the
bare head over their rows, against MLX: the head (mtp.py, mlx-vlm's math) on the CPU stream in float32 with mlx-lm's
KV cache, over the main model's rows through its final norm (prefill, extend) or the head's own rows (draft), then the
main model's LM head. Nothing runs on the Neural Engine here."""
import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache
from test_end_to_end import partitioned, rows

from soliton import interp
from soliton.lower import stage
from soliton.lower import weights as P5

PROMPT, CHUNK = 13, 16          # real rows of the prefill chunk, at position 0
DRAFTS = 2                      # draft steps after the extend call
NORM = "language_model.model.norm.weight"


def final_norm(D, seed=11):
    """A weight for the main model's final norm in [0.5, 1.5): the tiny checkpoint's is all ones, where the norm
    before the head's own input norm changes nothing (an RMSNorm of unit weight is idempotent), and a draft step that
    applied it, or an extend that did not, would go unseen."""
    return (0.5 + np.random.default_rng(seed).random(D)).astype(np.float32)


def mlx_calls(drafter, calls, norm_weight):
    """[(hidden_out rows, logits)] of MLX's head for each (entry, embeddings, hidden, real rows) call in order, its KV
    cache carried, the main model's final norm with `norm_weight`."""
    cache, out = KVCache(), []
    head = drafter.language_model.lm_head
    norm = drafter.language_model.model.norm
    saved, norm.weight = norm.weight, mx.array(norm_weight)
    try:
        return _mlx_calls(drafter, calls, cache, head, norm, out)
    finally:
        norm.weight = saved


def _mlx_calls(drafter, calls, cache, head, norm, out):
    with mx.stream(mx.cpu):
        for entry, e, h, n in calls:
            e, h = mx.array(e[:, :n]), mx.array(h[:, :n])
            y = drafter.mtp(e, h if entry == "draft" else norm(h), cache=cache)
            out.append((np.array(y), np.array(head(y))))
    return out


def lowered_calls(traced, suffix, mode, rounding, calls, norm_weight):
    """The same calls through the lowered programs (`declared`: with the device's precision), each followed by the
    bare head at its rows; [(hidden_out rows, logits)] of the real rows."""
    lower = stage.lower_module if rounding == "declared" else partitioned
    store = traced["store" + suffix]
    modules = {e: lower(traced[f"mtp.{e}" + suffix][0], mode) for e in ("prefill", "extend", "draft")}
    heads = {S: stage.lower_module(traced[f"mtp.{name}" + suffix][0], "exact" if mode == "exact" else mode)
             if rounding == "declared" else partitioned(traced[f"mtp.{name}" + suffix][0], mode)
             for S, name in ((1, "head"), (8, "head_s8"))}
    stage.shared_states(modules)
    weights = {}
    for m in (*modules.values(), *heads.values()):
        weights.update(store.bind(m) if mode == "exact" else P5.bind(m, store))
    weights[NORM] = norm_weight
    states = {s.name: np.zeros(s.shape, np.float32) for s in modules["prefill"].states}
    position, out = 0, []
    for entry, e, h, n in calls:
        m = modules[entry]
        f = m.functions[0]
        fixed = {"hidden": rows(h), "embeddings": rows(e), "position": np.array(position, np.int32),
                 "lengths": np.array([n], np.int32)}
        got = interp.run(m, f.name, {p.value: fixed[p.role] if p.role in fixed else states[p.state] for p in f.args},
                         weights, rounding=rounding)
        states = {p.state: got[p.value] for p in f.results if p.state is not None}
        y = got[next(p.value for p in f.results if p.role == "hidden_out")]
        logits = None
        if entry != "prefill":
            head = heads[h.shape[1]]
            g = head.functions[0]
            logits = interp.run(head, g.name, {g.args[0].value: y}, weights, rounding=rounding)[g.results[0].value]
        out.append((np.transpose(y[:, :, 0, :], (0, 2, 1))[:, :n], None if logits is None else logits[:n]))
        position += n
    return out


def calls_for(D, live, seed=3):
    """A prefill chunk of PROMPT real rows, an extend call with `live` of its 8 rows real, then DRAFTS draft steps:
    (entry, embeddings, hidden, real rows), each (1, S, D)."""
    rng = np.random.default_rng(seed)

    def rand(S):
        return (rng.standard_normal((1, S, D)) * 0.5).astype(np.float32)
    return [("prefill", rand(CHUNK), rand(CHUNK), PROMPT), ("extend", rand(8), rand(8), live),
            *(("draft", rand(1), rand(1), 1) for _ in range(DRAFTS))]


def relative(a, b):
    return float(np.abs(np.asarray(a, np.float64) - b).max() / np.abs(np.asarray(b, np.float64)).max())


@pytest.mark.parametrize("mode, rounding, budget", [("exact", None, 1e-5), ("fp16", None, 2e-3),
                                                    ("exact", "declared", 2e-2)])
@pytest.mark.parametrize("live", [1, 5, 8])
def test_the_lowered_drafter_computes_what_mlx_does(traced, live, mode, rounding, budget):
    """Each call's real rows and the logits of extend's and the drafts' rows, relative to the largest value: in `exact`
    mode with the checkpoint's own weights within 1e-5 (the passes reorder sums only), in fp16 mode within P5's budget
    for its fp16 weights (2e-3), with every value rounded to its declared dtype within the fp16 budget (2e-2)."""
    drafter = traced["drafter"]
    D = drafter.mtp.norm.weight.shape[0]
    calls, norm_weight = calls_for(D, live), final_norm(D)
    with mx.stream(mx.cpu):
        drafter.set_dtype(mx.float32)
    for i, ((want_h, want_l), (got_h, got_l)) in enumerate(zip(mlx_calls(drafter, calls, norm_weight),
                                                               lowered_calls(traced, "", mode, rounding, calls,
                                                                             norm_weight), strict=True)):
        assert got_h.shape == want_h.shape, i
        assert relative(got_h, want_h[0]) <= budget, (i, relative(got_h, want_h[0]))
        if got_l is not None:
            assert relative(got_l, want_l[0]) <= budget, (i, relative(got_l, want_l[0]))
            assert (got_l.argmax(-1) == want_l[0].argmax(-1)).all() or rounding, i


def test_a_draft_step_reads_its_own_rows_without_the_main_models_final_norm(traced):
    """The draft module reads the main model's final norm in no op, prefill and extend read it once, on the hidden
    rows; the head modules read the LM head alone."""
    def paths(key):
        return sorted(w.path for w in traced[key][0].weights if w.path.startswith("language_model."))
    assert paths("mtp.draft") == []
    assert paths("mtp.prefill") == paths("mtp.extend") == ["language_model.model.norm.weight"]
    assert paths("mtp.head") == paths("mtp.head_s8") == ["language_model.lm_head.weight"]
