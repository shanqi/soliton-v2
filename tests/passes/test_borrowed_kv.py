"""A component that reads KV caches another one holds and writes none (the tiny gemma4 drafter: four layers over the
caches of the text's blocks 4 and 5, a window of 12 of 32 positions, one row at the position of the caches' last),
through P7 and the whole pipeline, against the graph before and against MLX."""
from collections import Counter

import mlx.core as mx
import numpy as np
import pytest
from test_end_to_end import partitioned

from soliton import interp, ir
from soliton.lower import PIPELINE, attention, stage
from soliton.lower import weights as P5
from soliton.models.gemma4 import assistant
from soliton.models.gemma4.tests.configs import tiny

T, WINDOW, WIDTH = 32, 12, 256
VARIANTS, ENTRIES = ["/gemma4", "/gemma4-bf16"], ["extend", "draft"]


def before_attention(module):
    for pid, run in PIPELINE:
        if run is attention.run:
            return module
        module = P5.run(module, "fp16") if pid == "P5" else run(module)


def columns(x):
    """Standard per-head rows (1, heads, T, hd) as the host's (1, heads·hd, 1, T) columns."""
    _, heads, t, hd = x.shape
    return np.transpose(x, (0, 1, 3, 2)).reshape(1, heads * hd, 1, t)


def inputs(position, seed=0):
    """A call's rows and caches by role, in the traced layouts; the caches hold junk past `position`."""
    rng = np.random.default_rng(seed + position)
    given = {role: (rng.standard_normal((1, 1, WIDTH)) * 0.5).astype(np.float32) for role in ("embeddings", "hidden")}
    for kind, d in (("sliding", 64), ("full", 128)):
        for r in "kv":
            x = (rng.standard_normal((1, 1, T, d)) * 0.5).astype(np.float32)
            x[:, :, position + 1:] = 100.0
            given[f"kv_{r}_{kind}"] = x
    key = np.arange(T)
    for role, window in (("sliding_mask", WINDOW), ("mask", T)):
        given[role] = np.where((key <= position) & (key > position - window), 0.0, -np.inf).astype(
            np.float32)[None, None, None]
    return {**given, "position": np.array(position, np.int32)}


def bc1s(role, x):
    return columns(x) if role.startswith("kv_") else x if role == "position" else np.transpose(x, (0, 2, 1))[:, :, None]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("position", [0, 5, 10, 11, 12, 31])
def test_the_drafter_attends_as_traced(traced, variant, entry, position):
    """P7 against the graph before it: the last positions up to the row's own, those the target has written."""
    before = before_attention(traced[f"drafter.{entry}{variant}"][0])
    after = attention.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights, given = P5.bind(before, traced["drafted" + variant]), inputs(position)
    (f,), (g,) = before.functions, after.functions
    values, name = f.value_map(), before.templates[0].instances[0].name

    def laid_out(p):
        x = given[p.role]
        return x if values[p.value].shape == x.shape else bc1s(p.role, x)
    a = interp.run(before, f.name, {p.value: laid_out(p) for p in f.args}, weights, instance=name)
    theirs = {p.value: columns(given[p.role]) if p.role.startswith("kv_") else laid_out(p) for p in g.args}
    b = interp.run(after, g.name, theirs, weights, instance=name)
    assert not {"mask", "sliding_mask"} & {p.role for p in g.args}
    for p, q in zip(f.results, g.results, strict=True):
        x, y = a[p.value], b[q.value]
        np.testing.assert_allclose(y, x, rtol=0, atol=2e-5 * float(np.abs(x).max()), err_msg=p.role)


@pytest.mark.parametrize("variant, mode, rounding, budget", [
    ("/gemma4", "exact", None, 1e-5), ("/gemma4", "fp16", None, 2e-3),
    *((variant, mode, "declared", 2e-2) for variant in VARIANTS for mode in ("exact", "fp16"))])
@pytest.mark.parametrize("entry", ENTRIES)
def test_the_lowered_drafter_computes_what_mlx_does(traced, variant, entry, mode, rounding, budget):
    """The whole pipeline (`declared`: with the device's precision) against mlx-lm's layers on the CPU stream in
    float32, relative to the largest value."""
    low = (stage.lower_module if rounding else partitioned)(traced[f"drafter.{entry}{variant}"][0], mode)
    store, model = traced["drafted" + variant], traced["drafter" + variant]
    weights = store.bind(low) if mode == "exact" else P5.bind(low, store)
    f, kept = low.functions[0], model.assistant.parameters()
    norm, dtype = model.language_model.model.norm, model.language_model.model.norm.weight.dtype
    try:
        with mx.stream(mx.cpu):
            model.assistant.set_dtype(mx.float32)
            norm.set_dtype(mx.float32)
            for position in (3, 11, 20):
                given = inputs(position, seed=1)
                x = {k: mx.array(v) for k, v in given.items()}
                kv = {f"{k}_attention": (x[f"kv_k_{k}"], x[f"kv_v_{k}"]) for k in ("sliding", "full")}
                want = model.assistant(x["embeddings"] * model.language_model.model.embed_scale,
                                       norm(x["hidden"]) if entry == "extend" else x["hidden"], kv,
                                       {"sliding_attention": x["sliding_mask"], "full_attention": x["mask"]},
                                       x["position"])
                got = interp.run(low, f.name, {p.value: bc1s(p.role, given[p.role]) for p in f.args}, weights,
                                 rounding=rounding)
                for p, w in zip(f.results, want, strict=True):
                    a, b = got[p.value].reshape(-1), np.array(w).reshape(-1)
                    assert np.abs(a - b).max() <= budget * np.abs(b).max(), (position, p.role)
    finally:
        model.assistant.update(kept)
        norm.set_dtype(dtype)


def test_what_the_host_makes_for_it(traced):
    """The window of a sliding cache, the tables and the masks, each once for the layers that share them; the columns
    the owner wrote last are read, and nothing is written."""
    low = stage.lower_module(traced["drafter.draft/gemma4"][0], "fp16")
    program = low.functions[0]
    assert Counter(op.kind for op in program.ops) == {"host.kv_window": 2, "host.rope_tables": 2, "host.make_mask": 2,
                                                      "host.predict": 1}
    masks = [op.attrs for op in program.ops if op.kind == "host.make_mask"]
    assert sorted((a["capacity"], a.get("window"), a["pattern"], a["chunk"]) for a in masks) == [
        (12, 12, "state_blend", 1), (32, None, "state_blend", 1)]
    assert {op.attrs["pattern"] for op in program.ops if op.kind == "host.kv_window"} == {"state_blend"}
    assert {s.owner for s in low.states} == {"text"} and not [p for p in program.results if p.state]
    assert [p.role for p in program.results] == ["hidden_out", "cluster_scores_0", "cluster_rows_0"]
    assert assistant.lenders(tiny()) == {"sliding_attention": 4, "full_attention": 5}
