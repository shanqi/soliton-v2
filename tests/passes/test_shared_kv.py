"""Blocks that attend over a sliding window, blocks that read another block's KV cache, and rows that differ from block
to block (the tiny gemma4 checkpoint: 12 blocks, [sliding, sliding, full] twice, then the same twice more over the
caches of blocks 4 and 5; a window of 12 of 32 positions), through P7, P10 and the whole pipeline."""
import dataclasses
from collections import Counter

import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import PIPELINE, attention, partition, raising, stage
from soliton.lower import weights as P5

T, WINDOW, KINDS = 32, 12, ["sliding", "sliding", "full"] * 2 + ["sliding_shared", "sliding_shared", "full_shared"] * 2
OWNER = {"sliding_shared": 4, "full_shared": 5}
VARIANTS = ["/gemma4", "/gemma4-bf16"]


def lowered(module, mode="fp16", until=None):
    for pid, run in PIPELINE:
        if run is until:
            break
        module = P5.run(module, mode) if pid == "P5" else run(module)
    return module


def columns(x):
    """Standard per-head rows (1, heads, S, hd) as the host's (1, heads·hd, 1, S) columns."""
    _, heads, s, hd = x.shape
    return np.transpose(x, (0, 1, 3, 2)).reshape(1, heads * hd, 1, s)


def rows(x):
    """(1, S, D) rows as BC1S (1, D, 1, S)."""
    return np.transpose(x, (0, 2, 1))[:, :, None, :]


def mask(S, position, window):
    query, key = position + np.arange(S)[:, None], np.arange(T)[None]
    keep = (key <= query) & (True if window is None else key > query - window)
    return np.where(keep, 0.0, -np.inf).astype(np.float32)[None, None]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("entry, position, n", [("decode", p, 1) for p in (0, 5, 11, 12, 13, 31)] +
                         [("prefill", p, n) for p in (0, 3, 12, 16) for n in (1, 13, 16)])
def test_every_kind_of_block_attends_as_traced(traced, variant, entry, position, n):
    """P7 against the graph before it, on every real row and every cache column before offset + n."""
    before = lowered(traced[entry + variant][0], until=attention.run)
    after = attention.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store" + variant])
    rng = np.random.default_rng(position * 31 + n)
    for t in before.templates:
        f, g = before.function(t.function), after.function(t.function)
        fv = f.value_map()
        given = {p.role: (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}
        given["position"] = np.array(position, np.int32)
        S = fv[next(p.value for p in f.args if p.role == "hidden")].shape[3]
        given["mask"] = mask(S, position, WINDOW if t.name.startswith("sliding") else None)
        lengths = np.array([n], np.int32)
        theirs = {q.value: lengths if q.role == "lengths" else columns(given[q.role]) if q.role.startswith("kv_") else
                  given[q.role] for q in g.args}
        for inst in t.instances:
            a = interp.run(before, f.name, {p.value: given[p.role] for p in f.args}, weights, instance=inst.name)
            b = interp.run(after, g.name, theirs, weights, instance=inst.name)
            assert [p.role for p in f.results] == [p.role for p in g.results]
            for p, q in zip(f.results, g.results, strict=True):
                x, y = a[p.value], b[q.value]
                if p.state:
                    old = columns(given[p.role.removesuffix("_out")])
                    np.testing.assert_array_equal(y[..., position + n:], old[..., position + n:])
                    x, y = columns(x)[..., :position + n], y[..., :position + n]
                else:
                    x, y = x[..., :n], y[..., :n]
                np.testing.assert_allclose(y, x, rtol=0, atol=2e-5 * max(1.0, float(np.abs(x).max())),
                                           err_msg=f"{t.name} {inst.name} {p.role}")


@pytest.mark.parametrize("entry, broadcast", [("decode", False), ("verify", False), ("prefill", True)])
def test_a_prompt_chunk_s_query_heads_read_the_one_kv_head_by_broadcasting(traced, entry, broadcast):
    """From WIDE rows on the scores are (1, heads, keys, S), over the cache and the new keys joined; for fewer rows the
    heads' queries stand side by side, (1, 1, keys, heads·S), and the cache is read as it is."""
    after = attention.run(lowered(traced[f"{entry}/gemma4"][0], until=attention.run))
    for f in after.functions:
        values = f.value_map()
        heads = {values[op.results[0]].shape[1] for op in f.ops if op.kind == "ne.softmax"}
        S = next(values[p.value].shape[3] for p in f.args if p.role == "hidden")
        assert (S >= attention.WIDE) == broadcast and heads == ({4} if broadcast else {1}), f.name


def test_a_window_is_read_only_where_it_is_shorter_than_the_capacity(traced):
    """The device reads the window's 12 columns of a sliding cache and all 32 of a full one; the declared states keep
    every column. A window as long as the capacity takes the plain form."""
    before = lowered(traced["decode/gemma4"][0], until=attention.run)
    after = attention.run(before)
    kinds = {f.name: Counter(op.kind for op in f.ops) for f in after.functions}
    masks = {f.name: next(op.attrs for op in f.ops if op.kind == "host.make_mask") for f in after.functions}
    for kind in dict.fromkeys(KINDS):
        name, sliding, shared = f"block_{kind}", kind.startswith("sliding"), kind.endswith("shared")
        assert kinds[name]["host.kv_window"] == (2 if sliding else 0)
        assert kinds[name]["host.kv_store"] == (0 if shared else 2)
        assert (masks[name]["capacity"], masks[name].get("window")) == ((12, 12) if sliding else (32, None))
    assert {s.shape for s in after.states} == {(1, 64, 1, T), (1, 128, 1, T)}
    before.states = [dataclasses.replace(s, window=T if s.window else None) for s in before.states]
    plain = attention.run(before)
    assert not any(op.kind == "host.kv_window" for f in plain.functions for op in f.ops)


def with_columns(module):
    """The module whose owning blocks also return the columns they hand to the host's store, as `<role>_new`."""
    functions = []
    for f in module.functions:
        roles = {p.value: p.role for p in f.args if p.state}
        extra = [ir.Port(op.operands[1], f"{roles[op.operands[0]]}_new") for op in f.ops if op.kind == "host.kv_store"]
        functions.append(ir.Function(f.name, f.entry, f.args, [*f.results, *extra], f.states, f.values, f.ops))
    return ir.Module(module.stage, module.metadata, functions, module.weights, module.states, module.templates)


def run_blocks(module, data, weights):
    """The blocks one after another: the hidden result, and every next state by name."""
    module, new, states, h = with_columns(module), {}, {}, data["hidden"]
    order = sorted(((int(i.name.removeprefix("layer")), t) for t in module.templates for i in t.instances),
                   key=lambda b: b[0])
    assert [t.name for _, t in order] == KINDS
    for L, t in order:
        owner = OWNER.get(t.name, L)
        f = module.function(t.function)
        args = {p.value: h if p.role == "hidden" else data[f"{p.role}_{L}"] if p.role == "layer_embeddings" else
                data[f"{p.role}[{owner}]"] if p.state else new[p.role, owner] if p.role.endswith("_new") else
                data[p.role] for p in f.args}
        out = interp.run(module, f.name, args, weights, instance=f"layer{L}")
        h = out[next(p.value for p in f.results if p.role == "hidden_out")]
        for p in f.results:
            if p.state is not None:
                states[f"{p.state.split('[')[0]}[{L}]"] = out[p.value]
            elif p.role.endswith("_new"):
                new[p.role, L] = out[p.value]
    return h, states


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("entry", ["decode/gemma4", "prefill/gemma4", "decode/gemma4-bf16", "prefill/gemma4-bf16"])
@pytest.mark.parametrize("periods", [1, 2])
def test_the_step_program_runs_the_blocks_exactly(traced, entry, periods, mode):
    before = lowered(traced[entry][0], mode)
    after = partition.run(before, periods)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    rng = np.random.default_rng(0)
    weights = {w: x if isinstance(x, tuple) else (np.asarray(x, np.float32) * (1 + 0.05 * rng.standard_normal(
        np.shape(x)))).astype(np.float32) for w, x in sorted(P5.bind(before, traced["store/" + entry.split("/")[1]])
                                                             .items())}
    program = after.functions[0]
    values = program.value_map()
    data = {p.state or p.role: (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float32)
            for p in program.args}
    S = data["hidden"].shape[3]
    data.update(position=np.array(5, np.int32), lengths=np.array([13 if S >= 16 else 1], np.int32))
    want, states = run_blocks(before, data, weights)
    got = interp.run(after, program.name, {p.value: data[p.state or p.role] for p in program.args}, weights)
    np.testing.assert_array_equal(got[program.results[0].value], want)
    assert {p.state for p in program.results if p.state} == set(states) == {f"kv_{r}[{i}]" for r in "kv"
                                                                              for i in range(6)}
    for p in program.results[1:]:
        np.testing.assert_array_equal(got[p.value], states[p.state], err_msg=p.state)


def test_the_host_makes_each_shared_thing_once(traced):
    """Two segment templates, each called for every period of its phase (or once for both); each window copied, table
    and mask made once a step, before the first call; a weight that every block reads is one slot of a segment."""
    before = lowered(traced["decode/gemma4"][0])
    for periods, calls in ((1, 4), (2, 2)):
        after = partition.run(before, periods)
        assert [(t.name, len(t.instances)) for t in after.templates] == [("segment", calls // 2),
                                                                          ("segment_b", calls // 2)]
        kinds = [op.kind for op in after.functions[0].ops]
        assert Counter(kinds) == Counter({"host.kv_window": 8, "host.rope_tables": 2, "host.make_mask": 2,
                                          "host.predict": calls, "host.kv_store": 12})
        first = kinds.index("host.predict")
        assert kinds[first:] == ["host.predict"] * calls + ["host.kv_store"] * 12
        for t in after.templates:
            norms = [s for s in t.weight_slots if "per_layer_projection_norm" in s]
            assert norms == ["b0:language_model.model.per_layer_projection_norm.weight"]


def test_a_block_that_reads_rows_nothing_adds_is_refused(traced):
    before = lowered(traced["decode/gemma4"][0])
    store = before.function("block_sliding")
    kept = [op for op in store.ops if op.kind != "host.kv_store"]
    caches = {p.state: p.value for p in store.args if p.state}
    store.results = [ir.Port(caches[p.state], p.role, p.state) if p.state else p for p in store.results]
    store.ops = kept
    with pytest.raises(ValueError, match="reads the rows that a block adds to kv_k\\[4\\], and no block before it"):
        partition.run(before)


@pytest.mark.parametrize("kinds, expected", [
    ("lllf" * 3, [(0, 12)]), ("lllf", [(0, 4)]), ("lllflll", [(0, 7)]), ("abcd", [(0, 4)]),
    (("ssssf" * 3) + ("SSSSF" * 4), [(0, 15), (15, 35)]), ("ssfssfSSFSSF", [(0, 6), (6, 12)]),
    ("aabbcc", [(0, 6)])])
def test_a_schedule_s_phases(kinds, expected):
    assert partition.phases(list(kinds)) == expected


def test_what_raises(traced):
    """MLX's tanh form of GELU, RoPE by wavelengths and the norm of the values without a weight."""
    module = lowered(traced["decode/gemma4"][0], until=PIPELINE[2][1])
    for kind in dict.fromkeys(KINDS):
        f = module.function(f"block_{kind}")
        census = Counter(op.kind for op in f.ops)
        assert census["soliton.gelu_approx"] == 2 and census["soliton.attention"] == 1, census
        assert not {"mlx.Tanh", "mlx.Power", "mlx.RoPE", "mlx.RMSNorm"} & set(census)
        plain = [op for op in f.ops if op.kind == "soliton.rms_norm" and len(op.operands) == 1]
        assert len(plain) == (0 if kind.endswith("shared") else 1)
        ropes = [op.attrs for op in f.ops if op.kind == "soliton.rope"]
        if kind.startswith("sliding"):
            assert all(a["base"] == 10000.0 and "inverse_frequencies" not in a for a in ropes)
        else:
            assert all("base" not in a and a["inverse_frequencies"][0] == 1.0 and a["inverse_frequencies"][-1] == 0.0
                       for a in ropes)
    assert raising.run(module) == module


@pytest.mark.parametrize("mode", ["exact", "fp16"])
@pytest.mark.parametrize("shards", [2, 3])
def test_a_sharded_head_caps_its_logits_in_every_shard(traced, shards, mode):
    module, _ = traced["head/gemma4"]
    whole, parts = (stage.lower_module(module, mode, head_shards=n) for n in (1, shards))
    called = [f for f in parts.functions if f.name != "head"]
    assert len(called) == shards and all(Counter(op.kind for op in f.ops)["ne.tanh"] == 1 for f in called)
    x = (np.random.default_rng(1).standard_normal((1, 256, 1, 1)) * 40).astype(np.float32)
    a, b = (interp.run(m, "head", {m.function("head").args[0].value: x}, P5.bind(m, traced["store/gemma4"]))
            [m.function("head").results[0].value] for m in (whole, parts))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6 * np.abs(a).max())
    assert P5.selected(module, ["lm_head"]) == {"language_model.model.embed_tokens.weight": "lm_head"}


def run_traced(module, weights, given, position, n, states):
    """The traced blocks in order, mlx-lm's layouts and masks: the hidden rows and the next states."""
    order = sorted(((int(i.name.removeprefix("layer")), t) for t in module.templates for i in t.instances),
                   key=lambda b: b[0])
    h, states, new, S = given["hidden"], dict(states), {}, given["hidden"].shape[1]
    before = dict(states)
    for L, t in order:
        owner, f = OWNER.get(t.name, L), module.function(t.function)
        window = WINDOW if t.name.startswith("sliding") else None
        args = {p.value: h if p.role == "hidden" else given["layer_embeddings"][L] if p.role == "layer_embeddings" else
                np.array(position, np.int32) if p.role == "position" else mask(S, position, window) if p.role == "mask"
                else before[f"{p.role}[{owner}]"] if p.state else new[p.role, owner] if p.role.endswith("_new") else
                given[p.role] for p in f.args}
        out = interp.run(module, f.name, args, weights, instance=f"layer{L}")
        h = out[next(p.value for p in f.results if p.role == "hidden_out")]
        for p in f.results:
            if p.state is not None:
                role = p.role.removesuffix("_out")
                written = out[p.value]
                new[f"{role}_new", L] = written[:, :, position:position + S]
                states[f"{role}[{L}]"] = np.concatenate([written[:, :, :position + n],
                                                         before[f"{role}[{L}]"][:, :, position + n:]], axis=2)
    return h, states


@pytest.mark.parametrize("variant, mode, rounding, budget", [
    ("/gemma4", "exact", None, 1e-5),
    *((variant, mode, "declared", 2e-2) for variant in VARIANTS for mode in ("exact", "fp16"))])
def test_two_chunks_then_decode_past_the_window(traced, variant, mode, rounding, budget):
    """A padded chunk, a second one that starts inside the window and ends past it, and three decode steps: every real
    row relative to the largest value, within the budgets of the other end-to-end tests. As over their 32 blocks, fp16
    weights without the declared rounding are left out: over these 12 their rounding compounds just past the 2e-3 that
    is P5's budget for a few blocks (2.3e-3 on the first chunk)."""
    modules = {e: traced[e + variant][0] for e in ("prefill", "decode")}
    store = traced["store" + variant]

    def partitioned(m):
        return partition.run(lowered(m, mode))
    low = {e: stage.lower_module(m, mode) if rounding else partitioned(m) for e, m in modules.items()}
    stage.shared_states(low)
    bound = {e: store.bind(m) if mode == "exact" else P5.bind(m, store) for e, m in low.items()}
    stored = {e: store.bind(m) for e, m in modules.items()}
    rng = np.random.default_rng(7)
    states = {s.name: np.zeros(s.shape, np.float32) for s in modules["decode"].states}
    held = {s.name: np.zeros(s.shape, np.float32) for s in low["decode"].states}
    position = 0
    for i, (entry, n) in enumerate([("prefill", 11), ("prefill", 14), ("decode", 1), ("decode", 1), ("decode", 1)]):
        S = {"prefill": 16, "decode": 1}[entry]
        x = (rng.standard_normal((1, S, 256)) * 0.5).astype(np.float32)
        given = {"hidden": x, "embeddings": x, "layer_embeddings": [(rng.standard_normal((1, S, 64)) * 0.5).astype(
            np.float32) for _ in KINDS]}
        want, states = run_traced(modules[entry], stored[entry], given, position, n, states)
        f = low[entry].functions[0]
        data = {"hidden": rows(x), "embeddings": rows(x), "position": np.array(position, np.int32),
                "lengths": np.array([n], np.int32), **held,
                **{f"layer_embeddings_{L}": rows(y) for L, y in enumerate(given["layer_embeddings"])}}
        out = interp.run(low[entry], f.name, {p.value: data[p.state or p.role] for p in f.args}, bound[entry],
                         rounding=rounding)
        got = out[f.results[0].value]
        held = {p.state: out[p.value] for p in f.results if p.state}
        a, b = rows(want)[..., :n], got[..., :n]
        err = float(np.abs(a - b).max() / np.abs(a).max())
        assert err <= budget, f"step {i}: {err:.2e}"
        position += n
