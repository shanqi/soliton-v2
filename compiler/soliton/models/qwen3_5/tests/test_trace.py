"""Trace conformance of the qwen3_5 package on the tiny config (04-tracing.md, verification): every block and the
head replay against MLX bit for bit (both dtypes, fused and decomposed attention) and run in the reference interpreter
within fp32 tolerance; one decode trace serves two positions of mlx-lm's own cache path; after a padded prefill and
two decode steps every state equals mlx-lm's caches; marked traces equal unmarked ones; the template schedule
recomposes the whole forward pass; and the primitive histograms equal the goldens for MLX 0.32.4."""
import copy
import json
import os
import pathlib
import re
from collections import Counter
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.utils import load_model

from soliton import authoring, interp, ir
from soliton.models.qwen3_5 import FAMILY, mtp
from soliton.models.qwen3_5 import trace as plan
from soliton.trace import ScheduleError, TraceError, capture, import_capture, replay
from soliton.trace.capture import run
from soliton.trace.stage import (
    Weights,
    model_weights,
    replay_inputs,
    trace_head,
    trace_stack,
    trace_whole,
    weight_store,
)

from .configs import write_tiny, write_tiny_drafter

T = 32
PREFILL = 16
GOLDENS = pathlib.Path(__file__).resolve().parent / "goldens" / f"mlx-{mx.__version__}.json"
rng = np.random.default_rng(0)


@dataclass
class Tiny:
    spec: authoring.ModelSpec
    model: object
    store: ir.WeightStore
    types: dict


_TINY, _TRACED = {}, {}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    def get(dtype="fp32", head_dim=64, quantized=True):
        key = (dtype, head_dim, quantized)
        if key not in _TINY:
            d = write_tiny(tmp_path_factory.mktemp(f"tiny-{dtype}-{head_dim}"),
                           {"fp32": mx.float32, "bf16": mx.bfloat16}[dtype], quantized, head_dim=head_dim)
            model = load_model(d, lazy=True)[0]
            with FAMILY.patched():
                _TINY[key] = Tiny(authoring.author(d), model, ir.WeightStore(d), plan.types(model))
        return _TINY[key]
    return get


def traced(t, S, record=True):
    """The block stack (S new tokens) or, for S = None, the head, traced once per model."""
    key = (id(t), S, record)
    if key not in _TRACED:
        with FAMILY.patched():
            _TRACED[key] = (trace_head(t.model, FAMILY, t.spec, 1, Weights(t.store), t.types)[0] if S is None else
                            trace_stack(t.model, FAMILY, t.spec, S, T, Weights(t.store), t.types, record=record)[0])
    return _TRACED[key]


def instances(module):
    """[(block index, template, instance)] in block order."""
    return sorted(((int(i.name.removeprefix("layer")), t, i) for t in module.templates for i in t.instances),
                  key=lambda x: x[0])


def mlx_run(step, inputs, device="gpu"):
    """The step's MLX run as the package traces it: its overrides installed (mlx-lm's pure-ops recurrence)."""
    with FAMILY.patched():
        return run(step.fn, inputs, step.params, device)


def random_inputs(step, varied=False):
    """Random float inputs; integer inputs at their examples (a full chunk at position 0) or, `varied`, at another
    position and length (the stage's own check inputs)."""
    return replay_inputs(step, mx.random.key(0), varied)


def same(got, expected):
    return got.dtype == expected.dtype and got.shape == expected.shape and mx.array_equal(got, expected).item()


@pytest.mark.parametrize("dtype, head_dim, quantized, S, attention", [
    ("fp32", 64, True, 1, "fused"), ("fp32", 64, True, PREFILL, "fused"), ("bf16", 64, True, 1, "fused"),
    ("bf16", 64, True, PREFILL, "fused"), ("bf16", 256, True, 1, "fused"), ("bf16", 256, True, PREFILL, "decomposed"),
    ("fp32", 256, True, PREFILL, "decomposed"), ("bf16", 64, False, 1, "fused"), ("bf16", 256, False, PREFILL,
                                                                                   "decomposed")])
def test_every_block_replays_against_mlx_bit_for_bit(tiny, dtype, head_dim, quantized, S, attention):
    """Each block's own trace and its template's function run as that block's instance, against the block's MLX run
    on the GPU; the attention path is the one MLX takes (with head_dim 256, prefill decomposes it); a checkpoint
    stored unquantized traces its projections as matmuls."""
    t = tiny(dtype, head_dim, quantized)
    module = traced(t, S)
    kinds = {op.kind for f in module.functions for op in f.ops}
    assert ("mlx.ScaledDotProductAttention" in kinds) == (attention == "fused") and ("mlx.Softmax" in kinds) == (
        attention == "decomposed")
    weights = model_weights(t.model, module)
    for block in plan.blocks(t.model):
        step = plan.block_step(block, S, T, t.types)
        template = next(tm for tm in module.templates if f"layer{block.index}" in {i.name for i in tm.instances})
        f = module.function(template.function)
        for varied in (False, True):
            inputs = random_inputs(step, varied)
            expected = mlx_run(step, inputs)
            got = replay.run(module, f.name, {p.value: x for p, x in zip(f.args, inputs, strict=True)}, weights,
                             instance=f"layer{block.index}")
            for port, e in zip(f.results, expected, strict=True):
                assert same(got[port.value], e), (block.index, port.role, varied)


def test_the_head_replays_against_mlx_bit_for_bit(tiny):
    t = tiny("bf16")
    module = traced(t, None)
    step = plan.head_step(t.model, 1, t.types)
    inputs = random_inputs(step)
    (expected,) = mlx_run(step, inputs)
    f = module.function("head")
    got = replay.run(module, "head", {f.args[0].value: inputs[0]}, model_weights(t.model, module))
    assert same(got[f.results[0].value], expected)


@pytest.mark.parametrize("S", [1, PREFILL])
def test_the_interpreter_runs_every_block_as_mlx_does(tiny, S):
    """fp32 on the CPU (no TF32), composites through their reference functions and as soliton ops."""
    t = tiny("fp32")
    module = traced(t, S)
    weights = t.store.bind(module)
    for block in plan.blocks(t.model):
        step = plan.block_step(block, S, T, t.types)
        inputs = random_inputs(step, varied=True)
        expected = mlx_run(step, inputs, "cpu")
        template = next(tm for tm in module.templates if f"layer{block.index}" in {i.name for i in tm.instances})
        f = module.function(template.function)
        for composites in ("reference", "op"):
            got = interp.run(module, f.name, {p.value: np.array(x) for p, x in zip(f.args, inputs, strict=True)},
                             weights, composites, instance=f"layer{block.index}")
            for port, e in zip(f.results, expected, strict=True):
                np.testing.assert_allclose(got[port.value], np.array(e), rtol=2e-5, atol=2e-5,
                                           err_msg=f"block {block.index} {port.role} ({composites})")


def random_args(f):
    """Random float arguments; a position and a prefill's real rows that fit the capacity."""
    values = f.value_map()
    fixed = {"position": np.array(5, np.int32), "lengths": np.array([PREFILL - 3], np.int32)}
    return [fixed[p.role] if p.role in fixed else
            (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float32) for p in f.args]


def test_marked_traces_mean_what_unmarked_ones_do(tiny):
    """A composite run through its reference function is the stock function's own ops, so a marked block computes
    exactly what the unmarked trace does."""
    t = tiny("fp32")
    marked, plain = traced(t, PREFILL), traced(t, PREFILL, record=False)
    assert any(op.composite for f in marked.functions for op in f.ops)
    assert not any(op.composite for f in plain.functions for op in f.ops)
    wm, wp = t.store.bind(marked), t.store.bind(plain)
    for (index, tm, im), (_, tp, ip) in zip(instances(marked), instances(plain), strict=True):
        fm, fp = marked.function(tm.function), plain.function(tp.function)
        args = random_args(fm)
        a = interp.run(marked, fm.name, {p.value: x for p, x in zip(fm.args, args, strict=True)}, wm,
                       instance=im.name)
        b = interp.run(plain, fp.name, {p.value: x for p, x in zip(fp.args, args, strict=True)}, wp,
                       instance=ip.name)
        for pm, pp in zip(fm.results, fp.results, strict=True):
            np.testing.assert_array_equal(a[pm.value], b[pp.value], err_msg=f"block {index} {pm.role}")


# The stock path: mlx-lm's own model and caches, in fp32 on the CPU.

def stock(t, chunks):
    """Each chunk's logits from mlx-lm's own forward pass with its own caches, and a copy of the caches' contents
    after every chunk."""
    text, cache, logits, states = t.model.language_model, t.model.language_model.make_cache(), [], []
    with mx.stream(mx.cpu):
        for tokens in chunks:
            logits.append(np.array(text(mx.array([tokens]), cache=cache)))
            states.append(snapshot(t, cache))
    return logits, states


def snapshot(t, cache):
    """mlx-lm's caches as the traced functions hold them: KV rows in buffers of capacity T, the conv window and the
    recurrent state."""
    out = {}
    for block, c in zip(plan.blocks(t.model), cache, strict=True):
        i = block.index
        if block.kind == "linear":
            out[f"conv[{i}]"], out[f"recurrent[{i}]"] = np.array(c[0]), np.array(c[1])
        else:
            for name, a in (("kv_k", c.keys), ("kv_v", c.values)):
                buffer = np.zeros((*a.shape[:2], T, a.shape[3]), np.float32)
                buffer[:, :, :c.offset] = np.array(a[:, :, :c.offset])
                out[f"{name}[{i}]"] = buffer
    return out


def empty_states(t):
    out = {}
    for block in plan.blocks(t.model):
        for _, state, example in plan.state_inputs(block, T, t.types):
            out[state] = np.zeros(example.shape, np.float32)
    return out


def host_mask(S, offset):
    """The additive mask the host builds: query row i sees positions up to offset + i."""
    rows = offset + np.arange(S)[:, None]
    return np.where(np.arange(T)[None, :] <= rows, 0.0, -np.inf).astype(np.float32)[None, None]


def embed(t, tokens):
    with mx.stream(mx.cpu):
        return np.array(t.model.language_model.model.embed_tokens(mx.array([tokens])))


def schedule(module, h, states, extra, weights):
    """h through every block in order with the interpreter, each block its template's instance; returns h and the
    next states."""
    states = dict(states)
    for index, template, inst in instances(module):
        f = module.function(template.function)
        inputs = {p.value: h if p.role == "hidden" else
                  states[re.sub(r"\[\d+\]", f"[{index}]", p.state)] if p.state else extra[p.role] for p in f.args}
        out = interp.run(module, f.name, inputs, weights, instance=inst.name)
        for p in f.results:
            if p.state is None:
                h = out[p.value]
            else:
                states[re.sub(r"\[\d+\]", f"[{index}]", p.state)] = out[p.value]
    return h, states


def logits_of(t, h):
    head = traced(t, None)
    f = head.function("head")
    return interp.run(head, "head", {f.args[0].value: h}, t.store.bind(head))[f.results[0].value]


def close(a, b, what):
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4, err_msg=what)


def same_states(ours, theirs, rows):
    """Every state, KV buffers compared on their first `rows` positions (later rows are padding or unwritten)."""
    assert ours.keys() == theirs.keys()
    for name in sorted(ours):
        a, b = ours[name], theirs[name]
        if name.startswith("kv"):
            a, b = a[:, :, :rows], b[:, :, :rows]
        close(a, b, name)


@pytest.mark.parametrize("position", [3, 11])
def test_one_decode_trace_serves_every_position(tiny, position):
    """The decode trace at a position, from mlx-lm's own caches after a prompt of that length, gives mlx-lm's next
    logits and caches."""
    t = tiny("fp32")
    tokens = [int(x) for x in rng.integers(0, 1024, position + 1)]
    logits, states = stock(t, [tokens[:position], tokens[position:]])
    decode, weights = traced(t, 1), t.store.bind(traced(t, 1))
    h, ours = schedule(decode, embed(t, tokens[position:]), states[0],
                       {"position": np.array(position, np.int32), "mask": host_mask(1, position)}, weights)
    close(logits_of(t, h), logits[1], "logits")
    same_states(ours, states[1], position + 1)


def test_states_equal_mlx_lm_caches_after_a_padded_prefill_and_two_decode_steps(tiny):
    t = tiny("fp32")
    n = PREFILL - 3
    tokens = [int(x) for x in rng.integers(0, 1024, n + 2)]
    logits, states = stock(t, [tokens[:n], tokens[n:n + 1], tokens[n + 1:]])
    prefill, decode = traced(t, PREFILL), traced(t, 1)
    padded = tokens[:n] + [0] * (PREFILL - n)
    h, ours = schedule(prefill, embed(t, padded), empty_states(t), {"position": np.array(0, np.int32), "mask":
                       host_mask(PREFILL, 0), "lengths": np.array([n], np.int32)}, t.store.bind(prefill))
    close(logits_of(t, h[:, n - 1:n]), logits[0][:, n - 1:n], "prefill logits (the last real row)")
    same_states(ours, states[0], n)
    for step, position in enumerate((n, n + 1), start=1):
        h, ours = schedule(decode, embed(t, tokens[position:position + 1]), ours,
                           {"position": np.array(position, np.int32), "mask": host_mask(1, position)},
                           t.store.bind(decode))
        close(logits_of(t, h), logits[step], f"decode {step} logits")
        same_states(ours, states[step], position + 1)


@pytest.mark.parametrize("S", [1, PREFILL])
def test_the_template_schedule_recomposes_the_whole_forward_pass(tiny, S):
    """The whole forward pass traced as one function equals its blocks' templates, instance by instance, then the head:
    bit for bit with MLX on the GPU."""
    t = tiny("bf16")
    with FAMILY.patched():
        whole, step = trace_whole(t.model, FAMILY, t.spec, S, T, Weights(t.store), t.types)
    stack, head = traced(t, S), traced(t, None)
    inputs = random_inputs(step)
    f = whole.function("stack")
    by_port = {p.value: x for p, x in zip(f.args, inputs, strict=True)}
    expected = replay.run(whole, "stack", by_port, model_weights(t.model, whole))
    roles = {p.role: x for p, x in zip(f.args, inputs, strict=True) if p.state is None}
    h, states = roles["hidden"], {p.state: by_port[p.value] for p in f.args if p.state}
    weights = model_weights(t.model, stack)
    for index, template, inst in instances(stack):
        g = stack.function(template.function)
        out = replay.run(stack, g.name, {p.value: h if p.role == "hidden" else
                                         states[re.sub(r"\[\d+\]", f"[{index}]", p.state)] if p.state else roles[p.role]
                                         for p in g.args}, weights, instance=inst.name)
        for p in g.results:
            if p.state is None:
                h = out[p.value]
            else:
                states[re.sub(r"\[\d+\]", f"[{index}]", p.state)] = out[p.value]
    g = head.function("head")
    logits = replay.run(head, "head", {g.args[0].value: h}, model_weights(t.model, head))[g.results[0].value]
    assert mx.array_equal(logits, expected[f.results[0].value]).item()
    for p in f.results[1:]:
        assert mx.array_equal(states[p.state], expected[p.value]).item(), p.state


def histogram(f):
    """Primitives by name, a composite by its op."""
    return dict(sorted(Counter(op.kind if op.composite else op.provenance["primitive"] for op in f.ops).items()))


def histograms(tiny):
    found = {}
    for dtype, head_dim in (("fp32", 64), ("bf16", 256)):
        t = tiny(dtype, head_dim)
        for S in (1, PREFILL):
            module = traced(t, S)
            found.update({f"{dtype},hd{head_dim},S{S}:{tm.name}": histogram(module.function(tm.function))
                          for tm in module.templates})
        found[f"{dtype},hd{head_dim}:head"] = histogram(traced(t, None).function("head"))
    return found


def test_primitive_histograms_equal_the_goldens(tiny):
    """An MLX or mlx-lm upgrade that changes what the family traces to fails here until the goldens are regenerated
    deliberately (SOLITON_REGENERATE_GOLDENS=1)."""
    found = histograms(tiny)
    if os.environ.get("SOLITON_REGENERATE_GOLDENS") == "1":
        GOLDENS.parent.mkdir(exist_ok=True)
        GOLDENS.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    assert GOLDENS.is_file(), f"no goldens for MLX {mx.__version__}: {GOLDENS}"
    assert found == json.loads(GOLDENS.read_text())


def test_a_definition_that_disagrees_with_the_declared_schedule_is_refused(tiny):
    t = tiny("fp32")
    spec = copy.deepcopy(t.spec)
    spec.component("text").block_schedule = {"pattern": ["linear", "linear", "full", "full"], "repeat": 1}
    with FAMILY.patched(), pytest.raises(ScheduleError, match="block 2 is linear; the spec declares full"):
        trace_stack(t.model, FAMILY, spec, 1, T, Weights(t.store), t.types)


def test_the_stock_kernel_without_its_override_is_not_a_marker(tiny):
    """mlx-lm's Metal recurrence traces as kernel source that no back end can lower: the importer refuses it."""
    t = tiny("fp32")
    block = plan.blocks(t.model)[0]
    no_contiguous = FAMILY.overrides[1]
    with authoring.installed(no_contiguous):
        step = plan.block_step(block, 1, T, t.types)
        cap = capture(step.fn, [a for *_, a in step.args], step.params, record=False)
    with pytest.raises(TraceError, match="is not a composite marker"):
        import_capture(cap, "b", "block", [(r, s) for r, s, _ in step.args], step.results, markers=FAMILY.markers)


@pytest.fixture(scope="module")
def drafted(tmp_path_factory):
    """The tiny bfloat16 checkpoint with a drafter checkpoint of its MTP head: the spec, the drafter's model for
    tracing, the store holding both checkpoints and the dtypes."""
    main = write_tiny(tmp_path_factory.mktemp("main"), mx.bfloat16)
    components = {"mtp": write_tiny_drafter(tmp_path_factory.mktemp("drafter"), dtype=mx.bfloat16)}
    spec = authoring.author(main, components=components)
    model = mtp.load_model(components["mtp"], load_model(main, lazy=True)[0])
    return spec, model, weight_store(main, spec, components), mtp.types(model)


@pytest.mark.parametrize("entry, S", [("extend", 8), ("draft", 1)])
def test_the_drafters_whole_pass_is_its_block_then_its_bare_head(drafted, entry, S):
    """The mtp component traced as one function (its entry point the component's own of S rows) equals its block's
    template, then its bare head: bit for bit with MLX on the GPU, the next keys and values too."""
    spec, model, store, types = drafted
    with FAMILY.patched():
        whole, step = trace_whole(model, FAMILY, spec, S, T, Weights(store), types, component="mtp")
        block = trace_stack(model, FAMILY, spec, S, T, Weights(store), types, entry=entry, component="mtp")[0]
        head = trace_head(model, FAMILY, spec, S, Weights(store), types, component="mtp")[0]
    assert whole.metadata["trace"]["entry"] == entry and ir.verify(whole) == []
    f = whole.function("stack")
    by_port = {p.value: x for p, x in zip(f.args, random_inputs(step), strict=True)}
    expected = replay.run(whole, "stack", by_port, model_weights(model, whole))
    g = block.function("block_mtp")
    by_role = {(p.role, p.state): by_port[q.value] for p, q in zip(g.args, f.args, strict=True)}
    out = replay.run(block, g.name, {p.value: by_role[p.role, p.state] for p in g.args}, model_weights(model, block),
                     instance="layer0")
    h = out[g.results[0].value]
    k = head.function("head")
    logits = replay.run(head, "head", {k.args[0].value: h}, model_weights(model, head))[k.results[0].value]
    assert same(logits, expected[f.results[0].value])
    for p, q in zip(g.results[1:], f.results[1:], strict=True):
        assert same(out[p.value], expected[q.value]), p.state


def test_a_drafters_entry_point_is_named_where_its_rows_do_not_name_one(drafted):
    spec, model, store, types = drafted
    with pytest.raises(ValueError, match="mtp has 0 entry points of S = 4 rows; name the one to trace"):
        trace_whole(model, FAMILY, spec, 4, T, Weights(store), types, component="mtp")
