"""Trace conformance of the gemma4 package on the tiny config (04-tracing.md, verification): every block and the head
replay against MLX bit for bit (both dtypes, fused and decomposed attention, chunks shorter and longer than the sliding
window) and run in the reference interpreter within fp32 tolerance; the template schedule recomposes the whole
forward pass; from an empty cache, a padded prefill and decode steps past the sliding window give mlx-lm's own logits
and, for the layers that keep every position, its caches; and the primitive histograms equal the goldens for MLX
0.32.4."""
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
from soliton.models.gemma4 import FAMILY
from soliton.models.gemma4 import trace as plan
from soliton.models.gemma4.limits import LIMITS
from soliton.trace import ScheduleError, replay
from soliton.trace.capture import run
from soliton.trace.stage import (
    Weights,
    loaded,
    model_weights,
    replay_inputs,
    trace_head,
    trace_stack,
    trace_whole,
)

from .configs import tiny as tiny_config
from .configs import write_tiny

T = 32
PREFILL = 16                                              # longer than the tiny model's window
WINDOW = tiny_config()["text_config"]["sliding_window"]
GOLDENS = pathlib.Path(__file__).resolve().parent / "goldens" / f"mlx-{mx.__version__}.json"
WIDE = {"head_dim": 256, "global_head_dim": 512}          # E2B's own, whose attention MLX decomposes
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
    def get(dtype="fp32", quantized=True, limits=False, **text):
        key = (dtype, quantized, limits, tuple(text.items()))
        if key not in _TINY:
            d = write_tiny(tmp_path_factory.mktemp(f"tiny-{dtype}"),
                           {"fp32": mx.float32, "bf16": mx.bfloat16}[dtype], quantized, limits=limits,
                           **text)
            model = loaded(d, FAMILY)
            _TINY[key] = Tiny(authoring.author(d), model, ir.WeightStore(d), plan.types(model))
        return _TINY[key]
    return get


def traced(t, S):
    """The block stack (S new tokens) or, for S = None, the head, traced once per model."""
    key = (id(t), S)
    if key not in _TRACED:
        _TRACED[key] = (trace_head(t.model, FAMILY, t.spec, 1, Weights(t.store), t.types)[0] if S is None else
                        trace_stack(t.model, FAMILY, t.spec, S, T, Weights(t.store), t.types)[0])
    return _TRACED[key]


def instances(module):
    """[(block index, template, instance)] in block order."""
    return sorted(((int(i.name.removeprefix("layer")), t, i) for t in module.templates for i in t.instances),
                  key=lambda x: x[0])


def random_inputs(step, varied=False):
    return replay_inputs(step, mx.random.key(0), varied)


def same(got, expected):
    return got.dtype == expected.dtype and got.shape == expected.shape and mx.array_equal(got, expected).item()


@pytest.mark.parametrize("dtype, quantized, S, text, attention", [
    ("fp32", True, 1, {}, "fused"), ("fp32", True, PREFILL, {}, "fused"), ("bf16", True, 1, {}, "fused"),
    ("bf16", True, PREFILL, {}, "fused"), ("bf16", True, WINDOW - 4, {}, "fused"),
    ("bf16", True, PREFILL, WIDE, "decomposed"), ("bf16", True, 1, WIDE, "both"),
    ("bf16", True, 1, {"limits": True}, "fused"), ("bf16", True, PREFILL, {"limits": True, **WIDE}, "decomposed"),
    ("bf16", False, 1, {"limits": True}, "fused"), ("bf16", False, 1, {}, "fused"),
    ("bf16", False, PREFILL, WIDE, "decomposed")])
def test_every_block_replays_against_mlx_bit_for_bit(tiny, dtype, quantized, S, text, attention):
    """Each block's own trace and its template's function run as that block's instance, against the block's MLX run on
    the GPU; the attention path is the one MLX takes: at E2B's head dimensions it decomposes a prefill chunk's, and
    decode's in the full-attention blocks alone."""
    t = tiny(dtype, quantized, **text)
    module = traced(t, S)
    kinds = {op.kind for f in module.functions for op in f.ops}
    assert ("mlx.ScaledDotProductAttention" in kinds) == (attention != "decomposed")
    assert ("mlx.Softmax" in kinds) == (attention != "fused")
    weights = model_weights(t.model, module)
    for block in plan.blocks(t.model):
        step = plan.block_step(block, S, T, t.types)
        template = next(tm for tm in module.templates if f"layer{block.index}" in {i.name for i in tm.instances})
        f = module.function(template.function)
        for varied in (False, True):
            inputs = random_inputs(step, varied)
            expected = run(step.fn, inputs, step.params)
            got = replay.run(module, f.name, {p.value: x for p, x in zip(f.args, inputs, strict=True)}, weights,
                             instance=f"layer{block.index}")
            for port, e in zip(f.results, expected, strict=True):
                assert same(got[port.value], e), (block.index, port.role, varied)


def test_the_head_replays_against_mlx_bit_for_bit(tiny):
    t = tiny("bf16")
    module = traced(t, None)
    step = plan.head_step(t.model, 1, t.types)
    inputs = random_inputs(step)
    (expected,) = run(step.fn, inputs, step.params)
    f = module.function("head")
    got = replay.run(module, "head", {f.args[0].value: inputs[0]}, model_weights(t.model, module))
    assert same(got[f.results[0].value], expected)
    assert mx.abs(expected).max().item() < 30                      # the soft cap


@pytest.mark.parametrize("S, limits", [(1, False), (PREFILL, False), (1, True)])
def test_the_interpreter_runs_every_block_as_mlx_does(tiny, S, limits):
    """fp32 on the CPU (no TF32)."""
    t = tiny("fp32", limits=limits)
    module = traced(t, S)
    weights = t.store.bind(module)
    for block in plan.blocks(t.model):
        step = plan.block_step(block, S, T, t.types)
        inputs = random_inputs(step, varied=True)
        expected = run(step.fn, inputs, step.params, "cpu")
        template = next(tm for tm in module.templates if f"layer{block.index}" in {i.name for i in tm.instances})
        f = module.function(template.function)
        got = interp.run(module, f.name, {p.value: np.array(x) for p, x in zip(f.args, inputs, strict=True)}, weights,
                         instance=f"layer{block.index}")
        for port, e in zip(f.results, expected, strict=True):
            np.testing.assert_allclose(got[port.value], np.array(e), rtol=5e-5, atol=5e-5,
                                       err_msg=f"block {block.index} {port.role}")


def test_blocks_share_a_template_exactly_when_they_read_the_same_state(tiny):
    """The later blocks read the KV caches of the last sliding and the last full block that own one."""
    module = traced(tiny("fp32"), 1)
    assert {t.name: [i.name for i in t.instances] for t in module.templates} == {
        "sliding": ["layer0", "layer1", "layer3", "layer4"], "full": ["layer2", "layer5"],
        "sliding_shared": ["layer6", "layer7", "layer9", "layer10"], "full_shared": ["layer8", "layer11"]}
    states = {t.name: [p.state for p in module.function(t.function).args if p.state] for t in module.templates}
    assert states == {"sliding": ["kv_k[0]", "kv_v[0]"], "full": ["kv_k[2]", "kv_v[2]"],
                      "sliding_shared": ["kv_k[4]", "kv_v[4]"], "full_shared": ["kv_k[5]", "kv_v[5]"]}
    assert {(s.name, s.shape[3], s.window) for s in module.states if s.kind == "kv" and s.name.startswith("kv_k")} == {
        *((f"kv_k[{i}]", 64, WINDOW) for i in (0, 1, 3, 4)), *((f"kv_k[{i}]", 128, None) for i in (2, 5))}


@pytest.mark.parametrize("quantized", [True, False])
def test_limits_clip_each_projection_of_mlx_lm_s_model(tmp_path, quantized):
    """The prepared model is mlx-lm's with every projection's input and output between the checkpoint's limits, each
    projection its own, bit for bit; mlx-lm's loader leaves them out. A checkpoint without limits is left as it is."""
    d = write_tiny(tmp_path, mx.bfloat16, quantized, limits=True)
    stock, model = load_model(d, lazy=True)[0], loaded(d, FAMILY)
    held = mx.load(str(d / "model.safetensors"))
    ours, count = dict(model.named_modules()), 0
    for path, layer in stock.named_modules():
        if f"{path}.input_min" not in held:
            assert type(ours[path]) is type(layer), path
            continue
        low, high, least, most = (held[f"{path}.{limit}"] for limit in LIMITS)
        columns = ours[path].weight.shape[1] * (8 if quantized else 1)
        x = mx.random.normal((1, 3, columns), mx.bfloat16, key=mx.random.key(count))
        want = mx.clip(layer(mx.clip(x, low, high)), least, most)
        assert same(ours[path](x), want) and not mx.array_equal(want, layer(x)).item(), path
        count += 1
    assert count == sum(name.endswith(".input_min") for name in held) == 12 * 7 + 6 * 2
    (tmp_path / "plain").mkdir()
    plain = write_tiny(tmp_path / "plain", mx.bfloat16, quantized)
    assert not [m for _, m in loaded(plain, FAMILY).named_modules() if type(m).__name__.startswith("Clipped")]


# The template schedule, with the interpreter or with MLX.

def scheduled(module, evaluate, h, tokens, position, masks, states, S):
    """h through every block in order, each its template's instance run by `evaluate(function, inputs, instance)`. A
    block that shares a KV cache takes it as it was before this call (`states`) and the rows its owner added."""
    embeddings, before, after = h, dict(states), {}
    for index, template, inst in instances(module):
        f = module.function(template.function)
        own = re.compile(rf"\[{template.instances[0].name.removeprefix('layer')}\]$")
        name = {p.role: own.sub(f"[{index}]", p.state) for p in f.args if p.state}
        size = tokens.shape[2] // len(instances(module))
        given = {"hidden": h, "embeddings": embeddings, "position": position,
                 "layer_embeddings": tokens[:, :, index * size:(index + 1) * size],
                 "mask": masks["sliding" if template.name.startswith("sliding") else "full"],
                 **{role: before[state] for role, state in name.items()}}
        for role, state in name.items():
            if f"{role}_new" in {p.role for p in f.args}:
                at = int(np.array(position))
                given[f"{role}_new"] = after[state][:, :, at:at + S]
        out = evaluate(f, {p.value: given[p.role] for p in f.args}, inst.name)
        for p in f.results:
            if p.state is None:
                h = out[p.value]
            else:
                after[own.sub(f"[{index}]", p.state)] = out[p.value]
    return h, after


@pytest.mark.parametrize("S", [1, PREFILL])
def test_the_template_schedule_recomposes_the_whole_forward_pass(tiny, S):
    """The whole forward pass traced as one function equals its blocks' templates, instance by instance, then the head:
    bit for bit with MLX on the GPU. The host scales the token rows that mlx-lm scales in the call."""
    t = tiny("bf16")
    whole, step = trace_whole(t.model, FAMILY, t.spec, S, T, Weights(t.store), t.types)
    stack, head = traced(t, S), traced(t, None)
    inputs = random_inputs(step)
    f = whole.function("stack")
    by_port = {p.value: x for p, x in zip(f.args, inputs, strict=True)}
    expected = replay.run(whole, "stack", by_port, model_weights(t.model, whole))
    roles = {p.role: x for p, x in zip(f.args, inputs, strict=True) if p.state is None}
    weights = model_weights(t.model, stack)
    h, states = scheduled(stack, lambda f, given, inst: replay.run(stack, f.name, given, weights, instance=inst),
                          roles["hidden"] * t.spec.host_tables[0].scale, roles["layer_embeddings"], roles["position"],
                          {"full": roles["mask"], "sliding": roles["sliding_mask"]},
                          {p.state: by_port[p.value] for p in f.args if p.state}, S)
    g = head.function("head")
    logits = replay.run(head, "head", {g.args[0].value: h}, model_weights(t.model, head))[g.results[0].value]
    assert mx.array_equal(logits, expected[f.results[0].value]).item()
    for p in f.results[1:]:
        assert mx.array_equal(states[p.state], expected[p.value]).item(), p.state


def host_masks(S, offset):
    """The additive masks the host builds: query row i sees positions up to offset + i, and in a sliding layer the
    last WINDOW of them."""
    rows, columns = offset + np.arange(S)[:, None], np.arange(T)[None, :]
    seen = columns <= rows
    return {name: np.where(keep, 0.0, -np.inf).astype(np.float32)[None, None]
            for name, keep in (("full", seen), ("sliding", seen & (rows - columns < WINDOW)))}


def table_rows(t, tokens):
    """The host's lookups: each table's rows, scaled as the spec says."""
    text = t.model.language_model.model
    with mx.stream(mx.cpu):
        return [np.array(table(mx.array([tokens]))) * host.scale
                for table, host in zip((text.embed_tokens, text.embed_tokens_per_layer), t.spec.host_tables,
                                       strict=True)]


def step_through(t, tokens, position, states):
    """One call of the traced schedule in the interpreter: (hidden rows, next states)."""
    module = traced(t, len(tokens))
    weights = t.store.bind(module)
    return scheduled(module, lambda f, given, inst: interp.run(module, f.name, given, weights, instance=inst),
                     *table_rows(t, tokens), np.array(position, np.int32), host_masks(len(tokens), position), states,
                     len(tokens))


def logits_of(t, h):
    head = traced(t, None)
    f = head.function("head")
    return interp.run(head, "head", {f.args[0].value: h}, t.store.bind(head))[f.results[0].value]


def test_a_padded_prefill_and_decode_steps_past_the_window_equal_mlx_lm(tiny):
    """mlx-lm's own model and caches in fp32 on the CPU: its rotating caches drop what leaves the window, which the
    traced blocks' masks hide."""
    t = tiny("fp32")
    n, steps = PREFILL - 3, WINDOW + 4
    tokens = [int(x) for x in rng.integers(0, 1024, n + steps)]
    cache = t.model.make_cache()
    module = traced(t, PREFILL)
    states = {s.name: np.zeros(s.shape, np.float32) for s in module.states}
    assert len(cache) == len(states) // 2
    h, states = step_through(t, tokens[:n] + [0] * (PREFILL - n), 0, states)
    for position in range(n, n + steps + 1):
        chunk = tokens[:n] if position == n else tokens[position - 1:position]
        with mx.stream(mx.cpu):
            expected = np.array(t.model(mx.array([chunk]), cache=cache))[:, -1:]
        if position > n:
            h, states = step_through(t, chunk, position - 1, states)
        got = logits_of(t, h[:, n - 1:n] if position == n else h)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4, err_msg=f"logits after {position} tokens")
        for i in (2, 5):                                          # the full-attention layers' caches
            for role, theirs in (("kv_k", cache[i].keys), ("kv_v", cache[i].values)):
                np.testing.assert_allclose(states[f"{role}[{i}]"][:, :, :position], np.array(theirs)[:, :, :position],
                                           rtol=1e-4, atol=1e-4, err_msg=f"{role}[{i}] after {position} tokens")


def histogram(f):
    return dict(sorted(Counter(op.provenance["primitive"] for op in f.ops).items()))


def histograms(tiny):
    found = {}
    for dtype, text, name in (("fp32", {}, "hd64"), ("bf16", WIDE, "hd256")):
        t = tiny(dtype, **text)
        for S in (1, PREFILL):
            module = traced(t, S)
            found.update({f"{dtype},{name},S{S}:{tm.name}": histogram(module.function(tm.function))
                          for tm in module.templates})
        found[f"{dtype},{name}:head"] = histogram(traced(t, None).function("head"))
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
    spec.component("text").block_schedule["pattern"][1] = "full"
    with pytest.raises(ScheduleError, match="block 1 is sliding; the spec declares full"):
        trace_stack(t.model, FAMILY, spec, 1, T, Weights(t.store), t.types)
