"""Parity of the gemma4 drafter (assistant.py) with its stock definition, mlx-vlm's `Gemma4AssistantDraftModel`
(03-model-packages.md): in float32 on MLX's CPU stream (so no TF32), on the tiny config's random weights, over a main
model's caches shorter and longer than its window: the guesses of a round, one after another, their hidden rows and
their tokens, the token picked as the host picks it (`host.cluster_sample`, by its reference). Then the component: its
spec record, and its trace replayed bit for bit and run by the interpreter."""
import json

import jsonschema
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from soliton import authoring, interp, ir
from soliton.interp import lowered
from soliton.models.gemma4 import ASSISTANT, FAMILY, assistant
from soliton.trace import replay
from soliton.trace.capture import run
from soliton.trace.stage import Weights, loaded, model_weights, trace_stack, weight_store

from .configs import assistant_tensors, tiny_assistant, write_assistant, write_tiny
from .test_spec import SCHEMA

stock = pytest.importorskip("mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant")
stock_config = pytest.importorskip("mlx_vlm.speculative.drafters.gemma4_assistant.config")

T, WINDOW, DRAFTS = 32, 12, 3
CLUSTERS = {"clusters": 32, "top": 4}


def caches(rows, seed=0):
    """Random keys and values of `rows` positions by kind of layer, as the main model's caches hold them."""
    rng = np.random.default_rng(seed)
    return {kind: tuple(mx.array(rng.standard_normal((1, 1, rows, d)).astype(np.float32) * 0.5) for _ in range(2))
            for kind, d in (("sliding_attention", 64), ("full_attention", 128))}


def token(tensors, scores, row):
    """The token the host picks: `host.cluster_sample`'s reference on the drafter's scores and its row."""
    given = [np.array(scores).reshape(1, -1, 1, 1), np.array(row).reshape(1, -1, 1, 1),
             np.array(tensors[assistant.TABLE]), np.array(tensors[assistant.ORDERING])]
    return int(lowered.cluster_sample(given, CLUSTERS)[0][0])


@pytest.mark.parametrize("rows", [1, 11, 12, 13, 31])
def test_a_round_of_guesses_is_mlx_vlm_s(rows):
    """mlx-vlm reads caches cut to the main model's last row; ours, a cache of the whole capacity behind a mask."""
    config = tiny_assistant(bits=None)
    tensors = assistant_tensors(config)
    ours, theirs = assistant.built(config, tensors), stock.Gemma4AssistantDraftModel(
        stock_config.Gemma4AssistantConfig.from_dict(json.loads(json.dumps(config))))
    ours.load_weights([(k, v) for k, v in tensors.items() if assistant.held(k)], strict=True)
    theirs.load_weights(list(tensors.items()), strict=True)
    rng, kv = np.random.default_rng(rows), caches(rows)
    table = mx.array(rng.standard_normal((1024, 256)).astype(np.float32))
    padded = {kind: tuple(mx.concatenate([x, 1e3 * mx.ones((1, 1, T - rows, x.shape[3]))], axis=2) for x in pair)
              for kind, pair in kv.items()}
    key = np.arange(T)
    masks = {kind: mx.array(np.where((key < rows) & (key > rows - 1 - window), 0, -np.inf).astype(np.float32))[
        None, None, None] for kind, window in (("sliding_attention", WINDOW), ("full_attention", T))}
    h = g = mx.array(rng.standard_normal((1, 1, 256)).astype(np.float32))
    with mx.stream(mx.cpu):
        theirs.set_shared_kv(kv, kv_offset=rows, position=rows - 1)
        last = 7
        for _ in range(DRAFTS):
            e = table[last][None, None]
            h, row = theirs._forward_hidden(mx.concatenate([e, h], axis=-1), kv, mx.array([[rows - 1]]))
            want = int(theirs.masked_embedding.argmax(row, theirs.model.embed_tokens.weight).item())
            g, scores, x = ours(e, g, padded, masks, mx.array(rows - 1))
            for a, b in ((g, h), (x, row)):
                np.testing.assert_allclose(np.array(a), np.array(b), rtol=0, atol=2e-5 * float(mx.abs(b).max()))
            last = token(tensors, scores, x)
            assert last == want


@pytest.fixture(scope="module", params=[("fp32", False), ("bf16", False), ("fp32", True)],
                ids=["fp32", "bf16", "limits"])
def component(request, tmp_path_factory):
    name, limits = request.param
    dtype = {"fp32": mx.float32, "bf16": mx.bfloat16}[name]
    main = write_tiny(tmp_path_factory.mktemp("main"), dtype)
    d = write_assistant(tmp_path_factory.mktemp("drafter"), mx.float32 if name == "fp32" else mx.float16, limits)
    return main, d, authoring.author(main, components={assistant.NAME: d})


def test_the_component_s_record(component):
    main, d, spec = component
    c = spec.component(assistant.NAME)
    assert (c.kind, [(e.name, e.seq_len) for e in c.entry_points]) == ("draft", [("extend", 1), ("draft", 1)])
    assert [(s.layers, s.shape_per_layer, s.window, s.owner) for s in c.states] == [
        ([4], [1, 1, "T", 64], WINDOW, "text"), ([5], [1, 1, "T", 128], None, "text")]
    assert c.cluster_head == authoring.ClusterHead(32, 4, f"assistant.{assistant.TABLE}",
                                                   f"assistant.{assistant.ORDERING}")
    assert c.quantization["overrides"]["model.layers.3.self_attn.q_proj"] == {"bits": 8, "group_size": 64}
    jsonschema.validate(json.loads(spec.dumps()), SCHEMA)
    tensors = weight_store(main, spec, {assistant.NAME: d}).tensors
    assert tuple(tensors[c.cluster_head.ordering][2]) == (1024,) and c.cluster_head.parameter in tensors


@pytest.mark.parametrize("entry", ["extend", "draft"])
def test_the_traced_drafter_replays_bit_for_bit_and_runs_in_the_interpreter(component, entry):
    main, d, spec = component
    model, store = assistant.load_model(d, loaded(main, FAMILY)), weight_store(main, spec, {assistant.NAME: d})
    types = assistant.types(model)
    module, _ = trace_stack(model, FAMILY, spec, 1, T, Weights(store), types, entry=entry, component=assistant.NAME)
    assert ir.verify(module) == []
    assert {(s.name, s.window, s.owner) for s in module.states} == {
        (f"kv_{r}[{b}]", w, "text") for r in "kv" for b, w in ((4, WINDOW), (5, None))}
    read = {w.path for w in module.weights if not w.path.startswith("assistant.")}
    assert read == ({"language_model.model.norm.weight"} if entry == "extend" else set())
    (f,) = [f for f in module.functions if f.entry != "reference"]
    step, rng = assistant.stack_step(model, 1, T, types, entry), np.random.default_rng(3)
    given = [mx.array(rng.standard_normal(x.shape).astype(np.float32) * 0.5).astype(x.dtype) if x.ndim else
             mx.array(20, mx.int32) for _, _, x in step.args]
    for i, (role, *_) in enumerate(step.args):
        if role.endswith("mask"):
            given[i] = mx.where(mx.arange(T) <= 20, 0.0, -mx.inf).astype(given[i].dtype)[None, None, None]
    instance = module.templates[0].instances[0].name
    got = replay.run(module, f.name, {p.value: x for p, x in zip(f.args, given, strict=True)},
                     model_weights(model, module), instance=instance)
    for p, x in zip(f.results, run(step.fn, given, step.params), strict=True):
        assert mx.array_equal(got[p.value], x), p.role
    if types["own"] == mx.float32:                                                     # on the CPU: no TF32
        out = interp.run(module, f.name, {p.value: np.array(x) for p, x in zip(f.args, given, strict=True)},
                         store.bind(module), instance=instance)
        for p, x in zip(f.results, run(step.fn, given, step.params, "cpu"), strict=True):
            np.testing.assert_allclose(out[p.value], np.array(x), rtol=0, atol=2e-5 * float(mx.abs(x).max()))


def test_every_quantization_of_the_drafter_is_authored(tmp_path):
    main = write_tiny(tmp_path)
    for bits in (8, None):
        (tmp_path / str(bits)).mkdir()
        d = write_assistant(tmp_path / str(bits), bits=bits)
        q = authoring.author(main, components={assistant.NAME: d}).component(assistant.NAME).quantization
        assert q is None if bits is None else q["overrides"] == {"masked_embedding.centroids": False}
        assert type(assistant.load(d).pre_projection) is (nn.Linear if bits is None else nn.QuantizedLinear)


def test_other_verify_rows_leave_the_drafter_s_one_row(component):
    """Its extend takes the last accepted row alone, however many rows a verify call takes."""
    main, d, _ = component
    spec = authoring.author(main, components={assistant.NAME: d}, verify=4)
    rows = {c.name: {e.name: e.seq_len for e in c.entry_points} for c in spec.components}
    assert rows == {"text": {"decode": 1, "prefill": 64, "verify": 4, "head": 1},
                    assistant.NAME: {"extend": 1, "draft": 1}}


def test_the_component_names_its_stock_definition():
    assert assistant.DEFINITION == stock.__name__ and ASSISTANT.reference == "mlx-vlm"
