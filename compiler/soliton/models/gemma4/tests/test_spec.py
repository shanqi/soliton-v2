"""The gemma4 spec: it validates against the model-spec schema and declares what mlx-lm builds with the same config
(layer kinds, which layers own a KV cache and which one the others read, state shapes, dimensions), for the tiny
config, quantized tiny checkpoints and the real config."""
import json
import pathlib

import jsonschema
import mlx.core as mx
import pytest

from soliton import authoring
from soliton.authoring import Checkpoint
from soliton.models.gemma4 import FAMILY, build_spec
from soliton.models.gemma4.guards import block_kinds, build, effective, kv_source

from .configs import REAL, real, tiny, write_tiny

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[5] / "schemas" / "soliton-model-spec.v1.schema.json")
                    .read_text())


@pytest.mark.parametrize("name", REAL)
def test_real_configs_author_into_valid_specs(name, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(real(name)))
    spec = authoring.author(tmp_path)
    jsonschema.validate(json.loads(spec.dumps()), SCHEMA)
    assert spec.family == "gemma4" and spec.guards == [g.name for g in FAMILY.all_guards()]


def test_the_e2b_spec():
    """Seven periods of four sliding-window layers and a full one; the first three own KV caches, and the others read
    layer 13's or layer 14's."""
    spec = build_spec(real("gemma-4-e2b-it"), Checkpoint())
    text = spec.component("text")
    kinds = text.block_schedule["pattern"] * text.block_schedule["repeat"]
    assert kinds == (["sliding"] * 4 + ["full"]) * 3 + (["sliding_shared"] * 4 + ["full_shared"]) * 4
    sliding, full = text.states
    assert (sliding.layers, sliding.shape_per_layer, sliding.window) == (
        [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13], [1, 1, "T", 256], 512)
    assert (full.layers, full.shape_per_layer, full.window) == ([4, 9, 14], [1, 1, "T", 512], None)
    assert set(kv_source(effective(real("gemma-4-e2b-it"))).items()) == {
        (i, 14 if i % 5 == 4 else 13) for i in range(15, 35)}
    tokens, layers = spec.host_tables
    assert (tokens.rows, tokens.columns, tokens.scale) == ("hidden", None, 1536 ** 0.5)
    assert (layers.rows, layers.columns, layers.scale) == ("layer_embeddings", 256, 16.0)
    assert tokens.placeholders == [{"token": 258880}] and layers.placeholders == [{"token": 258880, "reads": 0}]
    outside = {**real("gemma-4-e2b-it"), "image_token_id": 262144}        # no row of the tables: not a token they read
    assert all(t.placeholders == [] for t in build_spec(outside, Checkpoint()).host_tables)


def test_the_spec_declares_what_mlx_lm_builds():
    config = tiny()
    spec = build_spec(config, Checkpoint()).component("text")
    mx.random.seed(0)
    text = build(config).language_model.model
    kinds = ["sliding" if layer.self_attn.is_sliding else "full" for layer in text.layers]
    kinds = [k + ("" if layer.self_attn.has_kv else "_shared") for k, layer in zip(kinds, text.layers, strict=True)]
    assert kinds == spec.block_schedule["pattern"] == block_kinds(effective(config))
    assert {i: s for i, s in enumerate(text.previous_kvs) if s != i} == kv_source(effective(config))
    d, first, full = spec.dims, text.layers[0].self_attn, text.layers[2].self_attn
    assert (d["hidden"], d["layers"], d["vocab"]) == (256, len(text.layers), text.embed_tokens.weight.shape[0])
    assert (d["attention_heads"], d["kv_heads"], d["head_dim"], d["full_head_dim"]) == (
        first.n_heads, first.n_kv_heads, first.head_dim, full.head_dim)
    assert d["intermediate"] == text.layers[0].mlp.gate_proj.weight.shape[0]
    assert (d["layer_input"], d["sliding_window"]) == (text.hidden_size_per_layer_input, text.window_size)
    cache = build(config).make_cache()
    model = build(config)
    with mx.stream(mx.cpu):
        mx.eval(model(mx.array([[1, 2, 3, 4, 5]]), cache=cache))
    owners = {i: s for s in spec.states for i in s.layers}
    assert sorted(owners) == list(range(len(cache))) and d["kv_layers"] == len(cache)
    for i, c in enumerate(cache):
        b, h, _, dim = c.keys.shape
        assert [b, h, "T", dim] == owners[i].shape_per_layer
        assert getattr(c, "max_size", None) == owners[i].window


def test_a_table_s_scale_is_the_number_mlx_lm_multiplies_by(tmp_path):
    """mlx-lm multiplies the embeddings by √hidden rounded to their dtype: 39.25 for 1536 in bfloat16."""
    config = real("gemma-4-e2b-it")
    name = "language_model.model.embed_tokens.weight"
    for dtype, scale in (("BF16", 39.25), ("F16", 39.1875), ("F32", pytest.approx(1536 ** 0.5))):
        checkpoint = Checkpoint(frozenset({"model.safetensors"}), {name: (dtype, (262144, 1536))})
        assert build_spec(config, checkpoint).host_tables[0].scale == scale
    quantized = {name: ("U32", (262144, 192)), name.replace("weight", "scales"): ("BF16", (262144, 24))}
    assert build_spec(config, Checkpoint(frozenset(), quantized)).host_tables[0].scale == 39.25


def test_layers_quantized_unlike_the_config_s_default_are_recorded(tmp_path):
    eight, plain = "language_model.model.layers.1.mlp.down_proj", "language_model.model.layers.7.mlp.up_proj"
    write_tiny(tmp_path, predicate=lambda p, m: {"group_size": 64, "bits": 8} if p == eight else
               False if p == plain else hasattr(m, "to_quantized"))
    spec = authoring.author(tmp_path)
    assert spec.quantization == {"mode": "affine", "bits": 4, "group_size": 64,
                                 "overrides": {eight: {"bits": 8, "group_size": 64}, plain: False}}
