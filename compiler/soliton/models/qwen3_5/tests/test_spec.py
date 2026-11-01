"""The qwen3_5 spec: it validates against the model-spec schema and declares what mlx-lm's model does with the same
config (layer kinds, KV layers, state shapes), for the tiny config and the real ones."""
import json
import pathlib

import jsonschema
import mlx.core as mx
import pytest
from mlx_lm.models import qwen3_5

from soliton import authoring
from soliton.models.qwen3_5 import FAMILY, build_spec

from .configs import REAL, real, tiny

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[5] / "schemas" / "soliton-model-spec.v1.schema.json")
                    .read_text())


def authored(config, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(config))
    return authoring.author(tmp_path)


@pytest.mark.parametrize("name", REAL)
def test_real_configs_author_into_valid_specs(name, tmp_path):
    spec = authored(real(name), tmp_path)
    jsonschema.validate(spec.to_dict(), SCHEMA)
    assert spec.family == "qwen3_5" and spec.guards == [g.name for g in FAMILY.all_guards()]


def test_the_27b_spec():
    text = build_spec(real("qwen3.8-27b-4bit")).component("text")
    assert text.block_schedule == {"pattern": ["linear", "linear", "linear", "full"], "repeat": 16}
    assert {s.kind: s.shape_per_layer for s in text.states} == {"kv": [1, 4, "T", 256], "conv": [1, 3, 10240],
                                                                "recurrent": [1, 48, 128, 128]}
    assert text.states[0].layers == list(range(3, 64, 4))
    assert text.dims["rotary_dims"] == 64 and text.dims["linear_value_heads"] == 48


def test_the_spec_declares_what_mlx_lm_builds():
    config = tiny()
    spec = build_spec(config).component("text")
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
    layers = model.language_model.model.layers
    kinds = ["linear" if layer.is_linear else "full" for layer in layers]
    assert kinds == spec.block_schedule["pattern"] * spec.block_schedule["repeat"]
    cache = model.make_cache()
    with mx.stream(mx.cpu):
        mx.eval(model(mx.array([[1, 2, 3, 4, 5]]), cache=cache))
    shapes = {s.kind: s.shape_per_layer for s in spec.states}
    kv_layers = next(s.layers for s in spec.states if s.kind == "kv")
    for i, (kind, c) in enumerate(zip(kinds, cache, strict=True)):
        if kind == "full":
            assert i in kv_layers
            b, h, length, d = c.keys.shape
            assert [b, h, d] == [shapes["kv"][0], shapes["kv"][1], shapes["kv"][3]] and length >= 5
        else:
            assert list(c[0].shape) == shapes["conv"] and list(c[1].shape) == shapes["recurrent"]


def test_quantization_and_fidelity_modes():
    config = tiny()
    config["quantization"] |= {"language_model.model.embed_tokens": False, "language_model.lm_head": {"bits": 8,
                                                                                                    "group_size": 64}}
    spec = build_spec(config)
    assert spec.quantization == {"mode": "affine", "bits": 4, "group_size": 64,
                                 "overrides": {"language_model.model.embed_tokens": False,
                                               "language_model.lm_head": {"bits": 8, "group_size": 64}}}
    assert spec.fidelity_modes == ["exact", "fp16"]
    del config["quantization"]
    unquantized = build_spec(config)
    assert unquantized.quantization is None and unquantized.fidelity_modes == ["fp16"]


def test_the_source_comes_from_a_hub_snapshot_path(tmp_path):
    snapshot = tmp_path / "models--mlx-community--Qwen3.8-27B-4bit" / "snapshots" / ("ab" * 20)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps(real("qwen3.8-27b-4bit")))
    spec = authoring.author(snapshot)
    assert spec.source["repo"] == "mlx-community/Qwen3.8-27B-4bit" and spec.source["revision"] == "ab" * 20
    assert spec.config_keys["ignored"] and "hidden_size" in spec.config_keys["consumed"]
