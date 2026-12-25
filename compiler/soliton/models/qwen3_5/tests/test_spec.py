"""The qwen3_5 spec: it validates against the model-spec schema and declares what mlx-lm builds with the same config
(layer kinds, KV layers, state shapes, dimensions) and loads from the same tensors (each layer's quantization), for
the tiny config, quantized tiny checkpoints and the real configs."""
import json
import pathlib

import jsonschema
import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5
from mlx_lm.utils import load_model

from soliton import authoring
from soliton.authoring import Checkpoint
from soliton.models.qwen3_5 import FAMILY, SUPPORT, build_spec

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
    text = build_spec(real("qwen3.8-27b-4bit"), Checkpoint()).component("text")
    assert text.block_schedule == {"pattern": ["linear", "linear", "linear", "full"], "repeat": 16}
    assert {s.kind: s.shape_per_layer for s in text.states} == {"kv": [1, 4, "T", 256], "conv": [1, 3, 10240],
                                                                "recurrent": [1, 48, 128, 128]}
    assert text.states[0].layers == list(range(3, 64, 4))
    assert text.dims["rotary_dims"] == 64 and text.dims["linear_value_heads"] == 48


def test_the_0_8b_spec():
    """The ladder's second rung (EXP-0037): six periods of three DeltaNet layers and one attention layer, DeltaNet heads
    1:1 (16 key, 16 value), two KV heads of 256."""
    text = build_spec(real("qwen3.5-0.8b-4bit"), Checkpoint()).component("text")
    assert text.block_schedule == {"pattern": ["linear", "linear", "linear", "full"], "repeat": 6}
    assert {s.kind: s.shape_per_layer for s in text.states} == {"kv": [1, 2, "T", 256], "conv": [1, 3, 6144],
                                                                "recurrent": [1, 16, 128, 128]}
    assert text.states[0].layers == list(range(3, 24, 4))
    assert text.dims["rotary_dims"] == 64 and text.dims["linear_value_heads"] == text.dims["linear_key_heads"] == 16


def test_the_9b_spec():
    """The ladder's third rung (EXP-0060): eight periods of three DeltaNet layers and one attention layer, two DeltaNet
    value heads per key head (32 over 16), four KV heads of 256, and an LM head of its own (the text config leaves
    tie_word_embeddings at mlx-lm's default, false)."""
    config = real("qwen3.5-9b-4bit")
    text = build_spec(config, Checkpoint()).component("text")
    assert text.block_schedule == {"pattern": ["linear", "linear", "linear", "full"], "repeat": 8}
    assert {s.kind: s.shape_per_layer for s in text.states} == {"kv": [1, 4, "T", 256], "conv": [1, 3, 8192],
                                                                "recurrent": [1, 32, 128, 128]}
    assert text.states[0].layers == list(range(3, 32, 4))
    assert text.dims["rotary_dims"] == 64
    assert (text.dims["linear_value_heads"], text.dims["linear_key_heads"]) == (32, 16)
    assert (text.dims["hidden"], text.dims["intermediate"], text.dims["vocab"]) == (4096, 12288, 248320)
    assert qwen3_5.TextModelArgs.from_dict(config["text_config"]).tie_word_embeddings is False


@pytest.mark.parametrize("text", [{}, {"linear_num_key_heads": 2, "linear_num_value_heads": 4},
                                  {"num_hidden_layers": 32,
                                   "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8}],
                         ids=["tiny", "two-value-heads-per-key-head", "eight-periods"])
def test_the_spec_declares_what_mlx_lm_builds(text):
    """The tiny config, and with Qwen3.5-9B's 2:1 DeltaNet heads and its eight superblocks at the tiny widths."""
    config = tiny()
    config["text_config"].update(text)
    spec = build_spec(config, Checkpoint()).component("text")
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
    layers = model.language_model.model.layers
    kinds = ["linear" if layer.is_linear else "full" for layer in layers]
    assert kinds == spec.block_schedule["pattern"] * spec.block_schedule["repeat"]
    attn, deltanet = layers[3].self_attn, layers[0].linear_attn
    d = spec.dims
    assert (d["hidden"], d["layers"], d["vocab"]) == (model.args.text_config["hidden_size"], len(layers),
                                                      model.language_model.model.embed_tokens.weight.shape[0])
    assert (d["attention_heads"], d["kv_heads"], d["head_dim"], d["rotary_dims"]) == (
        attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim, attn.rope.dims)
    assert (d["linear_value_heads"], d["linear_key_heads"], d["linear_key_head_dim"], d["linear_value_head_dim"],
            d["conv_kernel"]) == (deltanet.num_v_heads, deltanet.num_k_heads, deltanet.head_k_dim, deltanet.head_v_dim,
                                  deltanet.conv_kernel_size)
    assert d["intermediate"] == layers[0].mlp.gate_proj.weight.shape[0]
    cache = model.make_cache()
    with mx.stream(mx.cpu):
        mx.eval(model(mx.array([[1, 2, 3, 4, 5]]), cache=cache))
    shapes = {s.kind: s.shape_per_layer for s in spec.states}     # Soliton stores states in fp16, mlx-lm in fp32
    kv_layers = next(s.layers for s in spec.states if s.kind == "kv")
    for i, (kind, c) in enumerate(zip(kinds, cache, strict=True)):
        if kind == "full":
            assert i in kv_layers
            b, h, length, dim = c.keys.shape
            assert [b, h, dim] == [shapes["kv"][0], shapes["kv"][1], shapes["kv"][3]] and length >= 5
        else:
            assert list(c[0].shape) == shapes["conv"] and list(c[1].shape) == shapes["recurrent"]


def test_a_text_level_rope_factor_mlx_lm_uses_sets_the_rotary_dims():
    config = tiny()
    config["text_config"]["rope_parameters"] = None
    config["text_config"]["partial_rotary_factor"] = 0.5
    assert build_spec(config, Checkpoint()).component("text").dims["rotary_dims"] == 32


def hub_name(name):
    """A tensor's name as a Hugging Face checkpoint stores it, before mlx-lm's sanitize renames it."""
    return name.replace("language_model.model.", "model.language_model.").replace("language_model.lm_head", "lm_head")


def write_checkpoint(directory, config, predicate, names=lambda n: n):
    """A random tiny model quantized layer by layer with `predicate`, saved (under `names`) with its config."""
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
    nn.quantize(model, group_size=64, bits=4, class_predicate=predicate)
    weights = {names(k): v for k, v in tree_flatten(model.parameters())}
    mx.save_safetensors(str(directory / "model.safetensors"), weights)
    (directory / "config.json").write_text(json.dumps(config))
    return model


EIGHT_BIT = "language_model.model.layers.1.mlp.down_proj"


PLAIN = "language_model.model.layers.2.mlp.up_proj"


@pytest.mark.parametrize("names", [lambda n: n, hub_name], ids=["mlx-names", "hub-names"])
def test_layers_quantized_unlike_the_config_s_default_are_recorded(tmp_path, names):
    """An 8-bit layer and an unquantized one the config does not list, under MLX's names or the hub's (which mlx-lm's
    sanitize renames): the spec records what mlx-lm's loader builds."""
    config = tiny()
    write_checkpoint(tmp_path, config, lambda p, m: {"group_size": 64, "bits": 8} if p == EIGHT_BIT else
                     False if p == PLAIN else hasattr(m, "to_quantized"), names)
    spec = authoring.author(tmp_path)
    assert spec.quantization == {"mode": "affine", "bits": 4, "group_size": 64,
                                 "overrides": {EIGHT_BIT: {"bits": 8, "group_size": 64}, PLAIN: False}}
    loaded = dict(load_model(tmp_path, lazy=True)[0].named_modules())   # mlx-lm agrees, layer by layer
    assert (loaded[EIGHT_BIT].bits, loaded[EIGHT_BIT].group_size) == (8, 64)
    assert type(loaded[PLAIN]) is nn.Linear


@pytest.mark.parametrize("names", [lambda n: n, hub_name], ids=["mlx-names", "hub-names"])
def test_a_layer_in_a_format_soliton_does_not_read_is_refused(tmp_path, names):
    config = tiny()
    write_checkpoint(tmp_path, config, lambda p, m: {"group_size": 32, "bits": 4, "mode": "mxfp4"} if p == EIGHT_BIT
                     else hasattr(m, "to_quantized"), names)
    with pytest.raises(authoring.GuardError, match="quantization-understood.*mxfp4"):
        authoring.author(tmp_path)


def test_quantization_and_fidelity_modes():
    config = tiny()
    config["quantization"] |= {"language_model.model.embed_tokens": False, "language_model.lm_head": {"bits": 8,
                                                                                                    "group_size": 64}}
    spec = build_spec(config, Checkpoint())
    assert spec.quantization == {"mode": "affine", "bits": 4, "group_size": 64,
                                 "overrides": {"language_model.lm_head": {"bits": 8, "group_size": 64},
                                               "language_model.model.embed_tokens": False}}
    assert spec.fidelity_modes == ["exact", "fp16"]
    del config["quantization"]
    unquantized = build_spec(config, Checkpoint())
    assert unquantized.quantization is None and unquantized.fidelity_modes == ["fp16"]


def test_the_source_comes_from_a_hub_snapshot_path(tmp_path):
    snapshot = tmp_path / "models--mlx-community--Qwen3.8-27B-4bit" / "snapshots" / ("ab" * 20)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps(real("qwen3.8-27b-4bit")))
    spec = authoring.author(snapshot)
    assert spec.source["repo"] == "mlx-community/Qwen3.8-27B-4bit" and spec.source["revision"] == "ab" * 20
    assert "text_config.hidden_size" in spec.config_keys["consumed"] and "architectures" in spec.config_keys["consumed"]
    assert "text_config.layer_types" in spec.config_keys["ignored"]


def test_the_readmes_rungs_are_the_support_matrixs():
    """The README gives the rungs' state "as this package records it": every rung it names has a row of the support
    matrix, and the two agree on whether the checkpoint is converted."""
    readme = (pathlib.Path(__file__).resolve().parents[5] / "README.md").read_text(encoding="utf-8")
    table = readme.split("| Rung | State |\n|---|---|\n", 1)[1].split("\n\n", 1)[0]
    rungs = dict(line.strip("|").split("|", 1) for line in table.splitlines())
    assert len(rungs) == 4
    for rung, state in rungs.items():
        (status,) = [status for checkpoint, _, _, status in SUPPORT if checkpoint.startswith(rung.strip())]
        assert state.strip().startswith(("converted", "converts")) == status.startswith("exact: converted"), rung
