"""The qwen3_5 guards: the real and tiny configs pass every guard, and for each guard configs that fail it, which the
author stage refuses with the guard's name. Each failing config is one mlx-lm would build into another model."""
import pytest

from soliton import authoring
from soliton.authoring import Checkpoint
from soliton.models.qwen3_5 import FAMILY

from .configs import REAL, real, tiny


def text(c):
    return c["text_config"]


def flat(c):
    """The tiny config as a text-only checkpoint: its text settings at the top level."""
    t = c.pop("text_config")
    c.update({k: v for k, v in t.items() if k != "model_type"})


FAILING = {
    "resolves-to-qwen3-5": lambda c: c.update(model_type="qwen3_5_moe"),
    "layer-types-match-interval": lambda c: text(c)["layer_types"].reverse(),
    "both-layer-kinds": lambda c: text(c).update(num_hidden_layers=3, layer_types=["linear_attention"] * 3),
    "output-gate-swish": lambda c: text(c).update(output_gate_type="sigmoid"),
    "hidden-act-silu": lambda c: text(c).update(hidden_act="gelu"),
    "dense-mlp": lambda c: text(c).update(num_experts=8, num_experts_per_tok=2),
    "rope-supported": lambda c: text(c)["rope_parameters"].update(rope_type="yarn", factor=4.0),
    "quantization-understood": lambda c: c["quantization"].update(bits=3),
    "components-match-config": lambda c: c.update(audio_config={"hidden_size": 128}),
    "outer-copies-agree": lambda c: c.update(tie_word_embeddings=True),
    "config-keys-accounted": lambda c: text(c).update(sliding_window=4096),
}
MORE_FAILING = [
    ("both-layer-kinds", lambda c: text(c).update(full_attention_interval=1, layer_types=["full_attention"] * 4)),
    ("output-gate-swish", lambda c: text(c).update(attn_output_gate=False)),
    ("rope-supported", lambda c: text(c).update(rope_parameters=None, rope_scaling={"type": "yarn", "factor": 4})),
    ("rope-supported", lambda c: text(c).update(rope_parameters={"rope_type": "default"}, rope_theta=1e7)),
    ("rope-supported", lambda c: text(c).update(partial_rotary_factor=0.5)),
    ("quantization-understood", lambda c: c["quantization"].update(mode="mxfp4")),
    ("quantization-understood", lambda c: c.update(quantization_config={"group_size": 32, "bits": 4})),
    ("quantization-understood", lambda c: c.pop("quantization") and c.update(quantization_config={
        "quant_method": "mxfp4"})),
    ("quantization-understood", lambda c: c.pop("quantization") and text(c).update(quantization_config={
        "quant_method": "awq", "bits": 4, "group_size": 128})),
    ("quantization-understood", lambda c: c["quantization"].update({"language_model.lm_head": {"bits": 6,
                                                                                              "group_size": 64}})),
    ("components-match-config", lambda c: c.pop("text_config")),
    ("outer-copies-agree", lambda c: c.update(hidden_size=999)),
    ("config-keys-accounted", lambda c: c.update(sliding_window=4096)),
    ("config-keys-accounted", lambda c: flat(c) or c.update(head_bias=True)),
]


def passed(config, checkpoint=None):
    return authoring.check_guards(FAMILY.name, FAMILY.all_guards(), config, checkpoint)


def refused(config, checkpoint=None):
    with pytest.raises(authoring.GuardError) as err:
        passed(config, checkpoint)
    return [name for name, _ in err.value.problems]


@pytest.mark.parametrize("config", [tiny(), *map(real, REAL)], ids=["tiny", *REAL])
def test_known_configs_pass_every_guard(config):
    assert passed(config) == [g.name for g in FAMILY.all_guards()]


@pytest.mark.parametrize("change", [
    lambda c: text(c).update(rope_scaling=None),                                       # unset beside rope_parameters
    lambda c: c.update(rope_parameters=dict(text(c)["rope_parameters"])),               # an exact outer copy
    lambda c: text(c).update(head_dim=None) or c.update(head_dim=None),                 # derived, at both levels
    lambda c: c.update(head_dim=text(c)["hidden_size"] // text(c)["num_attention_heads"]) or text(c).pop("head_dim"),
], ids=["text-rope-scaling-null", "outer-rope-copy", "head-dim-null", "outer-head-dim-derived"])
def test_settings_mlx_lm_reads_the_same_are_not_refused(change):
    config = tiny()
    change(config)
    assert passed(config) == [g.name for g in FAMILY.all_guards()]


def test_a_text_only_checkpoint_passes_too():
    config = tiny()
    flat(config)
    assert passed(config) == [g.name for g in FAMILY.all_guards()]


def test_every_guard_has_a_failing_config():
    assert set(FAILING) == {g.name for g in FAMILY.all_guards()}


@pytest.mark.parametrize("guard, change", [*FAILING.items(), *MORE_FAILING])
def test_a_failing_config_is_refused_by_its_guard(guard, change):
    config = tiny()
    change(config)
    assert guard in refused(config)


def test_quantization_files_and_tensors_are_checked():
    config = tiny()
    del config["quantization"]
    assert "quantization-understood" in refused(config, Checkpoint(frozenset({"config.json", "hf_quant_config.json"})))
    assert "quantization-understood" in refused(config, Checkpoint(tensors={"x.scales": ("BF16", (4, 1))}))


def test_a_config_a_guard_cannot_read_fails_it():
    config = tiny()
    text(config).update(head_dim=None, num_attention_heads=0)          # mlx-lm derives head_dim by dividing by 0
    problems = refused(config)
    assert "dense-mlp" in problems and "rope-supported" in problems
