"""The qwen3_5 guards: the real and tiny configs pass every guard, and for each guard a config that fails it, which
the author stage refuses with the guard's name."""
import pytest

from soliton import authoring
from soliton.models.qwen3_5 import FAMILY

from .configs import REAL, real, tiny


def text(c):
    return c["text_config"]


FAILING = {
    "layer-types-match-interval": lambda c: text(c)["layer_types"].reverse(),
    "output-gate-swish": lambda c: text(c).update(output_gate_type="sigmoid"),
    "hidden-act-silu": lambda c: text(c).update(hidden_act="gelu"),
    "dense-mlp": lambda c: text(c).update(num_experts=8, num_experts_per_tok=2),
    "rope-supported": lambda c: text(c)["rope_parameters"].update(rope_type="yarn", factor=4.0),
    "quantization-understood": lambda c: c["quantization"].update(bits=3),
    "components-match-config": lambda c: c.update(audio_config={"hidden_size": 128}),
    "config-keys-accounted": lambda c: text(c).update(sliding_window=4096),
}
MORE_FAILING = [
    ("output-gate-swish", lambda c: text(c).update(attn_output_gate=False)),
    ("quantization-understood", lambda c: c["quantization"].update(mode="mxfp4")),
    ("quantization-understood", lambda c: c.update(quantization_config={"group_size": 32, "bits": 4})),
    ("quantization-understood", lambda c: c["quantization"].update({"language_model.lm_head": {"bits": 6,
                                                                                              "group_size": 64}})),
    ("components-match-config", lambda c: c.pop("text_config") and c.update(hidden_size=256)),
]


@pytest.mark.parametrize("config", [tiny(), *map(real, REAL)], ids=["tiny", *REAL])
def test_known_configs_pass_every_guard(config):
    assert authoring.check_guards(FAMILY.name, FAMILY.all_guards(), config) == [g.name for g in FAMILY.all_guards()]


def test_every_guard_has_a_failing_config():
    assert set(FAILING) == {g.name for g in FAMILY.all_guards()}


@pytest.mark.parametrize("guard, change", [*FAILING.items(), *MORE_FAILING])
def test_a_failing_config_is_refused_by_its_guard(guard, change, tmp_path):
    config = tiny()
    change(config)
    with pytest.raises(authoring.GuardError) as err:
        authoring.check_guards(FAMILY.name, FAMILY.all_guards(), config)
    assert guard in [name for name, _ in err.value.problems], err.value.problems
