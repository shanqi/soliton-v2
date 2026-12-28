"""The gemma4 guards: the real and tiny configs pass every guard, and for each guard configs that fail it, which the
author stage refuses with the guard's name. Each failing config is one mlx-lm would build into another model, one it
refuses only after authoring, or one that needs a part this package does not have. The same for the vision and assistant
components' checkpoints (vision.py, assistant.py), whose guards see the main checkpoint's config too."""
import copy
import re

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from soliton import authoring
from soliton.authoring import Checkpoint
from soliton.models.gemma4 import ASSISTANT, FAMILY, VISION, assistant, vision
from soliton.models.gemma4.guards import build
from soliton.models.gemma4.limits import LIMITS

from .configs import (
    REAL,
    assistant_tensors,
    real,
    tiny,
    tiny_assistant,
    tiny_pictures,
    vision_tensors,
)


def text(c):
    return c["text_config"]


def rope(c, kind):
    return text(c)["rope_parameters"][kind]


FAILING = {
    "resolves-to-gemma4": [lambda c: c.update(model_type="gemma4_unified_other"),
                           lambda c: text(c).update(model_type="gemma3_text")],
    "layer-types-known": [lambda c: text(c)["layer_types"].__setitem__(3, "linear_attention"),
                          lambda c: text(c)["layer_types"].pop()],
    "shared-kv-has-a-source": [lambda c: text(c).update(num_kv_shared_layers=10),     # no full layer owns a cache
                               lambda c: text(c).update(num_kv_shared_layers=12)],
    "per-layer-embeddings": [lambda c: text(c).update(hidden_size_per_layer_input=0),
                             lambda c: text(c).update(vocab_size_per_layer_input=512)],
    "hidden-activation-gelu": [lambda c: text(c).update(hidden_activation="gelu")],
    "causal-attention": [lambda c: text(c).update(use_bidirectional_attention="all")],
    "no-attention-bias": [lambda c: text(c).update(attention_bias=True)],
    "dense-mlp": [lambda c: text(c).update(enable_moe_block=True, num_experts=8, top_k_experts=2,
                                           moe_intermediate_size=64)],
    "one-kv-head-count": [lambda c: text(c).update(attention_k_eq_v=True),
                          lambda c: text(c).update(num_global_key_value_heads=2)],
    "rope-supported": [lambda c: rope(c, "full_attention").update(rope_type="yarn", factor=4.0),
                       lambda c: rope(c, "sliding_attention").update(rope_type="proportional"),
                       lambda c: rope(c, "sliding_attention").update(partial_rotary_factor=0.5),
                       lambda c: text(c).update(rope_traditional=True)],
    "quantization-understood": [lambda c: c["quantization"].update(bits=3),
                                lambda c: c["quantization"].update(mode="mxfp4"),
                                lambda c: c.pop("quantization") and c.update(quantization_config={"bits": 4})],
    "tied-embeddings": [lambda c: [x.update(tie_word_embeddings=False) for x in (c, text(c))]],
    "components-match-config": [lambda c: c.update(depth_config={"hidden_size": 128}),
                                lambda c: c.pop("text_config")],
    "outer-copies-agree": [lambda c: c.pop("vocab_size"),                  # mlx-lm then builds 262144 tokens
                           lambda c: c.update(tie_word_embeddings=False)],
    "config-keys-accounted": [lambda c: text(c).update(altup_num_heads=2), lambda c: c.update(sliding_window=4096)],
}


def model_tensors(config):
    """The tensors' headers of a checkpoint of `config` as mlx-lm saves it: its model, quantized as the config says,
    built lazily (nothing is evaluated)."""
    model = build(copy.deepcopy(config))
    if q := config.get("quantization"):
        nn.quantize(model, group_size=q["group_size"], bits=q["bits"])
    return {k: ("U32" if v.dtype == mx.uint32 else "BF16", tuple(v.shape)) for k, v in tree_flatten(model.parameters())}


def passed(config, checkpoint=None):
    return authoring.check_guards(FAMILY.name, FAMILY.all_guards(), config, checkpoint)


def refused(config, checkpoint=None):
    with pytest.raises(authoring.GuardError) as err:
        passed(config, checkpoint)
    return [name for name, _ in err.value.problems]


@pytest.mark.parametrize("config", [tiny(), *map(real, REAL)], ids=["tiny", *REAL])
def test_known_configs_pass_every_guard(config):
    assert passed(config) == [g.name for g in FAMILY.all_guards()]


def test_every_guard_has_a_failing_config():
    """`projection-limits-whole` reads the tensors alone: test_limits_are_whole_or_absent."""
    assert {*FAILING, "projection-limits-whole"} == {g.name for g in FAMILY.all_guards()}


@pytest.mark.parametrize("guard, change", [(name, change) for name, changes in FAILING.items() for change in changes])
def test_a_failing_config_is_refused_by_its_guard(guard, change):
    config = tiny()
    change(config)
    assert guard in refused(config)


@pytest.mark.parametrize("hub", [False, True], ids=["mlx-names", "hub-names"])
def test_the_tiny_model_s_own_tensors_pass_every_guard(hub):
    """Under MLX's names, and under the hub's (model.language_model.…), which mlx-lm's sanitize renames; the hub's
    checkpoints also hold projections that sharing blocks never read, and the vision tower."""
    tensors = model_tensors(tiny())
    if hub:
        tensors = {k.replace("language_model.model.", "model.language_model."): v for k, v in tensors.items()}
        tensors["model.language_model.layers.7.self_attn.k_proj.weight"] = ("BF16", (64, 256))
        tensors["model.vision_tower.patch_embedder.weight"] = ("BF16", (64, 256))
    checkpoint = Checkpoint(frozenset({"config.json", "model.safetensors"}), tensors)
    assert passed(tiny(), checkpoint) == [g.name for g in FAMILY.all_guards()]


@pytest.mark.parametrize("edit, message", [
    (lambda t, p: None, None), (lambda t, p: t.pop(f"{p}.output_min"), "and no output_min"),
    (lambda t, p: t.update({f"{p}.input_max": ("BF16", ())}), "input_max has shape [], not [1]"),
    (lambda t, p: t.update({"vision_tower.blocks.0.proj.input_max": ("BF16", ())}), None)],
    ids=["whole", "one-missing", "a-scalar", "another-tower's"])
def test_limits_are_whole_or_absent(edit, message):
    tensors, path = model_tensors(tiny()), "language_model.model.layers.3.mlp.up_proj"
    tensors.update({f"{path}.{limit}": ("BF16", (1,)) for limit in LIMITS})
    edit(tensors, path)
    checkpoint = Checkpoint(frozenset({"config.json", "model.safetensors"}), tensors)
    if message is None:
        assert "projection-limits-whole" in passed(tiny(), checkpoint)
    else:
        assert refused(tiny(), checkpoint) == ["projection-limits-whole"]
        with pytest.raises(authoring.GuardError, match=re.escape(message)):
            passed(tiny(), checkpoint)


@pytest.mark.parametrize("edit", [
    lambda t: t.update({"language_model.lm_head.weight": ("BF16", (1024, 256))}),
    lambda t: [t.pop(k) for k in list(t) if ".embed_tokens." in k]], ids=["a-head-too", "no-table"])
def test_tied_embeddings_are_checked_against_the_tensors(edit):
    tensors = model_tensors(tiny())
    edit(tensors)
    assert refused(tiny(), Checkpoint(frozenset({"config.json", "model.safetensors"}), tensors)) == ["tied-embeddings"]


def with_pictures(**changes):
    """The tiny config with a picture encoder in 8 bits."""
    config = tiny_pictures(**changes)
    config["quantization"].update(bits=8)
    return config


def picture_tensors(config):
    """The tensors' headers of a checkpoint with the picture encoder of `config`."""
    return {k: ("U32" if v.dtype == mx.uint32 else "BF16", tuple(v.shape)) for k, v in vision_tensors(config).items()}


def seen(config, main=None, tensors=None):
    checkpoint = Checkpoint(frozenset({"config.json", "model.safetensors"}),
                            picture_tensors(config) if tensors is None else tensors)
    return authoring.check_guards("gemma4 vision", VISION.all_guards(main or config), config, checkpoint)


def blind(config, main=None, tensors=None):
    with pytest.raises(authoring.GuardError) as err:
        seen(config, main, tensors)
    return [name for name, _ in err.value.problems]


def v(c):
    return c["vision_config"]


TOWER = f"{vision.TOWER}encoder.layers.1."
VISION_FAILING = [               # (guard, a change to the encoder's config, a change to its tensors)
    ("vision-config", lambda c: c.pop("vision_config"), None),
    ("vision-config", lambda c: v(c).update(model_type="siglip"), None),
    ("vision-matches-model", lambda c: text(c).update(hidden_size=512), None),
    ("vision-layout", lambda c: v(c).update(num_key_value_heads=1), None),
    ("vision-layout", lambda c: v(c).update(head_dim=62), None),
    ("vision-layout", lambda c: v(c).update(standardize=True), None),
    ("vision-layout", lambda c: v(c).update(hidden_activation="gelu"), None),
    ("vision-layout", lambda c: v(c).update(attention_bias=True), None),
    ("vision-positions", lambda c: v(c)["rope_parameters"].update(rope_type="yarn"), None),
    ("vision-positions", lambda c: v(c).update(position_embedding_size=23), None),
    ("vision-quantization-understood", lambda c: c["quantization"].update(bits=3), None),
    ("vision-quantization-understood", lambda c: c["quantization"].update(mode="mxfp4"), None),
    ("vision-quantization-understood", lambda c: c.pop("quantization"), None),
    ("vision-tensors", None, lambda t: t.pop(vision.POSITIONS)),
    ("vision-tensors", None, lambda t: t.pop(f"{TOWER}mlp.up_proj.input_min")),
    ("vision-tensors", None, lambda t: t.update({f"{TOWER}mlp.up_proj.linear.bias": ("BF16", (192,))})),
    ("vision-tensors", None, lambda t: t.update({f"{TOWER}input_layernorm.weight": ("BF16", (64,))})),
    ("config-keys-accounted", lambda c: v(c).update(register_tokens=4), None),
]


def test_the_tiny_encoder_passes_every_guard():
    names = [g.name for g in VISION.all_guards(with_pictures())]
    assert seen(with_pictures()) == names == list(dict.fromkeys(names))
    assert seen(with_pictures(use_clipped_linears=False)) == names


def test_every_vision_guard_has_a_failing_config():
    assert {name for name, *_ in VISION_FAILING} == {g.name for g in VISION.all_guards(tiny_pictures())}


@pytest.mark.parametrize("guard, change, edit", VISION_FAILING)
def test_a_failing_encoder_is_refused_by_its_guard(guard, change, edit):
    config = with_pictures()
    tensors = picture_tensors(config)
    if change:
        change(config)
    if edit:
        edit(tensors)
    assert guard in blind(config, tiny_pictures(), tensors)


def test_a_main_checkpoint_without_an_image_token_is_refused():
    main = tiny_pictures()
    del main["image_token_id"]
    assert blind(with_pictures(), main) == ["vision-matches-model"]


def headers(tensors):
    """The tensors' headers of a checkpoint that holds `tensors`."""
    names = {mx.uint32: "U32", mx.int32: "I32"}
    return {k: (names.get(v.dtype, "BF16"), tuple(v.shape)) for k, v in tensors.items()}


def drafts(config, main=None, tensors=None):
    checkpoint = Checkpoint(frozenset({"config.json", "model.safetensors"}),
                            headers(assistant_tensors(config)) if tensors is None else tensors)
    return authoring.check_guards("gemma4 assistant", ASSISTANT.all_guards(main or tiny()), config, checkpoint)


Q = "model.layers.1.self_attn.q_proj"
ASSISTANT_FAILING = [            # (guard, a change to the drafter's config, a change to its tensors)
    ("assistant-checkpoint", lambda c: c.update(model_type="gemma4"), None),
    ("assistant-checkpoint", lambda c: c.pop("text_config"), None),
    ("assistant-layers", lambda c: text(c).update(enable_moe_block=True, num_experts=8, top_k_experts=2,
                                                  moe_intermediate_size=64), None),
    ("assistant-layers", lambda c: text(c).update(hidden_size_per_layer_input=64), None),
    ("assistant-layers", lambda c: text(c).update(num_kv_shared_layers=2), None),
    ("assistant-layers", lambda c: text(c)["layer_types"].pop(), None),
    ("assistant-layers", lambda c: text(c)["layer_types"].__setitem__(1, "linear_attention"), None),
    ("assistant-layers", lambda c: text(c).update(hidden_activation="gelu"), None),
    ("assistant-layers", lambda c: text(c).update(attention_bias=True), None),
    ("assistant-layers", lambda c: text(c).update(use_double_wide_mlp=True), None),
    ("assistant-matches-model", lambda c: c.update(backbone_hidden_size=512), None),
    ("assistant-matches-model", lambda c: text(c).update(vocab_size=2048), None),
    ("assistant-matches-model", lambda c: text(c).update(global_head_dim=64), None),
    ("assistant-matches-model", lambda c: text(c).update(sliding_window=16), None),
    ("assistant-matches-model", lambda c: rope(c, "sliding_attention").update(rope_theta=1e6), None),
    ("assistant-head", lambda c: c.update(use_ordered_embeddings=False), None),
    ("assistant-head", lambda c: c.update(tie_word_embeddings=False), None),
    ("assistant-head", lambda c: c.update(num_centroids=48), None),
    ("assistant-head", lambda c: c.update(centroid_intermediate_top_k=64), None),
    ("assistant-quantization-understood", lambda c: c["quantization"].update(bits=3), None),
    ("assistant-quantization-understood", lambda c: c["quantization"].update(mode="mxfp4"), None),
    ("assistant-quantization-understood", lambda c: c.pop("quantization"), None),
    ("assistant-quantization-understood", lambda c: c.update(quantization_config={"bits": 4}), None),
    ("assistant-tensors", None, lambda t: t.pop(assistant.ORDERING)),
    ("assistant-tensors", None, lambda t: t.pop("model.embed_tokens.scales")),
    ("assistant-tensors", None, lambda t: t.update({f"{Q}.input_min": ("BF16", ())})),
    ("assistant-tensors", None, lambda t: t.update({"lm_head.weight": ("BF16", (1024, 128))})),
    ("assistant-tensors", None, lambda t: t.update({"model.norm.weight": ("BF16", (64,))})),
    ("config-keys-accounted", lambda c: text(c).update(altup_num_heads=2), None),
    ("config-keys-accounted", lambda c: c.update(num_drafters=2), None),
]


def test_the_tiny_drafter_passes_every_guard():
    names = [g.name for g in ASSISTANT.all_guards(tiny())]
    limits = headers(assistant_tensors(tiny_assistant(), limits=True))
    assert drafts(tiny_assistant()) == drafts(tiny_assistant(), tensors=limits) == names == list(dict.fromkeys(names))
    assert drafts(tiny_assistant(bits=None)) == names


def test_every_assistant_guard_has_a_failing_config():
    assert {name for name, *_ in ASSISTANT_FAILING} == {g.name for g in ASSISTANT.all_guards(tiny())}


@pytest.mark.parametrize("guard, change, edit", ASSISTANT_FAILING)
def test_a_failing_drafter_is_refused_by_its_guard(guard, change, edit):
    config = tiny_assistant()
    tensors = headers(assistant_tensors(config))
    if change:
        change(config)
    if edit:
        edit(tensors)
    with pytest.raises(authoring.GuardError) as err:
        drafts(config, None, tensors)
    assert guard in [name for name, _ in err.value.problems]


def test_a_drafter_of_another_model_is_refused():
    """The same drafter beside a main model none of whose full-attention blocks has a cache of its own."""
    main = tiny()
    text(main).update(num_kv_shared_layers=10)
    with pytest.raises(authoring.GuardError, match="no block of the main model has a full_attention KV cache"):
        drafts(tiny_assistant(), main)
