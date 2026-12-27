"""Guards of the gemma4 family (03-model-packages.md). mlx-lm's gemma4 hard-codes the tanh-approximated GELU, attends
causally whatever use_bidirectional_attention says, ignores attention_bias, and takes the text model's vocabulary from
the outer level of the config (262144 when it has none), over text_config's own. This package converts the layout of
E2B: dense layers, per-layer token embeddings, tied embeddings and one KV head count. These guards refuse a checkpoint
that would silently convert into another model, or that needs a part the package does not have. Every check reads the
settings as mlx-lm derives them (effective())."""
import copy
import dataclasses

from mlx_lm.models import gemma4, gemma4_text

from soliton.authoring import ConfigKeys, Guard
from soliton.models import loading

from .limits import LIMITS, split

FAMILY_MODULE = "gemma4"
KINDS = {"sliding_attention": "sliding", "full_attention": "full"}
ROPE_TYPES = {"sliding_attention": ("default", "linear"), "full_attention": ("default", "linear", "proportional")}
COMPONENT_KEYS = ("text_config", "vision_config", "audio_config")
SETTINGS_KEYS = ("quantization_config", "generation_config")
TEXT_FIELDS = frozenset(f.name for f in dataclasses.fields(gemma4_text.ModelArgs))
TABLE = "language_model.model.embed_tokens.weight"

HOST = {"bos_token_id": "a tokenizer setting (host stage)", "eos_token_id": "a tokenizer setting (host stage)"}
TRAINING = {"attention_dropout": "training only", "initializer_range": "training only"}
STORAGE = {"dtype": "the checkpoint's storage dtype; the weight store reads each tensor's own",
           "torch_dtype": "the checkpoint's storage dtype; the weight store reads each tensor's own"}
QUANTIZATION = {"quantization_config": "read only without quantization: guard quantization-understood refuses it "
                                       "alone and compares it with quantization"}
OTHER = "a vision or audio component's, not converted (guard components-match-config)"
TEXT = ConfigKeys(consumed=TEXT_FIELDS, ignored={
    **HOST, **TRAINING, **STORAGE, **QUANTIZATION,
    "hidden_activation": "checked by guard hidden-activation-gelu",
    "use_bidirectional_attention": "checked by guard causal-attention",
    "attention_bias": "checked by guard no-attention-bias",
    "expert_intermediate_size": "a mixture-of-experts setting; guard dense-mlp refuses mixture of experts",
    "use_cache": "a run-time flag of other implementations"})
OUTER = ConfigKeys(consumed=frozenset({"model_type", "text_config", "quantization", "architectures", "vocab_size",
                                       "image_token_id"}),
                   ignored={
    **HOST, **TRAINING, **STORAGE, **QUANTIZATION,
    "tie_word_embeddings": "a copy of the text_config value; guard outer-copies-agree compares them",
    "pad_token_id": "a tokenizer setting (host stage)",
    "transformers_version": "provenance only", "do_sample": "a sampling default (host stage)",
    "temperature": "a sampling default (host stage)", "top_k": "a sampling default (host stage)",
    "top_p": "a sampling default (host stage)", "generation_config": "sampling defaults (host stage)",
    **dict.fromkeys(("vision_config", "audio_config", "audio_token_id", "boa_token_id", "boi_token_id",
                     "eoa_token_id", "eoa_token_index", "eoi_token_id", "video_token_id",
                     "vision_soft_tokens_per_image"), OTHER)})


def text(config):
    """The text model's config."""
    return config["text_config"]


def effective(config):
    """The text settings as mlx-lm builds them: its wrapper's arguments, which put the outer vocabulary over
    text_config's and default the head counts, then the text model's, with its defaults."""
    outer = gemma4.ModelArgs.from_dict(copy.deepcopy(config))
    return gemma4_text.ModelArgs.from_dict(outer.text_config)


def config_levels(config):
    """The levels of the config mlx-lm reads, with their keys: the wrapper and text_config."""
    return [("", config, OUTER), ("text_config.", text(config), TEXT)]


def build(config):
    """mlx-lm's model for the config."""
    return gemma4.Model(gemma4.ModelArgs.from_dict(copy.deepcopy(config)))


def kv_layers(a):
    """The number of blocks with a KV cache of their own; the others read one of these."""
    return a.num_hidden_layers - a.num_kv_shared_layers


def kv_source(a):
    """{block: the block whose KV cache it reads} for the blocks without their own: the last with one of its kind."""
    own = kv_layers(a)
    last = {kind: i for i, kind in enumerate(a.layer_types[:own])}
    return {i: last[a.layer_types[i]] for i in range(own, a.num_hidden_layers)}


def block_kinds(a):
    """Each block's kind: the span of its attention, and `_shared` when it reads another block's KV cache."""
    own = kv_layers(a)
    return [KINDS[kind] + ("" if i < own else "_shared") for i, kind in enumerate(a.layer_types)]


def resolves(config, checkpoint):
    """mlx-lm picks its module by model_type, remapped by architecture or by name; it must be gemma4, whose text
    model is gemma4_text."""
    module = loading.module_of(config)
    if module != FAMILY_MODULE:
        return f"mlx-lm builds this config with mlx_lm.models.{module}"
    if text(config).get("model_type", "gemma4_text") != "gemma4_text":
        return f"text_config is a {text(config)['model_type']}; mlx-lm builds it as a gemma4_text"
    return None


def layer_types(config, checkpoint):
    a = effective(config)
    unknown = sorted(set(a.layer_types) - set(KINDS))
    if unknown:
        return f"layer types {', '.join(unknown)} (known: {', '.join(KINDS)})"
    if len(a.layer_types) != a.num_hidden_layers:
        return f"{len(a.layer_types)} layer types for {a.num_hidden_layers} layers"
    return None


def shared_layers(config, checkpoint):
    """A block without a KV cache of its own reads the last one of its kind: there must be one."""
    a = effective(config)
    own = kv_layers(a)
    if not 0 < own <= a.num_hidden_layers:
        return f"{a.num_kv_shared_layers} of {a.num_hidden_layers} layers share a KV cache"
    missing = sorted(set(a.layer_types[own:]) - set(a.layer_types[:own]))
    return f"no {', '.join(missing)} layer has a KV cache for the later ones to share" if missing else None


def layer_inputs(config, checkpoint):
    """Every block gates a part of the per-layer embeddings, a row for every token the text model reads."""
    a = effective(config)
    if not a.hidden_size_per_layer_input:
        return "no per-layer token embeddings (hidden_size_per_layer_input): a layout this package does not have"
    if a.vocab_size_per_layer_input != a.vocab_size:
        return (f"per-layer embeddings for {a.vocab_size_per_layer_input} tokens; the text model's vocabulary is "
                f"{a.vocab_size}")
    return None


def hidden_activation(config, checkpoint):
    act = text(config).get("hidden_activation", "gelu_pytorch_tanh")
    return None if act == "gelu_pytorch_tanh" else (f"hidden_activation is {act!r}; mlx-lm computes the "
                                                    "tanh-approximated GELU")


def causal(config, checkpoint):
    wanted = text(config).get("use_bidirectional_attention")
    return None if not wanted else f"use_bidirectional_attention is {wanted!r}; mlx-lm attends causally"


def attention_bias(config, checkpoint):
    return "attention_bias is true; mlx-lm's projections have no bias" if text(config).get("attention_bias") else None


def dense(config, checkpoint):
    a = effective(config)
    return "enable_moe_block: mixture-of-experts layers are not supported" if a.enable_moe_block else None


def kv_heads(config, checkpoint):
    """One KV head count and separate keys and values, in every block."""
    a = effective(config)
    if a.attention_k_eq_v:
        return "attention_k_eq_v: keys that are the values too are not supported"
    if a.num_global_key_value_heads not in (None, a.num_key_value_heads):
        return f"{a.num_global_key_value_heads} KV heads in full attention, {a.num_key_value_heads} in the others"
    return None


def rope(config, checkpoint):
    """The rotary embeddings mlx-lm builds for each kind of layer: one whose frequencies do not change with the
    position."""
    a = effective(config)
    if a.rope_traditional:
        return "rope_traditional: rotations of adjacent pairs are not supported"
    for kind, types in ROPE_TYPES.items():
        settings = a.rope_parameters.get(kind, {})
        found = settings.get("type") or settings.get("rope_type", "default")
        if found not in types:
            return f"{kind} has rope type {found!r}, not one of {', '.join(types)}"
        if found == "default" and settings.get("partial_rotary_factor", 1.0) != 1.0:
            return f"{kind} has a partial_rotary_factor, which mlx-lm's default rope ignores"
    return None


def quantization(config, checkpoint):
    return loading.quantization_problem(build, config, text(config), checkpoint)


def tied(config, checkpoint):
    """The LM head is the embedding table; a head of its own would be left out."""
    if not effective(config).tie_word_embeddings:
        return "tie_word_embeddings is false: a separate LM head is not supported"
    if not checkpoint.tensors:
        return None
    _, tensors = loading.sanitized(build, config, checkpoint)
    if TABLE not in tensors:
        return f"no {TABLE} in the checkpoint"
    heads = sorted(k for k in tensors if ".lm_head." in k or k.startswith("lm_head."))
    return f"the checkpoint holds an LM head of its own ({heads[0]}) beside tied embeddings" if heads else None


def limits(config, checkpoint):
    """A projection is clipped on both sides of its input and of its output, each limit one value, or not at all."""
    found = {}
    for name, (_, shape) in checkpoint.tensors.items():
        if parts := split(name):
            found.setdefault(parts[0], {})[parts[1]] = tuple(shape)
    for path, shapes in sorted(found.items()):
        if missing := [limit for limit in LIMITS if limit not in shapes]:
            return f"{path} has {', '.join(sorted(shapes))} and no {', '.join(missing)}"
        if wrong := [limit for limit in LIMITS if shapes[limit] != (1,)]:
            return f"{path}.{wrong[0]} has shape {list(shapes[wrong[0]])}, not [1]"
    return None


def components(config, checkpoint):
    unknown = sorted(k for k in config if k.endswith("_config") and k not in COMPONENT_KEYS + SETTINGS_KEYS)
    if unknown:
        return f"{', '.join(unknown)}: components this package does not know"
    return None if "text_config" in config else "no text_config"


def outer_copies(config, checkpoint):
    """mlx-lm builds the text model with the outer vocabulary (262144 when the config has none) in place of
    text_config's, and reads tie_word_embeddings in text_config alone: the copies must agree."""
    t, a = text(config), effective(config)
    if t.get("vocab_size", a.vocab_size) != a.vocab_size:
        return f"text_config has {t['vocab_size']} tokens; mlx-lm builds the text model with {a.vocab_size}"
    if config.get("tie_word_embeddings", a.tie_word_embeddings) != a.tie_word_embeddings:
        return "tie_word_embeddings outside text_config differs from the text model's, which mlx-lm uses"
    return None


GUARDS = [Guard("resolves-to-gemma4", resolves), Guard("layer-types-known", layer_types),
          Guard("shared-kv-has-a-source", shared_layers), Guard("per-layer-embeddings", layer_inputs),
          Guard("hidden-activation-gelu", hidden_activation), Guard("causal-attention", causal),
          Guard("no-attention-bias", attention_bias), Guard("dense-mlp", dense), Guard("one-kv-head-count", kv_heads),
          Guard("rope-supported", rope), Guard("quantization-understood", quantization),
          Guard("projection-limits-whole", limits), Guard("tied-embeddings", tied),
          Guard("components-match-config", components), Guard("outer-copies-agree", outer_copies)]
