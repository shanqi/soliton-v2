"""Guards of the qwen3_5 family (03-model-packages.md). mlx-lm's qwen3_5 derives the layer kinds from
full_attention_interval and ignores layer_types, hard-codes SiLU for the MLP and the DeltaNet output gate, always gates
attention (EXP-0011), and takes its RoPE settings from rope_parameters over the text-level keys; its loader quantizes
from quantization_config or hf_quant_config.json when there is no quantization, and infers each layer's quantization
from its tensors. These guards refuse a checkpoint that would silently convert into another model. Every check reads
the settings as mlx-lm derives them (effective())."""
import copy
import dataclasses

from mlx_lm.models import qwen3_5

from soliton.authoring import ConfigKeys, Guard
from soliton.models import loading

FAMILY_MODULE = "qwen3_5"
ROPE_TYPES = ("default", "linear")
ROPE_KEYS = ("rope_theta", "partial_rotary_factor", "rope_scaling")
COMPONENT_KEYS = ("text_config", "vision_config")
SETTINGS_KEYS = ("quantization_config", "generation_config")
TEXT_FIELDS = frozenset(f.name for f in dataclasses.fields(qwen3_5.TextModelArgs))

HOST = {"bos_token_id": "a tokenizer setting (host stage)", "eos_token_id": "a tokenizer setting (host stage)",
        "pad_token_id": "a tokenizer setting (host stage)"}
GUARDED = {"quantization_config": "read only without quantization: guard quantization-understood refuses it alone "
                                  "and compares it with quantization",
           "layer_types": "checked by guard layer-types-match-interval",
           "output_gate_type": "checked by guard output-gate-swish",
           "attn_output_gate": "checked by guard output-gate-swish", "hidden_act": "checked by guard hidden-act-silu"}
TEXT = ConfigKeys(consumed=TEXT_FIELDS, ignored={
    **HOST, **GUARDED,
    "dtype": "the checkpoint's storage dtype; the weight store reads each tensor's own",
    "torch_dtype": "the checkpoint's storage dtype; the weight store reads each tensor's own",
    "use_cache": "a run-time flag of other implementations", "initializer_range": "training only",
    "attention_dropout": "training only",
    "mamba_ssm_dtype": "the recurrent state's reference precision; Soliton keeps the state in fp16 and the "
                       "long-context gates judge it",
    "mtp_num_hidden_layers": "the mtp component's (ADR-042, M2; its head is mtp.py); the text component's weights "
                             "hold none of it, as mlx-lm's sanitize drops them",
    "mtp_use_dedicated_embeddings": "the mtp component's (ADR-042, M2; its head shares the text's embeddings); "
                                    "mlx-lm's sanitize drops its weights",
    "mlp_only_layers": "which layers of a mixture-of-experts checkpoint keep a dense MLP; guard dense-mlp refuses "
                       "mixture of experts, so every layer is dense, and mlx-lm does not read it"})
OUTER = ConfigKeys(consumed=frozenset({"model_type", "text_config", "quantization", "architectures"}), ignored={
    **HOST, "quantization_config": GUARDED["quantization_config"],
    **dict.fromkeys(TEXT_FIELDS - {"model_type"}, "a copy of the text_config value; guard outer-copies-agree compares "
                                                   "them"),
    "transformers_version": "provenance only", "do_sample": "a sampling default (host stage)",
    "temperature": "a sampling default (host stage)", "top_k": "a sampling default (host stage)",
    "top_p": "a sampling default (host stage)", "generation_config": "sampling defaults (host stage)",
    "vision_config": "the vision component, not converted (guard components-match-config)",
    "language_model_only": "the vision component, not converted (guard components-match-config)",
    "image_token_id": "the vision component, not converted (guard components-match-config)",
    "video_token_id": "the vision component, not converted (guard components-match-config)",
    "vision_start_token_id": "the vision component, not converted (guard components-match-config)",
    "vision_end_token_id": "the vision component, not converted (guard components-match-config)"})
FLAT = ConfigKeys(consumed=TEXT_FIELDS | OUTER.consumed - {"text_config"},
                  ignored={**{k: v for k, v in OUTER.ignored.items() if k not in TEXT_FIELDS}, **TEXT.ignored})


def text(config):
    """The text model's config: its text_config, or the config itself for a text-only checkpoint."""
    return config.get("text_config", config)


def effective(config):
    """The text settings as mlx-lm builds them: TextModelArgs from the text config, with its defaults and its
    derivations (head_dim, and the RoPE settings taken from rope_parameters)."""
    return qwen3_5.TextModelArgs.from_dict(copy.deepcopy(text(config)))


def as_read(value):
    """A config value as mlx-lm compares it: a RoPE dict's `rope_type` is its `type`; other values unchanged."""
    if isinstance(value, dict) and "rope_type" in value and "type" not in value:
        return {("type" if k == "rope_type" else k): v for k, v in value.items()}
    return value


def config_levels(config):
    """The levels of the config mlx-lm reads, with their keys: the wrapper and text_config, or one flat level."""
    if "text_config" in config:
        return [("", config, OUTER), ("text_config.", config["text_config"], TEXT)]
    return [("", config, FLAT)]


def build(config):
    """mlx-lm's model for the config."""
    return qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))


def resolves(config, checkpoint):
    """mlx-lm picks its module by model_type, remapped by architecture or by name; it must be qwen3_5."""
    module = loading.module_of(config)
    return None if module == FAMILY_MODULE else f"mlx-lm builds this config with mlx_lm.models.{module}"


def layer_types(config, checkpoint):
    t, a = text(config), effective(config)
    expected = ["full_attention" if (i + 1) % a.full_attention_interval == 0 else "linear_attention"
                for i in range(a.num_hidden_layers)]
    if "layer_types" in t and t["layer_types"] != expected:
        diff = next((i for i, (x, y) in enumerate(zip(t["layer_types"], expected, strict=False)) if x != y), None)
        same_length = len(t["layer_types"]) == len(expected)
        where = (f"layer {diff} is {t['layer_types'][diff]}" if diff is not None and same_length
                 else f"{len(t['layer_types'])} layer types for {len(expected)} layers")
        return (f"layer_types differs from the pattern full_attention_interval = {a.full_attention_interval} implies "
                f"({where})")
    return None


def both_kinds(config, checkpoint):
    """mlx-lm's Qwen3.5 forward builds an attention mask from its first full-attention layer and a DeltaNet mask from
    its first linear one: a schedule without one of them fails there."""
    a = effective(config)
    kinds = {"full_attention" if (i + 1) % a.full_attention_interval == 0 else "linear_attention"
             for i in range(a.num_hidden_layers)}
    missing = sorted({"full_attention", "linear_attention"} - kinds)
    return (f"no {' or '.join(missing)} layer among {a.num_hidden_layers} (full_attention_interval "
            f"{a.full_attention_interval}); mlx-lm's forward needs both kinds" if missing else None)


def linear_heads(config, checkpoint):
    """mlx-lm's Gated DeltaNet serves each key head's group of value heads (it repeats q and k by num_v_heads //
    num_k_heads), and Soliton's recurrent layout keeps a group's states side by side (P8b's mmGy): the value heads
    must be a whole number of groups, one or more per key head (1:1 in Qwen3.5-0.8B, 2:1 in Qwen3.5-9B, 3:1 in
    Qwen3.8-27B). mlx-lm refuses a ratio that is not whole only when it builds the model; this names the refusal at
    authoring, and refuses no value heads at all, which mlx-lm would build."""
    a = effective(config)
    hv, hk = a.linear_num_value_heads, a.linear_num_key_heads
    if hk < 1 or hv < hk or hv % hk:
        return (f"{hv} DeltaNet value heads for {hk} key heads: each key head serves a whole number of value heads, "
                "at least one")
    return None


HEAD, TABLE = "language_model.lm_head.weight", "language_model.model.embed_tokens.weight"


def head_weights(config, checkpoint):
    """mlx-lm's TextModel reads the embedding table as the LM head when the embeddings are tied, and builds a head of
    its own otherwise: the checkpoint holds the table, and a head weight exactly when it is untied, as mlx-lm's
    strict loader requires only after authoring. (Its text model's sanitize drops a tied checkpoint's `lm_head.weight`
    by that name, but the wrapper has prefixed it by then, so the loader refuses it: EXP-0060.) Passes without
    tensors (a config alone)."""
    if not checkpoint.tensors:
        return None
    _, tensors = loading.sanitized(build, config, checkpoint)
    tied = effective(config).tie_word_embeddings
    if TABLE not in tensors:
        return f"no {TABLE} in the checkpoint"
    if (HEAD in tensors) == tied:
        return (f"tie_word_embeddings is {str(tied).lower()} and the checkpoint holds "
                f"{'an LM head of its own' if tied else 'no LM head'} ({HEAD}): mlx-lm's loader refuses it")
    return None


def output_gate(config, checkpoint):
    t = text(config)
    if t.get("output_gate_type", "swish") != "swish":
        return f"output_gate_type is {t['output_gate_type']!r}; mlx-lm computes the DeltaNet output gate with SiLU"
    if t.get("attn_output_gate", True) is not True:
        return "attn_output_gate is false; mlx-lm always gates the attention output"
    return None


def hidden_act(config, checkpoint):
    act = text(config).get("hidden_act", "silu")
    return None if act in ("silu", "swish") else f"hidden_act is {act!r}; mlx-lm's MLP computes SiLU"


def dense(config, checkpoint):
    n = effective(config).num_experts
    return None if not n else f"{n} experts: mixture-of-experts layers wait for a later track (P9)"


def rope(config, checkpoint):
    """The RoPE mlx-lm builds: its type from the effective rope_scaling; text-level RoPE keys that rope_parameters
    overrides must agree with the values mlx-lm uses."""
    t, a = text(config), effective(config)
    scaling = a.rope_scaling or {}
    kind = scaling.get("type", scaling.get("rope_type", "default"))
    if kind not in ROPE_TYPES:
        return f"rope type {kind!r} is not one of {', '.join(ROPE_TYPES)}"
    stale = [k for k in ROPE_KEYS if t.get(k) is not None and as_read(t[k]) != as_read(getattr(a, k))]
    if stale:
        return (f"{', '.join(stale)} at the text level differ from what mlx-lm uses "
                f"({', '.join(f'{k} = {getattr(a, k)!r}' for k in stale)}, from rope_parameters)")
    return None


def quantization(config, checkpoint):
    return loading.quantization_problem(build, config, text(config), checkpoint)


def components(config, checkpoint):
    unknown = sorted(k for k in config if k.endswith("_config") and k not in COMPONENT_KEYS + SETTINGS_KEYS)
    if unknown:
        return f"{', '.join(unknown)}: components this package does not know"
    if config.get("model_type") == "qwen3_5" and "text_config" not in config and "hidden_size" not in config:
        return "model_type qwen3_5 with neither a text_config nor text settings"
    return None


def outer_copies(config, checkpoint):
    """mlx-lm's wrapper keeps only model_type and text_config, so an outer copy of a text setting is ignored: it must
    equal the value mlx-lm uses."""
    if "text_config" not in config:
        return None
    t, a = text(config), effective(config)

    def used(k):                      # the text config's own value, or the one mlx-lm derives when it has none
        return t[k] if t.get(k) is not None else getattr(a, k)
    differ = sorted(k for k in config if k in TEXT_FIELDS - {"model_type"} and config[k] is not None
                    and as_read(config[k]) != as_read(used(k)))
    return (f"{', '.join(differ)} outside text_config differ from the text model's values, which mlx-lm uses"
            if differ else None)


GUARDS = [Guard("resolves-to-qwen3-5", resolves), Guard("layer-types-match-interval", layer_types),
          Guard("both-layer-kinds", both_kinds), Guard("linear-heads-grouped", linear_heads),
          Guard("output-gate-swish", output_gate), Guard("hidden-act-silu", hidden_act), Guard("dense-mlp", dense),
          Guard("rope-supported", rope), Guard("quantization-understood", quantization),
          Guard("head-matches-tying", head_weights),
          Guard("components-match-config", components), Guard("outer-copies-agree", outer_copies)]
