"""Guards of the qwen3_5 family (03-model-packages.md). mlx-lm's qwen3_5 derives the layer kinds from
full_attention_interval and ignores layer_types, hard-codes SiLU for the MLP and the DeltaNet output gate and
always gates attention (EXP-0011); these guards refuse a checkpoint that would silently convert into another model."""
import dataclasses

from mlx_lm.models import qwen3_5

from soliton.authoring import ConfigKeys, Guard

BITS, GROUPS = (4, 8), (32, 64, 128)
ROPE_TYPES = ("default", "linear")
COMPONENT_KEYS = ("text_config", "vision_config")
SETTINGS_KEYS = ("quantization_config", "generation_config")

KEYS = ConfigKeys(
    consumed=frozenset({f.name for f in dataclasses.fields(qwen3_5.TextModelArgs)} | {"text_config", "quantization"}),
    ignored={
        "architectures": "names the Hugging Face class; mlx-lm chooses the module by model_type",
        "transformers_version": "provenance only",
        "dtype": "the checkpoint's storage dtype; the weight store reads each tensor's own",
        "torch_dtype": "the checkpoint's storage dtype; the weight store reads each tensor's own",
        "use_cache": "a run-time flag of other implementations",
        "initializer_range": "training only",
        "attention_dropout": "training only",
        "bos_token_id": "a tokenizer setting (host stage)",
        "eos_token_id": "a tokenizer setting (host stage)",
        "pad_token_id": "a tokenizer setting (host stage)",
        "do_sample": "a sampling default (host stage)",
        "temperature": "a sampling default (host stage)",
        "top_k": "a sampling default (host stage)",
        "top_p": "a sampling default (host stage)",
        "generation_config": "sampling defaults (host stage)",
        "quantization_config": "a copy of quantization for other loaders; guard quantization-understood compares them",
        "layer_types": "checked by guard layer-types-match-interval",
        "output_gate_type": "checked by guard output-gate-swish",
        "attn_output_gate": "checked by guard output-gate-swish",
        "hidden_act": "checked by guard hidden-act-silu",
        "mamba_ssm_dtype": "the recurrent state's reference precision; Soliton keeps the state in fp16 and the "
                           "long-context gates judge it",
        "vision_config": "the vision component, not converted (guard components-match-config)",
        "language_model_only": "the vision component, not converted (guard components-match-config)",
        "image_token_id": "the vision component, not converted (guard components-match-config)",
        "video_token_id": "the vision component, not converted (guard components-match-config)",
        "vision_start_token_id": "the vision component, not converted (guard components-match-config)",
        "vision_end_token_id": "the vision component, not converted (guard components-match-config)",
        "mtp_num_hidden_layers": "the MTP component (M3); mlx-lm's sanitize drops its weights",
        "mtp_use_dedicated_embeddings": "the MTP component (M3); mlx-lm's sanitize drops its weights",
    })


def text(config):
    """The text model's config: its text_config, or the config itself for a text-only checkpoint."""
    return config.get("text_config", config)


def keys_of(config):
    return set(config) | set(text(config))


def layer_types(config):
    t = text(config)
    interval = t.get("full_attention_interval", 4)
    expected = ["full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(t["num_hidden_layers"])]
    if "layer_types" in t and t["layer_types"] != expected:
        first = next(i for i, (a, b) in enumerate(zip(t["layer_types"], expected, strict=False)) if a != b) \
            if len(t["layer_types"]) == len(expected) else None
        where = f"layer {first} is {t['layer_types'][first]}" if first is not None else \
            f"{len(t['layer_types'])} layer types for {len(expected)} layers"
        return f"layer_types differs from the pattern full_attention_interval = {interval} implies ({where})"
    return None


def output_gate(config):
    t = text(config)
    if t.get("output_gate_type", "swish") != "swish":
        return f"output_gate_type is {t['output_gate_type']!r}; mlx-lm computes the DeltaNet output gate with SiLU"
    if t.get("attn_output_gate", True) is not True:
        return "attn_output_gate is false; mlx-lm always gates the attention output"
    return None


def hidden_act(config):
    act = text(config).get("hidden_act", "silu")
    return None if act in ("silu", "swish") else f"hidden_act is {act!r}; mlx-lm's MLP computes SiLU"


def dense(config):
    n = text(config).get("num_experts", 0)
    return None if not n else f"{n} experts: mixture-of-experts layers wait for a later track (P9)"


def rope(config):
    params = text(config).get("rope_parameters") or {}
    kind = params.get("type", params.get("rope_type", "default"))
    return None if kind in ROPE_TYPES else f"rope type {kind!r} is not one of {', '.join(ROPE_TYPES)}"


def _quantization_problem(q, where):
    if q.get("mode", "affine") != "affine":
        return f"{where} mode {q.get('mode')!r} is not MLX affine"
    if q.get("bits") not in BITS or q.get("group_size") not in GROUPS:
        return f"{where} has bits {q.get('bits')} and group size {q.get('group_size')} (Soliton reads {BITS} bits, " \
               f"groups {GROUPS})"
    return None


def quantization(config):
    q = config.get("quantization")
    if not q:
        return None
    if "quantization_config" in config and config["quantization_config"] != q:
        return "quantization and quantization_config disagree"
    for key, value in q.items():
        if isinstance(value, dict) and (problem := _quantization_problem(value, f"the override for {key}")):
            return problem
        if key not in ("mode", "bits", "group_size") and not isinstance(value, dict) and value is not False:
            return f"quantization entry {key} = {value!r} is neither settings nor false"
    return _quantization_problem(q, "quantization")


def components(config):
    unknown = sorted(k for k in config if k.endswith("_config") and k not in COMPONENT_KEYS + SETTINGS_KEYS)
    if unknown:
        return f"{', '.join(unknown)}: components this package does not know"
    if config.get("model_type") == "qwen3_5" and "text_config" not in config:
        return "model_type qwen3_5 without a text_config"
    return None


GUARDS = [Guard("layer-types-match-interval", layer_types), Guard("output-gate-swish", output_gate),
          Guard("hidden-act-silu", hidden_act), Guard("dense-mlp", dense), Guard("rope-supported", rope),
          Guard("quantization-understood", quantization), Guard("components-match-config", components)]
