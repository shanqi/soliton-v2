"""build_spec(config, checkpoint): the ModelSpec of a qwen3_5 checkpoint, a function of its config.json and its
tensors' headers. One `text` decoder component in the three-plus-one layout ([linear, linear, linear, full]
repeated), KV states on the full-attention layers, conv-window and recurrent states on the Gated DeltaNet layers
(06-state.md). Dimensions are mlx-lm's own (TextModelArgs with its defaults and derivations); state dtypes are
Soliton's storage dtypes (fp16), not mlx-lm's (its recurrent state is float32)."""
from soliton.authoring import HOST_STAGES, Component, EntryPoint, ModelSpec, Pipeline, StateSpec

from .guards import effective, quantized_layers

BUCKETS = [8192]           # KV capacity T for M1
PREFILL = 64               # tokens per prefill chunk (ADR-020)
VERIFY = 8                 # rows per verify call: the last accepted token and up to 7 drafts (ADR-029, ADR-042)


def quantization(config, checkpoint):
    """The quantization mlx-lm's loader applies: the config's defaults, with an entry for every layer whose settings
    differ from them (the config's own entries, and those inferred from the tensors)."""
    q = config.get("quantization")
    if not q:
        return None
    defaults = {"bits": q["bits"], "group_size": q["group_size"]}
    entries = {k: v for k, v in q.items() if k not in ("mode", "bits", "group_size")}
    entries |= {path: s for path, s in quantized_layers(config, checkpoint).items() if path not in entries}
    overrides = {path: (False if s is False else {"bits": s["bits"], "group_size": s["group_size"]})
                 for path, s in sorted(entries.items())
                 if s is False or {"bits": s["bits"], "group_size": s["group_size"]} != defaults}
    spec = {"mode": q.get("mode", "affine"), **defaults}
    return {**spec, "overrides": overrides} if overrides else spec


def build_spec(config, checkpoint):
    a = effective(config)
    layers, interval = a.num_hidden_layers, a.full_attention_interval
    hv, hk, dk, dv = a.linear_num_value_heads, a.linear_num_key_heads, a.linear_key_head_dim, a.linear_value_head_dim
    dims = {"hidden": a.hidden_size, "layers": layers, "vocab": a.vocab_size, "intermediate": a.intermediate_size,
            "attention_heads": a.num_attention_heads, "kv_heads": a.num_key_value_heads, "head_dim": a.head_dim,
            "rotary_dims": int(a.head_dim * a.partial_rotary_factor), "linear_value_heads": hv,
            "linear_key_heads": hk, "linear_key_head_dim": dk, "linear_value_head_dim": dv,
            "conv_kernel": a.linear_conv_kernel_dim}
    kinds = ["full" if (i + 1) % interval == 0 else "linear" for i in range(layers)]
    schedule = ({"pattern": kinds[:interval], "repeat": layers // interval} if layers % interval == 0
                else {"pattern": kinds, "repeat": 1})
    states = [StateSpec("kv", [i for i, k in enumerate(kinds) if k == "full"], ["k", "v"],
                        [1, a.num_key_value_heads, "T", a.head_dim], "fp16", "bucketed", "positional"),
              StateSpec("conv", "linear", ["window"], [1, a.linear_conv_kernel_dim - 1, 2 * hk * dk + hv * dv], "fp16",
                        "fixed", "overwrite"),
              StateSpec("recurrent", "linear", ["state"], [1, hv, dv, dk], "fp16", "fixed", "overwrite")]
    entry_points = [EntryPoint("decode", 1, list(BUCKETS)), EntryPoint("prefill", PREFILL, list(BUCKETS)),
                    EntryPoint("verify", VERIFY, list(BUCKETS)), EntryPoint("head", 1)]
    q = quantization(config, checkpoint)
    return ModelSpec(family="qwen3_5", quantization=q, fidelity_modes=["exact", "fp16"] if q else ["fp16"],
                     components=[Component("text", "decoder", "mlx_lm.models.qwen3_5", dims, schedule, entry_points,
                                           states)],
                     host_stages=list(HOST_STAGES), pipelines=[Pipeline("chat", "autoregressive", ["text"])])
