"""build_spec(config): the ModelSpec of a qwen3_5 checkpoint, a pure function of its config.json. One `text`
decoder component in the three-plus-one layout ([linear, linear, linear, full] repeated), KV states on the full
attention layers, conv-window and recurrent states on the Gated DeltaNet layers (06-state.md)."""
from soliton.authoring import HOST_STAGES, Component, EntryPoint, ModelSpec, Pipeline, StateSpec

from .guards import text

BUCKETS = [8192]           # KV capacity T for M1
PREFILL = 64               # tokens per prefill chunk (ADR-020)


def quantization(config):
    q = config.get("quantization")
    if not q:
        return None
    spec = {"mode": q.get("mode", "affine"), "bits": q["bits"], "group_size": q["group_size"]}
    overrides = {k: (False if v is False else {"bits": v["bits"], "group_size": v["group_size"]})
                 for k, v in q.items() if k not in ("mode", "bits", "group_size")}
    return {**spec, "overrides": overrides} if overrides else spec


def build_spec(config):
    t = text(config)
    layers, interval = t["num_hidden_layers"], t.get("full_attention_interval", 4)
    heads, kv_heads = t["num_attention_heads"], t["num_key_value_heads"]
    head_dim = t.get("head_dim") or t["hidden_size"] // heads
    rope = t.get("rope_parameters") or {}
    hv, hk = t["linear_num_value_heads"], t["linear_num_key_heads"]
    dk, dv, taps = t["linear_key_head_dim"], t["linear_value_head_dim"], t.get("linear_conv_kernel_dim", 4)
    dims = {"hidden": t["hidden_size"], "layers": layers, "vocab": t["vocab_size"],
            "intermediate": t["intermediate_size"], "attention_heads": heads, "kv_heads": kv_heads,
            "head_dim": head_dim, "rotary_dims": int(head_dim * rope.get("partial_rotary_factor", 0.25)),
            "linear_value_heads": hv, "linear_key_heads": hk, "linear_key_head_dim": dk, "linear_value_head_dim": dv,
            "conv_kernel": taps}
    kinds = ["full" if (i + 1) % interval == 0 else "linear" for i in range(layers)]
    schedule = ({"pattern": kinds[:interval], "repeat": layers // interval} if layers % interval == 0
                else {"pattern": kinds, "repeat": 1})
    states = [StateSpec("kv", [i for i, k in enumerate(kinds) if k == "full"], ["k", "v"], [1, kv_heads, "T", head_dim],
                        "fp16", "bucketed", "positional"),
              StateSpec("conv", "linear", ["window"], [1, taps - 1, 2 * hk * dk + hv * dv], "fp16", "fixed",
                        "overwrite"),
              StateSpec("recurrent", "linear", ["state"], [1, hv, dv, dk], "fp16", "fixed", "overwrite")]
    entry_points = [EntryPoint("decode", 1, list(BUCKETS)), EntryPoint("prefill", PREFILL, list(BUCKETS)),
                    EntryPoint("head", 1)]
    q = quantization(config)
    return ModelSpec(family="qwen3_5", quantization=q, fidelity_modes=["exact", "fp16"] if q else ["fp16"],
                     components=[Component("text", "decoder", "mlx_lm.models.qwen3_5", dims, schedule, entry_points,
                                           states)],
                     host_stages=list(HOST_STAGES), pipelines=[Pipeline("chat", "autoregressive", ["text"])])
