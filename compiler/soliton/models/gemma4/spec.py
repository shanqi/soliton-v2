"""build_spec(config, checkpoint): the ModelSpec of a gemma4 checkpoint, a function of its config.json and its tensors'
headers. One `text` decoder component. Its first blocks own a KV cache each, of the head dimension of their kind
(full attention's is its own) and, for sliding attention, with a window; the others share the last of those, so only
the owners have states. The host looks up two tables of token rows: the embeddings, and the per-layer embeddings, of
which each block reads its own columns. A picture's tokens, all `image_token_id`, have rows the caller gives in place
of embeddings, and token 0's per-layer embeddings, as the stock multimodal model has them. Dimensions are mlx-lm's own
(its text ModelArgs, with its defaults); state dtypes are Soliton's storage dtypes (fp16)."""
import mlx.core as mx

from soliton.authoring import HOST_STAGES, Component, EntryPoint, HostTable, ModelSpec, Pipeline, StateSpec
from soliton.models import loading

from .guards import block_kinds, build, effective, kv_layers
from .host import EMBEDDING, LAYER_EMBEDDING

BUCKETS = [8192]           # KV capacity T
PREFILL = 64               # tokens per prefill chunk (ADR-020)
VERIFY = 8                 # rows per verify call: the last accepted token and up to 7 drafts (ADR-029, ADR-042)


def in_dtype_of(value, path, checkpoint):
    """A scalar as mlx-lm multiplies a table's rows by it: rounded to their dtype, which is a quantized table's scales'
    (√1536 is 39.25 in bfloat16); exact when the checkpoint's tensors are not known."""
    header = checkpoint.tensors.get(f"{path.removesuffix('.weight')}.scales") or checkpoint.tensors.get(path)
    return mx.array(value, loading.SAFETENSORS_DTYPES[header[0]]).item() if header else value


def build_spec(config, checkpoint):
    a = effective(config)
    kinds, own = block_kinds(a), kv_layers(a)
    dims = {"hidden": a.hidden_size, "layers": a.num_hidden_layers, "vocab": a.vocab_size,
            "intermediate": a.intermediate_size, "attention_heads": a.num_attention_heads,
            "kv_heads": a.num_key_value_heads, "head_dim": a.head_dim,
            "full_head_dim": a.global_head_dim or a.head_dim, "layer_input": a.hidden_size_per_layer_input,
            "sliding_window": a.sliding_window, "kv_layers": own}
    states = [StateSpec("kv", layers, ["k", "v"], [1, a.num_key_value_heads, "T", dim], "fp16", "bucketed",
                        "positional", window)
              for kind, dim, window in (("sliding", a.head_dim, a.sliding_window),
                                        ("full", dims["full_head_dim"], None))
              if (layers := [i for i, k in enumerate(kinds) if k == kind])]
    image = config.get("image_token_id")
    picture = [] if image is None or image >= a.vocab_size else [{"token": image}]
    tables = [HostTable("tokens", EMBEDDING, "hidden", in_dtype_of(a.hidden_size ** 0.5, EMBEDDING, checkpoint),
                        placeholders=picture),
              HostTable("layer_tokens", LAYER_EMBEDDING, "layer_embeddings",
                        in_dtype_of(a.hidden_size_per_layer_input ** 0.5, LAYER_EMBEDDING, checkpoint),
                        a.hidden_size_per_layer_input, [{**p, "reads": 0} for p in picture])]
    q = loading.quantization_spec(build, config, checkpoint)
    return ModelSpec(family="gemma4", quantization=q, fidelity_modes=["exact", "fp16"] if q else ["fp16"],
                     components=[Component("text", "decoder", "mlx_lm.models.gemma4_text", dims,
                                           {"pattern": kinds, "repeat": 1},
                                           [EntryPoint("decode", 1, list(BUCKETS)),
                                            EntryPoint("prefill", PREFILL, list(BUCKETS)),
                                            EntryPoint("verify", VERIFY, list(BUCKETS)), EntryPoint("head", 1)],
                                           states)],
                     host_stages=list(HOST_STAGES), pipelines=[Pipeline("chat", "autoregressive", ["text"])],
                     host_tables=tables)
