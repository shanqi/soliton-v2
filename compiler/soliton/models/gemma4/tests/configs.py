"""Configs for the gemma4 package tests: the tiny random model (four periods of two sliding-window layers and a full one
at 256 hidden, the last two periods sharing the KV caches of the first two), written as a checkpoint when a test needs
one; and the real checkpoints' config.json files in configs/: unmodified copies from Hugging Face, Apache-2.0
(THIRD_PARTY_NOTICES.md at the repository's root names each file's source)."""
import copy
import json
import pathlib
import random

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map_with_path
from mlx_lm.models import gemma4

from soliton.models.gemma4 import assistant, vision
from soliton.models.gemma4.limits import LIMITS

CONFIGS = pathlib.Path(__file__).resolve().parent / "configs"

TINY = {
    "model_type": "gemma4",
    "architectures": ["Gemma4ForConditionalGeneration"],
    "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    "tie_word_embeddings": True,
    "vocab_size": 1024,
    "text_config": {
        "model_type": "gemma4_text", "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 12,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 64, "global_head_dim": 128,
        "hidden_size_per_layer_input": 64, "rms_norm_eps": 1e-6, "vocab_size": 1024,
        "vocab_size_per_layer_input": 1024, "max_position_embeddings": 8192, "num_kv_shared_layers": 6,
        "use_double_wide_mlp": True, "sliding_window": 12, "tie_word_embeddings": True, "attention_bias": False,
        "layer_types": (["sliding_attention"] * 2 + ["full_attention"]) * 4, "final_logit_softcapping": 30.0,
        "hidden_activation": "gelu_pytorch_tanh", "enable_moe_block": False, "attention_k_eq_v": False,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}},
}


VISION = {
    "model_type": "gemma4_vision", "hidden_size": 128, "intermediate_size": 192, "num_hidden_layers": 2,
    "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64, "global_head_dim": 64,
    "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-6, "max_position_embeddings": 1024,
    "attention_bias": False, "patch_size": 4, "pooling_kernel_size": 3, "default_output_length": 8,
    "position_embedding_size": 40, "standardize": False, "use_clipped_linears": True,
    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}
IMAGE_TOKEN = 1000
ASSISTANT = {
    "model_type": "gemma4_assistant", "architectures": ["Gemma4AssistantForCausalLM"], "backbone_hidden_size": 256,
    "use_ordered_embeddings": True, "num_centroids": 32, "centroid_intermediate_top_k": 4,
    "tie_word_embeddings": True,
    "text_config": {
        "model_type": "gemma4_text", "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 64, "global_head_dim": 128,
        "hidden_size_per_layer_input": 0, "rms_norm_eps": 1e-6, "vocab_size": 1024, "vocab_size_per_layer_input": 0,
        "max_position_embeddings": 8192, "num_kv_shared_layers": 4, "use_double_wide_mlp": False,
        "sliding_window": 12, "tie_word_embeddings": True, "attention_bias": False, "attention_k_eq_v": False,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"], "final_logit_softcapping": None,
        "hidden_activation": "gelu_pytorch_tanh", "enable_moe_block": False,
        "rope_parameters": copy.deepcopy(TINY["text_config"]["rope_parameters"])}}


def tiny():
    return copy.deepcopy(TINY)


def tiny_pictures(**vision):
    """The tiny config with a picture encoder (`vision` changes its settings) and a token for its rows."""
    return {**tiny(), "vision_config": {**copy.deepcopy(VISION), **vision}, "image_token_id": IMAGE_TOKEN}


def real(name):
    return json.loads((CONFIGS / f"{name}.json").read_text())


REAL = sorted(p.stem for p in CONFIGS.glob("*.json"))


def write_tiny(directory, dtype=mx.float32, quantized=True, predicate=None, limits=False, **text):
    """The tiny random model, quantized to 4 bits (or per `predicate`, nn.quantize's class predicate) or not, saved as
    mlx-lm saves a checkpoint (its parameter names, its config with `text` changed), with stand-in host files. Its
    norms and layer scalars are random too, around 1, so that none can be left out unseen; those of a block's queries
    and keys around D^(−1/4) for head dimension D, since attention here has no 1/√D of its own: around 1, the scores
    of random rows would be tens apart, and the model a switch that no two arithmetics flip alike. With `limits`, every
    projection of every block has its own, tight enough to clip some of what passes. Returns the directory."""
    config = tiny()
    config["text_config"].update(text)
    config["vocab_size"] = config["text_config"]["vocab_size"]
    if not quantized:
        del config["quantization"]
    mx.random.seed(0)
    model = gemma4.Model(gemma4.ModelArgs.from_dict(copy.deepcopy(config)))

    def values(path, a):
        if a.ndim != 1:
            return a
        around = a.shape[0] ** -0.25 if path.endswith(("q_norm.weight", "k_norm.weight")) else 1.0
        return around * (1.0 + 0.1 * mx.random.normal(a.shape))
    model.update(tree_map_with_path(values, model.parameters()))
    if quantized:
        nn.quantize(model, group_size=64, bits=4, class_predicate=predicate)
    if dtype != mx.float32:
        model.set_dtype(dtype)
    directory = pathlib.Path(directory)
    tensors = dict(tree_flatten(model.parameters()))
    if limits:
        bound = random.Random(0)
        for path, _ in model.named_modules():
            if path.endswith(("_proj", "_gate", "per_layer_projection")) and ".layers." in path:
                tensors |= {f"{path}.{side}_{end}": mx.array([sign * bound.uniform(0.5, 1.5)], dtype)
                            for side in ("input", "output") for end, sign in (("min", -1), ("max", 1))}
    mx.save_safetensors(str(directory / "model.safetensors"), tensors)
    (directory / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (directory / name).write_text("{}")
    (directory / "chat_template.jinja").write_text("{{ messages }}")
    return directory


def vision_tensors(config, dtype=mx.float32, bits=8):
    """Random tensors of the tiny config's picture encoder by mlx-vlm's names: its norms around 1, those of the queries
    and keys around D^(−1/4) (as write_tiny has the text model's), its limits, where it has them, tight enough to clip
    some of what passes, and its blocks' projections quantized to `bits` (None: stored unquantized)."""
    s, width = vision.settings(config), config["text_config"]["hidden_size"]
    mx.random.seed(1)
    encoder, bound = vision.VisionEncoder(s, width), random.Random(1)

    def values(path, a):
        name = path.rpartition(".")[2]
        if name in LIMITS:
            return mx.array((1 if name.endswith("max") else -1) * bound.uniform(1.0, 2.0))
        if a.ndim != 1:
            return a
        around = a.shape[0] ** -0.25 if path.endswith(("q_norm.weight", "k_norm.weight")) else 1.0
        return around * (1.0 + 0.1 * mx.random.normal(a.shape))
    encoder.update(tree_map_with_path(values, encoder.parameters()))
    if bits:
        nn.quantize(encoder, group_size=64, bits=bits, class_predicate=lambda path, m: ".layers." in path and
                    hasattr(m, "to_quantized"))
    encoder.set_dtype(dtype)
    table = mx.random.normal((2, s["position_embedding_size"], s["hidden_size"])).astype(dtype) * 0.1
    return {**dict(tree_flatten(encoder.parameters())), vision.POSITIONS: table}


def write_pictures(directory, dtype=mx.float32, bits=8, text=None, **changes):
    """The tiny model of write_tiny (with its settings `text`) and a picture encoder of `bits` bits, in one checkpoint
    in `directory`."""
    directory = write_tiny(directory, dtype, **(text or {}))
    config = json.loads((directory / "config.json").read_text())
    config |= {k: v for k, v in tiny_pictures(**changes).items() if k in ("vision_config", "image_token_id")}
    found = vision_tensors(config, dtype, bits)
    if bits and "quantization" in config:
        config["quantization"] |= {k.removesuffix(".scales"): {"group_size": 64, "bits": bits} for k in found
                                   if k.endswith(".scales")}
    tensors = mx.load(str(directory / "model.safetensors"))
    mx.save_safetensors(str(directory / "with-pictures.safetensors"), {**tensors, **found})
    (directory / "with-pictures.safetensors").rename(directory / "model.safetensors")
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def tiny_assistant(bits=4, **text):
    """The tiny drafter's config (`text` changes its layers' settings), its projections in 8 bits where a real one's
    are and its other matrices in `bits`; None: unquantized."""
    config = copy.deepcopy(ASSISTANT)
    config["text_config"].update(text)
    if bits:
        eight = {"group_size": 64, "bits": 8}
        config["quantization"] = {
            "group_size": 64, "bits": bits, "mode": "affine", "pre_projection": eight, "post_projection": eight,
            **{f"model.layers.{i}.self_attn.{p}_proj": eight for i in range(4) for p in "qo"},
            "masked_embedding.centroids": False}
    return config


def assistant_tensors(config, dtype=mx.float32, limits=False):
    """Random tensors of a drafter of `config` by mlx-vlm's names, its norms around 1 and those of its queries around
    D^(−1/4) (as write_tiny has the text model's), quantized as the config says; with `limits`, every projection of a
    layer between its own, tight enough to clip some of what passes. Its clusters hold its tokens shuffled."""
    mx.random.seed(2)
    drafter, bound = assistant.Assistant(config), random.Random(2)
    text = config["text_config"]

    def values(path, a):
        if a.ndim != 1:
            return a
        around = a.shape[0] ** -0.25 if path.endswith("q_norm.weight") else 1.0
        return around * (1.0 + 0.1 * mx.random.normal(a.shape))
    drafter.update(tree_map_with_path(values, drafter.parameters()))
    table = nn.Embedding(text["vocab_size"], text["hidden_size"])
    if q := config.get("quantization"):
        nn.quantize(drafter, group_size=64, bits=q["bits"], class_predicate=lambda path, m: q.get(
            path, hasattr(m, "to_quantized")))
        table = nn.QuantizedEmbedding.from_embedding(table, group_size=64, bits=q["bits"])
    drafter.set_dtype(dtype)
    table.set_dtype(dtype)
    found = {**dict(tree_flatten(drafter.parameters())),
             **{f"model.embed_tokens.{k}": x for k, x in tree_flatten(table.parameters())},
             assistant.ORDERING: mx.random.permutation(text["vocab_size"]).astype(mx.int32)}
    if limits:
        found |= {f"{path}.{side}_{end}": mx.array(sign * bound.uniform(0.5, 1.5), dtype)
                  for path, _ in drafter.named_modules() if path.startswith("model.layers.") and path.endswith("_proj")
                  for side in ("input", "output") for end, sign in (("min", -1), ("max", 1))}
    return found


def write_assistant(directory, dtype=mx.float32, limits=False, **changes):
    """A drafter checkpoint of the tiny model in `directory` (`changes`: tiny_assistant's). Returns the directory."""
    directory, config = pathlib.Path(directory), tiny_assistant(**changes)
    mx.save_safetensors(str(directory / "model.safetensors"), assistant_tensors(config, dtype, limits))
    (directory / "config.json").write_text(json.dumps(config))
    return directory
