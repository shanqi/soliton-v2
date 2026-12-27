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


def tiny():
    return copy.deepcopy(TINY)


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
