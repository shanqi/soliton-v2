"""Configs for the qwen3_5 package tests: the tiny random model (the 27B's 3:1 DeltaNet head ratio at 4 layers and
256 hidden), written as a checkpoint when a test needs one, and the real checkpoints' config.json files in configs/
(public, Apache-2.0)."""
import copy
import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5

CONFIGS = pathlib.Path(__file__).resolve().parent / "configs"

TINY = {
    "model_type": "qwen3_5",
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_text", "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "rms_norm_eps": 1e-6, "vocab_size": 1024,
        "max_position_embeddings": 8192, "linear_num_value_heads": 6, "linear_num_key_heads": 2,
        "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4, "tie_word_embeddings": False, "attention_bias": False,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"], "hidden_act": "silu", "output_gate_type": "swish",
        "attn_output_gate": True, "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                                                      "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10],
                                                      "mrope_interleaved": True},
    },
}


def tiny():
    return copy.deepcopy(TINY)


def real(name):
    return json.loads((CONFIGS / f"{name}.json").read_text())


REAL = sorted(p.stem for p in CONFIGS.glob("*.json"))


def write_tiny(directory, dtype=mx.float32, quantized=True, predicate=None, **text):
    """The tiny random model, quantized to 4 bits (or per `predicate`, nn.quantize's class predicate) or not, saved as
    mlx-lm saves a checkpoint (its parameter names, its config with `text` changed), with stand-in host files. Returns
    the directory."""
    config = tiny()
    config["text_config"].update(text)
    if not quantized:
        del config["quantization"]
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
    if quantized:
        nn.quantize(model, group_size=64, bits=4, class_predicate=predicate)
    if dtype != mx.float32:
        model.set_dtype(dtype)
    directory = pathlib.Path(directory)
    mx.save_safetensors(str(directory / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (directory / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (directory / name).write_text("{}")
    (directory / "chat_template.jinja").write_text("{{ messages }}")
    return directory
