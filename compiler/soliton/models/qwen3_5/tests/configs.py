"""Configs for the qwen3_5 package tests: the tiny random model (the 27B's 3:1 DeltaNet head ratio at 4 layers and
256 hidden), written as a checkpoint when a test needs one, and its MTP head as a drafter checkpoint; and the real
checkpoints' config.json files in configs/, the drafters' in configs/drafters/: unmodified copies from the
mlx-community conversions of Qwen's models on Hugging Face, Apache-2.0 (THIRD_PARTY_NOTICES.md at the repository's root
names each file's source)."""
import copy
import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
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
DRAFTERS = sorted(p.stem for p in (CONFIGS / "drafters").glob("*.json"))


def real_drafter(name):
    return json.loads((CONFIGS / "drafters" / f"{name}.json").read_text())


def tiny_drafter(**text):
    """The tiny model's MTP head as mlx_vlm.convert writes a drafter's config: the main model's text config (with
    `text` changed), its quantization, mlx-vlm's draft block size."""
    main = tiny()
    main["text_config"].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
    main["text_config"].update(text)
    return {"block_size": 3, "model_type": "qwen3_5_mtp", "quantization": dict(main["quantization"]),
            "quantization_config": dict(main["quantization"]), "text_config": main["text_config"],
            "tie_word_embeddings": False, "vision_config": {}}


def write_tiny_drafter(directory, config=None, scale=0.5, dtype=mx.float32):
    """A drafter checkpoint of the tiny model's MTP head (tiny_drafter(), or `config`): random weights (seeded; the
    norms random too, around 1) in `dtype`, quantized as its config says, saved under the head's names as
    mlx_vlm.convert saves them. Returns the directory."""
    from soliton.models.qwen3_5 import mtp

    config = config or tiny_drafter()
    mx.random.seed(1)
    head = mtp.MTPHead(qwen3_5.TextModelArgs.from_dict(config["text_config"]))
    head.update(tree_unflatten([(k, 1.0 + mx.random.normal(v.shape) * 0.1 if v.ndim == 1 else
                                 mx.random.normal(v.shape) * scale / v.shape[-1] ** 0.5)
                                for k, v in tree_flatten(head.parameters())]))
    head.set_dtype(dtype)
    if q := config.get("quantization"):
        nn.quantize(head, group_size=q["group_size"], bits=q["bits"])
    directory = pathlib.Path(directory)
    mx.save_safetensors(str(directory / "model.safetensors"), dict(tree_flatten(head.parameters())),
                        metadata={"format": "mlx"})
    (directory / "config.json").write_text(json.dumps(config))
    return directory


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
