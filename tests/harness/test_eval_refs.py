"""soliton_harness.eval: reference mode (fp32 activations, TF32 off) and the reference cache (ADR-019)."""
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3_5

from soliton_harness import cli
from soliton_harness.eval import prompts, reference, refs


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, 128)
        self.norm = nn.RMSNorm(128)
        self.proj = nn.Linear(128, 192)

    def __call__(self, tokens):
        return self.proj(self.norm(self.embed(tokens)))


def quantized(model):
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def f64(array):
    return np.array(array.astype(mx.float32)).astype(np.float64)  # exact for bf16, fp16 and fp32


def dequantized(layer):
    """A quantized layer's weights in float64, dequantized exactly."""
    scales, biases = layer.scales.astype(mx.float32), layer.biases.astype(mx.float32)
    return f64(mx.dequantize(layer.weight, scales, biases, group_size=64, bits=4))


def float64_forward(model, tokens):
    x = dequantized(model.embed)[tokens]
    x = x / np.sqrt((x * x).mean(-1, keepdims=True) + model.norm.eps) * f64(model.norm.weight)
    return x @ dequantized(model.proj).T + f64(model.proj.bias)


def error(model, tokens):
    with mx.stream(mx.cpu):  # the CPU has no TF32 mode
        out = f64(model(mx.array(tokens)))
    exact = float64_forward(model, tokens)
    return np.abs(out - exact).max() / np.abs(exact).max()


def test_reference_precision_keeps_the_weights_and_computes_in_fp32():
    mx.random.seed(0)
    model, tokens = quantized(Tiny()), [3, 17, 255, 0, 64]
    stock = error(model, tokens)
    codes, scales = model.proj.weight, model.proj.scales
    assert reference.to_reference_precision(model) == 4  # the norm, the bias, the embedding's scales and biases
    assert model.proj.weight is codes and model.proj.scales is scales  # quantized matmuls promote these
    assert {model.norm.weight.dtype, model.proj.bias.dtype, model.embed.scales.dtype} == {mx.float32}
    assert error(model, tokens) < 1e-5 < stock


@pytest.mark.parametrize("setting, full_fp32", [("0", True), ("1", False)])
def test_the_matmul_check_sees_tf32(setting, full_fp32):
    code = "from soliton_harness.eval import reference; print(reference.tf32_error())"
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MLX_ENABLE_TF32": setting},
                         capture_output=True, text=True, check=True)
    assert (float(out.stdout) <= reference.TF32_LIMIT) == full_fp32


def tiny_qwen3_5():
    """A random hybrid model (three DeltaNet layers, one attention layer), quantized like the target."""
    text = {"model_type": "qwen3_5_text", "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 256,
            "linear_num_value_heads": 2, "linear_num_key_heads": 1, "linear_key_head_dim": 64,
            "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
            "rope_parameters": {"rope_theta": 100000.0, "partial_rotary_factor": 0.25, "rope_type": "default"}}
    mx.random.seed(0)
    return quantized(qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text})))


def test_teacher_forced_and_greedy_agree_on_a_hybrid_model():
    model, tokens = tiny_qwen3_5(), [int(t) for t in np.random.default_rng(0).integers(0, 256, 40)]
    with pytest.raises(reference.PrecisionError):
        reference.teacher_forced(model, tokens, 8)  # stock precision: bf16 logits
    reference.to_reference_precision(model)
    logprobs = reference.teacher_forced(model, tokens, 8)
    assert logprobs.shape == (8, 256) and logprobs.dtype == mx.float32
    assert mx.abs(mx.logsumexp(logprobs, axis=-1)).max().item() < 1e-5
    continuation, margins = reference.greedy(model, tokens, 6)
    assert len(continuation) == len(margins) == 6 and min(margins) >= 0
    assert continuation[0] == mx.argmax(logprobs[-1]).item()


def fake_reference(argv):
    """What reference mode writes, for a one-prompt set."""
    arg = dict(zip(argv[3::2], argv[4::2], strict=True))
    out, positions = pathlib.Path(arg["--out"]), int(arg["--positions"])
    np.save(out / "logprobs.npy", np.zeros((1, positions, 4), np.float16))
    build = {"settings": {"mode": "fp32", "device": "Device(gpu, 0)", "activations": "float32",
                          "tf32": {"MLX_ENABLE_TF32": "0", "matmul_error": 6e-7, "limit": 1e-5}},
             "versions": {"mlx": importlib.metadata.version("mlx")}, "prompts": [{"index": 0, "tokens": [1, 2]}]}
    (out / "build.json").write_text(json.dumps(build))


def failing(argv):
    raise refs.RefsError("the reference process exited with status 1")


def checkpoint(tmp_path):
    folder = tmp_path / "ckpt"
    folder.mkdir()
    (folder / "config.json").write_text('{"vocab_size": 4}')
    return folder


def test_an_entry_is_built_once_then_read_from_the_cache(tmp_path):
    ckpt, root = checkpoint(tmp_path), tmp_path / "results"
    folder, meta, built = refs.refs(ckpt, root=root, runner=fake_reference)
    assert built and sorted(p.name for p in folder.iterdir()) == ["logprobs.npy", "meta.json"]
    assert meta["key"]["mode"] == "fp32" and meta["key"]["dataset"] == prompts.revision("v1")
    assert json.loads((folder / "meta.json").read_text()) == meta
    again, cached, built = refs.refs(ckpt, root=root, runner=failing)
    assert (again, cached, built) == (folder, meta, False)
    other, _, built = refs.refs(ckpt, root=root, positions=16, runner=fake_reference)
    assert built and other != folder


def test_a_failed_build_leaves_no_entry(tmp_path):
    with pytest.raises(refs.RefsError):
        refs.refs(checkpoint(tmp_path), root=tmp_path / "results", runner=failing)
    assert list((tmp_path / "results" / "refs").iterdir()) == []


def test_an_entry_with_another_key_is_an_error(tmp_path):
    ckpt, root = checkpoint(tmp_path), tmp_path / "results"
    folder, meta, _ = refs.refs(ckpt, root=root, runner=fake_reference)
    (folder / "meta.json").write_text(json.dumps({**meta, "key": {**meta["key"], "mlx": "0.0.0"}}))
    with pytest.raises(refs.RefsError, match="another key"):
        refs.refs(ckpt, root=root, runner=fake_reference)


def test_the_key_names_every_input():
    base = refs.key("sha256:aa", "v1", 32)
    assert refs.key("sha256:aa", "v1", 32) == base
    assert len({base[1], refs.key("sha256:bb", "v1", 32)[1], refs.key("sha256:aa", "v1", 16)[1]}) == 3
    assert set(base[0]) == {"checkpoint_hash", "mlx", "mode", "dataset", "protocol"}


def test_prompt_set_v1_is_pinned():
    assert prompts.revision("v1") == "soliton-prompts/v1@sha256:8beca2b4352040ef"


def test_eval_refs_rejects_bad_positions():
    assert cli.main(["eval", "refs", "some/checkpoint", "--positions", "0"]) == 2
