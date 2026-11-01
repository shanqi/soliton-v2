"""Parity of the qwen3_5 overrides against the stock mlx-lm code, in float32 with TF32 off (03-model-packages.md):
each changes how the model computes, never what it is used for, and makes it capturable. On the GPU the stock
recurrence is one of mlx-lm's Metal kernels, the override its pure-ops path: the generic kernel for the tiny model's
Dk = 32, the packed kernel for unmasked calls at the 27B's Dk = 128 (every decode step and full prefill chunk), and
the masked kernel for a padded call. At padded positions the masked kernel writes zeros while the ops path returns
the readout of the kept state; padded rows' outputs are never used (06-state.md), so a masked call's parity is
judged at the real positions and on the states."""
import json
import os
import pathlib
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import gated_delta_update

import soliton
from soliton.authoring import installed
from soliton.models.qwen3_5.overrides import OVERRIDES

from .configs import real, tiny

PURE_OPS, NO_CONTIGUOUS = OVERRIDES
PROMPT = [[11, 503, 7, 99, 1000, 42, 3, 250]]
COMPILER = pathlib.Path(__file__).resolve().parents[4]
REAL = "mlx-community/Qwen3.8-27B-4bit"
needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="the stock recurrence kernel needs Metal")


def model():
    mx.random.seed(0)
    m = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(tiny()))
    m.eval()
    return m


def generate(m, steps=3):
    """Logits of the prompt, then of `steps` greedy tokens, with mlx-lm's caches."""
    cache = m.make_cache()
    out = [m(mx.array(PROMPT), cache=cache)]
    for _ in range(steps):
        out.append(m(mx.argmax(out[-1][:, -1:], axis=-1), cache=cache))
    return mx.concatenate(out, axis=1)


def kernels(fn, *args):
    events = []
    mx.export_function(events.append, fn, *args)
    return sum(e.get("type") == "primitive" and e["name"] == "CustomKernel" for e in events)


def tf32_error():
    a, b = (np.random.default_rng(0).standard_normal(s).astype(np.float32) for s in ((64, 512), (512, 256)))
    exact = a.astype(np.float64) @ b.astype(np.float64)
    return float(np.abs(np.array(mx.array(a) @ mx.array(b)) - exact).max() / np.abs(exact).max())


def tiny_parity():
    """The tiny model: the stock path (the Metal kernel recurrence) against the pure-ops override."""
    m = model()
    stock = np.array(generate(m))
    with installed(PURE_OPS):
        pure = np.array(generate(m))
    return {"max_abs": float(np.abs(stock - pure).max()), "max_logit": float(np.abs(stock).max())}


def real_parity(directory):
    """Layer 0 of the 27B with its checkpoint weights: mlx-lm's layer on the stock path against the override, over a
    full prompt (the packed kernel) and a right-padded one (the masked kernel)."""
    import mlx.nn as nn

    config = json.loads((pathlib.Path(directory) / "config.json").read_text())
    layer = qwen3_5.GatedDeltaNet(qwen3_5.TextModelArgs.from_dict(config["text_config"]))
    nn.quantize(layer, group_size=64, bits=4)
    prefix, weights = "language_model.model.layers.0.linear_attn.", {}
    for shard in sorted(pathlib.Path(directory).glob("model*.safetensors")):
        weights |= {k[len(prefix):]: v for k, v in mx.load(str(shard)).items() if k.startswith(prefix)}
    layer.load_weights(list(weights.items()))
    layer.eval()
    x = mx.array(np.random.default_rng(0).standard_normal((1, 6, layer.hidden_size)).astype(np.float32))

    def run(length):
        cache = ArraysCache(size=2)
        if length is not None:
            cache.prepare(lengths=[length])
        out = layer(x, cache.make_mask(6), cache)
        return np.array(out[:, :length]), np.array(cache[0]), np.array(cache[1])

    result = {}
    for name, length in (("full", None), ("padded", 4)):
        stock = run(length)
        with installed(PURE_OPS):
            pure = run(length)
        result[f"max_abs_{name}"] = max(float(np.abs(a - b).max()) for a, b in zip(stock, pure, strict=True))
        result[f"max_out_{name}"] = float(np.abs(stock[0]).max())
    return result


def in_fresh_process(*args):
    """Run this module as `python -m` with MLX_ENABLE_TF32=0, importing this checkout's compiler first."""
    env = {**os.environ, "MLX_ENABLE_TF32": "0",
           "PYTHONPATH": os.pathsep.join([str(COMPILER), *filter(None, [os.environ.get("PYTHONPATH")])])}
    out = subprocess.run([sys.executable, "-m", __name__, *args], env=env, capture_output=True, text=True, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["soliton"] == soliton.__file__, result                   # the code under test, not another copy
    assert result["tf32_error"] < 1e-5, result                             # full fp32 matmuls, or bounds mean little
    return result


@needs_metal
def test_pure_ops_recurrence():
    layer = model().language_model.model.layers[0].linear_attn
    x = mx.random.normal((1, 4, 256))
    assert kernels(lambda t: layer(t), x) == 1                             # stock: the kernel no back end lowers
    with installed(PURE_OPS):
        assert kernels(lambda t: layer(t), x) == 0
    result = in_fresh_process("tiny")
    assert result["max_abs"] <= 2e-5 * max(1.0, result["max_logit"]), result    # EXP-0011: 3.3e-6 at |logit| 2.2


@needs_metal
@pytest.mark.parametrize("head_dim, masked, kernel", [(32, False, "gated_delta_step_"), (128, False, "packed_btree"),
                                                      (32, True, "step_mask"), (128, True, "step_mask")])
def test_each_recurrence_kernel_agrees_with_the_ops_path(head_dim, masked, kernel):
    """Every Metal kernel the family runs, named from the export so a dispatch change cannot skip one, against the
    ops path: all positions of a full call, the real positions and the state of a padded one."""
    r = np.random.default_rng(1)
    q, k = (mx.array((r.standard_normal((1, 6, 2, head_dim)) * 0.1).astype(np.float32)) for _ in range(2))
    v = mx.array(r.standard_normal((1, 6, 6, head_dim)).astype(np.float32))
    a, b = (mx.array(r.standard_normal((1, 6, 6)).astype(np.float32)) for _ in range(2))
    a_log, dt_bias = mx.array(r.uniform(-1, 1, 6).astype(np.float32)), mx.array(r.uniform(0, 1, 6).astype(np.float32))
    state = mx.array((r.standard_normal((1, 6, head_dim, head_dim)) * 0.1).astype(np.float32))
    mask = mx.array([[True] * 4 + [False] * 2]) if masked else None
    events = []
    mx.export_function(events.append, lambda *t: gated_delta_update(*t, mask, use_kernel=True), q, k, v, a, b, a_log,
                       dt_bias, state)
    names = [str(e["arguments"][0]) for e in events if e.get("type") == "primitive" and e["name"] == "CustomKernel"]
    assert len(names) == 1 and kernel in names[0], names
    real = 4 if masked else 6
    y_k, s_k = gated_delta_update(q, k, v, a, b, a_log, dt_bias, state, mask, use_kernel=True)
    y_o, s_o = gated_delta_update(q, k, v, a, b, a_log, dt_bias, state, mask, use_kernel=False)
    np.testing.assert_allclose(np.array(y_k[:, :real]), np.array(y_o[:, :real]), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.array(s_k), np.array(s_o), rtol=1e-5, atol=1e-6)
    if masked:
        assert float(mx.abs(y_k[:, real:]).max()) == 0.0                   # the masked kernel's padded rows: zeros


@needs_metal
def test_pure_ops_recurrence_on_real_weights():
    from soliton.cli import checkpoint_directory

    try:
        directory = checkpoint_directory(REAL)
    except FileNotFoundError:
        pytest.skip(f"{REAL} is not in the local cache")
    if json.loads((directory / "config.json").read_text()) != real("qwen3.8-27b-4bit"):
        pytest.skip(f"the cached {REAL} is another revision than the vendored config")
    result = in_fresh_process("real", str(directory))
    for name in ("full", "padded"):
        assert result[f"max_abs_{name}"] <= 1e-5 * max(1.0, result[f"max_out_{name}"]), result


def test_no_contiguous():
    m = model()
    layer = m.language_model.model.layers[0].linear_attn

    def step(x):
        cache = ArraysCache(size=2)
        out = layer(x, cache=cache)
        return out, cache[0], cache[1]

    x = mx.random.normal((1, 3, 256))
    with pytest.raises(ValueError, match="Contiguous"):
        kernels(step, x)
    with installed(NO_CONTIGUOUS):
        kernels(step, x)
        changed = step(x)
    for a, b in zip(step(x), changed, strict=True):
        np.testing.assert_array_equal(np.array(a), np.array(b))


if __name__ == "__main__":
    result = tiny_parity() if sys.argv[1] == "tiny" else real_parity(sys.argv[2])
    print(json.dumps({**result, "tf32_error": tf32_error(), "soliton": soliton.__file__}))
