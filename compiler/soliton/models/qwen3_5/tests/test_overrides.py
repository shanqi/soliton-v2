"""Parity of the qwen3_5 overrides against the stock mlx-lm code, in float32 with TF32 off (03-model-packages.md):
each changes how the model computes, never what, and makes it capturable."""
import json
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import ArraysCache

from soliton.authoring import installed
from soliton.models.qwen3_5.overrides import OVERRIDES

from .configs import tiny

PURE_OPS, NO_CONTIGUOUS = OVERRIDES
PROMPT = [[11, 503, 7, 99, 1000, 42, 3, 250]]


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


def gpu_parity():
    """Run in a fresh process with MLX_ENABLE_TF32=0: the stock model (the Metal kernel recurrence) against the
    pure-ops override, and how far TF32 is off."""
    m = model()
    stock = np.array(generate(m))
    with installed(PURE_OPS):
        pure = np.array(generate(m))
    a, b = (np.random.default_rng(0).standard_normal(s).astype(np.float32) for s in ((64, 512), (512, 256)))
    exact = a.astype(np.float64) @ b.astype(np.float64)
    tf32 = float(np.abs(np.array(mx.array(a) @ mx.array(b)) - exact).max() / np.abs(exact).max())
    return {"max_abs": float(np.abs(stock - pure).max()), "max_logit": float(np.abs(stock).max()), "tf32_error": tf32}


@pytest.mark.skipif(not mx.metal.is_available(), reason="the stock recurrence kernel needs Metal")
def test_pure_ops_recurrence():
    layer = model().language_model.model.layers[0].linear_attn
    x = mx.random.normal((1, 4, 256))
    assert kernels(lambda t: layer(t), x) == 1                            # stock: the kernel no back end lowers
    with installed(PURE_OPS):
        assert kernels(lambda t: layer(t), x) == 0
    env = {**os.environ, "MLX_ENABLE_TF32": "0"}
    out = subprocess.run([sys.executable, "-m", __name__], env=env, capture_output=True, text=True, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["tf32_error"] < 1e-5, result                           # full fp32 matmuls, or the bound means little
    assert result["max_abs"] <= 2e-5 * max(1.0, result["max_logit"]), result   # EXP-0011: 3.3e-6 at |logit| 2.2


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
    print(json.dumps(gpu_parity()))
