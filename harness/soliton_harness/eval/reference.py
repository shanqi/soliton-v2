"""Reference mode (ADR-019): the checkpoint in MLX with fp32 activations and TF32 off, in a process of its own.

`soliton eval refs` (refs.py) runs this module with MLX_ENABLE_TF32=0. The weights stay exactly the
checkpoint's. Every floating-point array outside the quantized layers is cast to fp32, so the activations
follow. Quantized matmuls promote their scales and biases to the activations' dtype. The quantized embedding's
scales and biases are cast as well, since its lookup dequantizes in their dtype. fp32 holds every bf16 and fp16
value, so neither cast changes a weight. Before loading the model the process checks that GPU matmuls run in
full fp32.

Per prompt it records the tokens, the fp32 log-probabilities at the last `positions` positions of one
teacher-forced pass (stored as fp16), the largest difference between two such passes, and a greedy
continuation with each step's top-1 margin (the log-probability gap to the runner-up).
"""
import argparse
import importlib.metadata
import json
import os
import pathlib
import sys
import time

from . import prompts

MODE = "fp32"
CONTINUATION = 32
# normalized error of a 256x1024x256 fp32 GPU matmul vs float64 on M5: 6e-7 in fp32, 7.7e-4 with TF32
TF32_LIMIT = 1e-5


class PrecisionError(RuntimeError):
    """The model did not run in reference precision."""


def tf32_error():
    """Normalized max error of an fp32 GPU matmul against float64."""
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(0)
    a = rng.standard_normal((256, 1024), dtype=np.float32)
    b = rng.standard_normal((1024, 256), dtype=np.float32)
    product = np.array(mx.matmul(mx.array(a), mx.array(b), stream=mx.gpu))
    exact = a.astype(np.float64) @ b.astype(np.float64)
    return float(np.abs(product - exact).max() / np.abs(exact).max())


def to_reference_precision(model):
    """Cast `model` to reference precision in place; returns the number of arrays cast."""
    import mlx.core as mx
    import mlx.nn as nn

    cast = 0
    for _, module in model.named_modules():
        if isinstance(module, nn.QuantizedEmbedding):
            kept = {"weight"}
        elif "scales" in module:
            kept = {"weight", "scales", "biases"}
        else:
            kept = set()
        for name, value in list(module.items()):
            if (isinstance(value, mx.array) and name not in kept and mx.issubdtype(value.dtype, mx.floating)
                    and value.dtype != mx.float32):
                module[name] = value.astype(mx.float32)
                cast += 1
    mx.eval(model.parameters())
    return cast


def teacher_forced(model, tokens, positions):
    """fp32 log-probabilities at the last `positions` positions of one pass over `tokens`."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    logits = model(mx.array(tokens)[None], cache=make_prompt_cache(model))[0, -positions:]
    if logits.dtype != mx.float32:
        raise PrecisionError(f"the logits are {logits.dtype}, not float32")
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def greedy(model, tokens, count):
    """A greedy continuation of `count` tokens and each step's top-1 margin."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    continuation, margins = [], []
    for token, logprobs in generate_step(mx.array(tokens), model, max_tokens=count):  # greedy: no sampler
        top = mx.sort(mx.topk(logprobs, 2))
        continuation.append(token)
        margins.append((top[1] - top[0]).item())
    return continuation, margins


def build(path, prompt_set, positions, out, log=print):
    """Run reference mode on every prompt of `prompt_set`; writes logprobs.npy and build.json into `out`."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm.generate import generation_stream, wired_limit

    matmul_error = tf32_error()
    if matmul_error > TF32_LIMIT:
        raise PrecisionError(f"fp32 GPU matmuls are not full fp32 (normalized error {matmul_error:.1e} > "
                             f"{TF32_LIMIT:.0e}); run with MLX_ENABLE_TF32=0")
    start = time.perf_counter()
    model, tokenizer = load(str(path))
    cast = to_reference_precision(model)
    rows, entries = [], []
    with wired_limit(model, [generation_stream]):
        for index, text in enumerate(prompts.PROMPT_SETS[prompt_set]):
            tokens = tokenizer.encode(text)
            if len(tokens) < positions:
                raise ValueError(f"prompt {index} has {len(tokens)} tokens, fewer than {positions} positions")
            logprobs = teacher_forced(model, tokens, positions)
            repeat = mx.abs(logprobs - teacher_forced(model, tokens, positions)).max().item()
            row = np.array(logprobs.astype(mx.float16))
            if not np.isfinite(row).all():
                raise PrecisionError(f"prompt {index}: log-probabilities that are not finite")
            continuation, margins = greedy(model, tokens, CONTINUATION)
            rows.append(row)
            entries.append({"index": index, "tokens": tokens, "evaluated": [len(tokens) - positions, len(tokens)],
                            "repeat_max_abs_diff": repeat, "continuation": continuation,
                            "continuation_margins": margins})
            log(f"  prompt {index}: {len(tokens)} tokens, continuation margin min {min(margins):.3g}")
    logprobs = np.stack(rows)
    np.save(out / "logprobs.npy", logprobs)
    build = {"settings": {"mode": MODE, "device": str(mx.default_device()), "activations": "float32",
                          "logits": "float32", "cast_arrays": cast,
                          "tf32": {"MLX_ENABLE_TF32": os.environ.get("MLX_ENABLE_TF32"),
                                   "matmul_error": matmul_error, "limit": TF32_LIMIT}},
             "versions": {"mlx": mx.__version__, "mlx_lm": importlib.metadata.version("mlx-lm")},
             "prompts": entries,
             "logprobs": {"file": "logprobs.npy", "dtype": "float16", "shape": list(logprobs.shape)},
             "build_s": round(time.perf_counter() - start, 1), "mlx_peak_bytes": int(mx.get_peak_memory())}
    (out / "build.json").write_text(json.dumps(build) + "\n", encoding="utf-8")
    return build


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soliton_harness.eval.reference")
    ap.add_argument("--checkpoint", required=True, type=pathlib.Path, help="a local checkpoint directory")
    ap.add_argument("--prompts", required=True, choices=sorted(prompts.PROMPT_SETS))
    ap.add_argument("--positions", required=True, type=int)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args(argv)
    try:
        build(args.checkpoint, args.prompts, args.positions, args.out,
              log=lambda line: print(line, file=sys.stderr, flush=True))
    except (PrecisionError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
