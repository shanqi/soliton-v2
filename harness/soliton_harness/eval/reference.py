"""Reference mode (ADR-019): the checkpoint in MLX with fp32 activations and TF32 off, in a process of its own.

`soliton eval refs` (refs.py) runs this module with MLX_ENABLE_TF32=0 on a job: a dataset's texts and the protocol
to measure them by. The weights stay exactly the checkpoint's. Every floating-point array outside the quantized
layers is cast to fp32, so the activations follow. Quantized matmuls promote their scales and biases to the
activations' dtype. The quantized embedding's scales and biases are cast as well, since its lookup dequantizes in
their dtype. fp32 holds every bf16 and fp16 value, so neither cast changes a weight. Before loading the model the
process checks that GPU matmuls run in full fp32.

Per text it records the tokens; the fp32 log-probabilities at the evaluated positions (stored as fp16); with `top2`,
each evaluated position's top-1 and runner-up and the gap between them, from the fp32 values (fp16 resolves
log-probabilities only to about 1e-3, the near-tie margin); the largest difference between two such passes; with a
continuation, a greedy continuation with each step's top-1 margin (the log-probability gap to the runner-up); and
with boundaries, the hidden states leaving the given layers at the first evaluated positions (fp32). The protocol's
`teacher_forced` says which positions a text is evaluated at:
- the last `positions` of a prompt, from one pass over it (the M0 protocol);
- `positions` after a document's own prefill length (`prefill`), the document cut there;
- the last `positions` of each band in `bands`, the document cut at the last band's end.
With `chunk`, a pass runs in chunks of that many tokens through mlx-lm's prompt cache, every chunk evaluated before
the next, so that a long document never builds one graph for the whole window.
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


class LayerTap:
    """The hidden states leaving the layers `layers` (indices into `model.layers`), kept at chosen rows of each call.

    It wraps the `__call__` of the layers' classes, so it sees what the model's own forward pass hands from layer to
    layer, whatever the model; `close` restores them. Before each call of the model, `select(rows)` names the rows of
    the coming input to keep (none by default); `take()` returns what was kept since, as float32 arrays (rows, layers,
    hidden), once evaluated."""

    def __init__(self, model, layers):
        self.index = {id(layer): i for i, layer in enumerate(model.layers)}
        self.slot = {layer: k for k, layer in enumerate(layers)}
        self.count, self.rows, self.pending = len(layers), None, []
        self.restore = []
        for cls in {type(model.layers[i]) for i in layers}:
            original = cls.__call__

            def call(layer, *args, _original=original, **kwargs):
                out = _original(layer, *args, **kwargs)
                k = self.slot.get(self.index.get(id(layer)))
                if k is not None and self.rows is not None:
                    self.pending.append((k, out[0, self.rows]))
                return out

            cls.__call__ = call
            self.restore.append((cls, original))

    def select(self, rows):
        import mlx.core as mx

        self.rows = mx.array(rows) if len(rows) else None

    def arrays(self):
        return [a for _, a in self.pending]

    def take(self):
        """What was kept since the last `take`, as float32 (rows, layers, hidden); the arrays must be evaluated."""
        import mlx.core as mx
        import numpy as np

        by_layer = {}
        for k, a in self.pending:
            if a.dtype != mx.float32:
                raise PrecisionError(f"the hidden states are {a.dtype}, not float32")
            by_layer.setdefault(k, []).append(np.array(a))
        self.pending, self.rows = [], None
        if not by_layer:
            return None
        if sorted(by_layer) != list(range(self.count)) or len({len(v) for v in by_layer.values()}) != 1:
            raise PrecisionError("the layers' hidden states were not all kept the same number of times")
        return np.stack([np.concatenate(by_layer[k]) for k in range(self.count)], axis=1)

    def close(self):
        for cls, original in self.restore:
            cls.__call__ = original
        self.restore = []


def chunked(model, tokens, rows, chunk, tap=None, boundary_rows=()):
    """One teacher-forced pass over `tokens` in chunks of `chunk` through a prompt cache: fp32 log-probabilities at
    the positions `rows` (sorted), and with `tap`, the hidden states it keeps at the positions `boundary_rows`."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache

    cache, out, hidden = make_prompt_cache(model), [], []
    for start in range(0, len(tokens), chunk):
        part = tokens[start:start + chunk]
        keep = [p - start for p in rows if start <= p < start + len(part)]
        if tap is not None:
            tap.select([p - start for p in boundary_rows if start <= p < start + len(part)])
        logits = model(mx.array(part)[None], cache=cache)[0]
        if logits.dtype != mx.float32:
            raise PrecisionError(f"the logits are {logits.dtype}, not float32")
        kept = []
        if keep:
            selected = logits[mx.array(keep)]
            kept = [selected - mx.logsumexp(selected, axis=-1, keepdims=True)]
        mx.eval(*kept, *(tap.arrays() if tap is not None else []), [c.state for c in cache])
        if kept:
            out.append(np.array(kept[0]))
        if tap is not None and (h := tap.take()) is not None:
            hidden.append(h)
        del logits, kept
        mx.clear_cache()
    return np.concatenate(out), (np.concatenate(hidden) if hidden else None)


def top_two(lp):
    """Per row of fp32 log-probabilities (rows, V): the top-1 and runner-up ids and the gap between them. The rows are
    changed only while a row's top-1 is set aside."""
    import numpy as np

    ids, gaps = np.zeros((len(lp), 2), np.int32), np.zeros(len(lp), np.float32)
    for r, row in enumerate(lp):
        first = int(np.argmax(row))
        kept, row[first] = row[first], -np.inf
        second = int(np.argmax(row))
        row[first] = kept
        ids[r], gaps[r] = (first, second), row[first] - row[second]
    return ids, gaps


def evaluated(protocol, tokens, index):
    """A text's tokens as evaluated, and its evaluated positions as ranges [start, end)."""
    tf = protocol["teacher_forced"]
    positions = tf["positions"]
    if "bands" in tf:
        end = tf["bands"][-1][1]
        ranges = [[e - positions, e] for _, e in tf["bands"]]
    elif "prefill" in tf:
        end = tf["prefill"][index] + positions
        ranges = [[tf["prefill"][index], end]]
    else:
        end = len(tokens)
        ranges = [[end - positions, end]]
    if len(tokens) < end or ranges[0][0] < 0:
        raise ValueError(f"text {index} has {len(tokens)} tokens, too few for {positions} positions per range "
                         f"ending at {end}")
    return tokens[:end], ranges


def build(path, job, out, log=print):
    """Run reference mode on a job's texts (job: {"dataset", "items", "protocol"}); writes logprobs.npy (and
    boundaries.npy) and build.json into `out`."""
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
    protocol, items = job["protocol"], job["items"]
    chunk, continuation, boundaries = protocol.get("chunk"), protocol.get("continuation"), protocol.get("boundaries")
    repeat_all = protocol.get("repeat", "every text") == "every text"
    texts = [evaluated(protocol, prompts.render(tokenizer, item), i) for i, item in enumerate(items)]
    per_text = sum(e - s for s, e in texts[0][1])
    vocab = model(mx.array(texts[0][0][:1])[None]).shape[-1]
    logprobs = np.lib.format.open_memmap(out / "logprobs.npy", "w+", np.float16, (len(texts), per_text, vocab))
    hidden_file, entries = None, []
    tops = margins = None
    if protocol.get("top2"):
        tops = np.lib.format.open_memmap(out / "top2.npy", "w+", np.int32, (len(texts), per_text, 2))
        margins = np.lib.format.open_memmap(out / "margins.npy", "w+", np.float32, (len(texts), per_text))
    tap = LayerTap(model, boundaries["layers"]) if boundaries else None
    try:
        with wired_limit(model, [generation_stream]):
            for index, (tokens, ranges) in enumerate(texts):
                rows = [p for s, e in ranges for p in range(s, e)]
                if len(rows) != per_text:
                    raise ValueError(f"text {index} has {len(rows)} evaluated positions, not {per_text}")
                b_rows = rows[:boundaries["positions"]] if boundaries else []
                if chunk:
                    lp, hidden = chunked(model, tokens, rows, chunk, tap, b_rows)
                    repeat = None
                    if repeat_all or index == 0:
                        again, _ = chunked(model, tokens, rows, chunk)
                        repeat = float(np.abs(lp - again).max())
                else:
                    if tap is not None:
                        tap.select([p for p in b_rows])
                    current = teacher_forced(model, tokens, len(rows))
                    mx.eval(current, *(tap.arrays() if tap is not None else []))
                    hidden = tap.take() if tap is not None else None
                    repeat = mx.abs(current - teacher_forced(model, tokens, len(rows))).max().item()
                    lp = np.array(current)
                row = lp.astype(np.float16)
                if not (np.isfinite(row).all() and np.isfinite(lp).all()):
                    raise PrecisionError(f"text {index}: log-probabilities that are not finite")
                logprobs[index] = row
                if tops is not None:
                    tops[index], margins[index] = top_two(lp)
                if boundaries:
                    if hidden is None or hidden.shape[0] != len(b_rows) or not np.isfinite(hidden).all():
                        raise PrecisionError(f"text {index}: boundary hidden states missing or not finite")
                    if hidden_file is None:
                        hidden_file = np.lib.format.open_memmap(
                            out / "boundaries.npy", "w+", np.float32, (len(texts), *hidden.shape))
                    hidden_file[index] = hidden
                entry = {"index": index, "tokens": tokens, "evaluated": ranges if len(ranges) > 1 else ranges[0],
                         "repeat_max_abs_diff": repeat}
                if continuation:
                    entry["continuation"], entry["continuation_margins"] = greedy(model, tokens,
                                                                                  continuation["tokens"])
                entries.append(entry)
                margin = min(entry["continuation_margins"]) if continuation else None
                log(f"  text {index}: {len(tokens)} tokens, {len(rows)} positions"
                    + (f", continuation margin min {margin:.3g}" if margin is not None else ""))
    finally:
        if tap is not None:
            tap.close()
    logprobs.flush()
    build = {"settings": {"mode": MODE, "device": str(mx.default_device()), "activations": "float32",
                          "logits": "float32", "cast_arrays": cast,
                          "tf32": {"MLX_ENABLE_TF32": os.environ.get("MLX_ENABLE_TF32"),
                                   "matmul_error": matmul_error, "limit": TF32_LIMIT}},
             "versions": {"mlx": mx.__version__, "mlx_lm": importlib.metadata.version("mlx-lm")},
             "prompts": entries,
             "logprobs": {"file": "logprobs.npy", "dtype": "float16", "shape": list(logprobs.shape)},
             "build_s": round(time.perf_counter() - start, 1), "mlx_peak_bytes": int(mx.get_peak_memory())}
    if tops is not None:
        tops.flush()
        margins.flush()
        build["top2"] = {"file": "top2.npy", "margins": "margins.npy", "dtype": "float32"}
    if boundaries:
        hidden_file.flush()
        build["boundaries"] = {"file": "boundaries.npy", "dtype": "float32", "shape": list(hidden_file.shape),
                               "layers": list(boundaries["layers"])}
    (out / "build.json").write_text(json.dumps(build) + "\n", encoding="utf-8")
    return build


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soliton_harness.eval.reference")
    ap.add_argument("--checkpoint", required=True, type=pathlib.Path, help="a local checkpoint directory")
    ap.add_argument("--job", required=True, type=pathlib.Path, help="the job: dataset, items and protocol (JSON)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args(argv)
    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        build(args.checkpoint, job, args.out, log=lambda line: print(line, file=sys.stderr, flush=True))
    except (PrecisionError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
