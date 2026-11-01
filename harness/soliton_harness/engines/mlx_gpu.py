"""The `mlx/gpu` engine: stock mlx-lm on the GPU, Soliton's primary baseline.

The harness runs it as its own process (`python -m soliton_harness.engines.mlx_gpu ...`) so that exactly one
model is resident. It loads the checkpoint, runs warm-up and measured trials of one operating point on random
prompt tokens (drawn as `mlx_lm.benchmark` draws them) with greedy sampling, timestamps every generated token
on the harness's clock, and prints its measurements as one JSON line after RESULT_PREFIX.
"""
import argparse
import json
import os
import pathlib
import resource
import sys
import time

from .. import checkpoints, hardware

ENGINE = "mlx/gpu"
RESULT_PREFIX = "soliton-engine-result "


def run(path, prompt_tokens, generate, trials, warmup, seed):
    """Load the model and run the trials; returns the measurements as a JSON-ready dict."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step, generation_stream, wired_limit

    start = time.perf_counter_ns()
    model, _ = load(str(path))
    load_ns = time.perf_counter_ns() - start
    mx.random.seed(seed)
    prompt = mx.random.randint(0, checkpoints.vocab_size(path), (prompt_tokens,))
    mx.eval(prompt)
    mx.reset_peak_memory()
    results = []
    with wired_limit(model, [generation_stream]):
        for trial in range(warmup + trials):
            times, begin = [], time.perf_counter_ns()
            for _token, _ in generate_step(prompt, model, max_tokens=generate):  # greedy: no sampler
                times.append(time.perf_counter_ns() - begin)
            results.append({"warmup": trial < warmup, "token_times_ns": times})
            mx.clear_cache()
    try:
        footprint = hardware.peak_footprint(os.getpid())
    except hardware.HardwareError:
        footprint = None  # the samples are kept without it
    return {"engine": ENGINE, "load_ns": load_ns, "trials": results, "seed": seed,
            "phys_footprint_peak_bytes": footprint,
            "mlx_peak_bytes": int(mx.get_peak_memory()),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "versions": {"mlx": mx.__version__}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soliton_harness.engines.mlx_gpu")
    ap.add_argument("--checkpoint", required=True, type=pathlib.Path, help="a local checkpoint directory")
    ap.add_argument("--prompt-tokens", type=int, required=True)
    ap.add_argument("--generate", type=int, required=True)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    result = run(args.checkpoint, args.prompt_tokens, args.generate, args.trials, args.warmup, args.seed)
    print(RESULT_PREFIX + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
