"""The `mlx/gpu` engine: stock mlx-lm on the GPU, Soliton's primary baseline.

The harness runs it as its own process (`python -m soliton_harness.engines.mlx_gpu ...`) so that exactly one
model is resident. It loads the checkpoint, runs warm-up and measured trials of one operating point on the prompt
the harness drew for the run (`--prompt-file`, the token ids every engine of a comparison gets) with greedy
sampling, timestamps every generated token on the harness's clock, and prints its measurements as one JSON line
after RESULT_PREFIX. Nothing it runs between a trial's start and its last token forks or spawns.
"""
import argparse
import json
import os
import pathlib
import resource
import sys
import time

from .. import hardware

ENGINE = "mlx/gpu"
RESULT_PREFIX = "soliton-engine-result "


def run(path, prompt_ids, generate, trials, warmup):
    """Load the model and run the trials; returns the measurements as a JSON-ready dict."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step, generation_stream, wired_limit

    start = time.perf_counter_ns()
    model, _ = load(str(path))
    load_ns = time.perf_counter_ns() - start
    prompt = mx.array(prompt_ids, dtype=mx.int32)  # the dtype of mlx_lm.benchmark's random prompts
    mx.eval(prompt)
    mx.reset_peak_memory()
    results = []
    with wired_limit(model, [generation_stream]):
        for trial in range(warmup + trials):
            times, tokens = [], []
            wall, begin = time.time_ns(), time.perf_counter_ns()
            for token, _ in generate_step(prompt, model, max_tokens=generate):  # greedy: no sampler
                times.append(time.perf_counter_ns() - begin)
                tokens.append(token)
            # generate_step starts the step after the last token before it yields that token; wait for it here, after
            # the trial's last time, or the next trial's prefill queues behind it (mlx_lm.benchmark's generations each
            # end in wired_limit's synchronize)
            mx.synchronize(generation_stream)
            results.append({"warmup": trial < warmup, "token_times_ns": times, "wall_start_ns": wall,
                            "tokens": [int(t) for t in tokens]})
            mx.clear_cache()
    try:
        footprint = hardware.peak_footprint(os.getpid())
    except hardware.HardwareError:
        footprint = None  # the samples are kept without it
    return {"engine": ENGINE, "load_ns": load_ns, "trials": results, "prompt_tokens": len(prompt_ids),
            "generate": generate, "phys_footprint_peak_bytes": footprint,
            "mlx_peak_bytes": int(mx.get_peak_memory()),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "versions": {"mlx": mx.__version__}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soliton_harness.engines.mlx_gpu")
    ap.add_argument("--checkpoint", required=True, type=pathlib.Path, help="a local checkpoint directory")
    ap.add_argument("--prompt-file", required=True, type=pathlib.Path, help="the prompt's token ids, a JSON array")
    ap.add_argument("--generate", type=int, required=True)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args(argv)
    prompt_ids = json.loads(args.prompt_file.read_text(encoding="utf-8"))
    if not prompt_ids or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in prompt_ids):
        ap.error("the prompt file must hold a non-empty JSON array of token ids")
    result = run(args.checkpoint, prompt_ids, args.generate, args.trials, args.warmup)
    print(RESULT_PREFIX + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
