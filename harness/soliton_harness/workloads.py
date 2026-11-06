"""Benchmark workloads, the metrics computed from token timestamps, and each run's random prompt.

A run is one process with one model loaded. Each run executes `warmup` trials, kept as samples but
excluded from results, then `trials` measured ones; the run's statistic is the mean over its measured
trials, and verdicts compare runs (stats.compare).

A workload's prompts are random ids, drawn afresh for each round (ADR-040), or, for a workload that names a content
prompt set (`prompts`, W8), that set's prompts (ADR-046): an operating point is then a content type and a generation
length, and round r of a point runs the r-th prompt of its type in the set's main split, so that its rounds walk the
type's prompts and a run's prompt is a set's prompt, never a draw.
"""
import random
import statistics
from dataclasses import dataclass

CONTENT_TYPES = ("prose", "code_copy", "chat", "random")   # content_prompts.TYPES, which imports this module


@dataclass(frozen=True)
class Workload:
    name: str
    points: tuple  # (prompt tokens, generated tokens) per operating point; with `prompts`, (content type, generated)
    runs: int
    trials: int
    warmup: int
    purpose: str
    prompts: str | None = None  # a content prompt set (content_prompts) whose main split the rounds walk


WORKLOADS = {w.name: w for w in [
    Workload("W1", ((512, 1024),), runs=3, trials=5, warmup=1, purpose="parity with mlx_lm.benchmark"),
    Workload("W1-short", ((512, 128),), runs=3, trials=3, warmup=1, purpose="W1 for iteration"),
    Workload("W2", ((4096, 128),), runs=3, trials=3, warmup=1, purpose="prefill-dominated"),
    Workload("W3", tuple((p, g) for p in (64, 512, 2048) for g in (128, 512)), runs=3, trials=1, warmup=1,
             purpose="chunked prefill and partial chunks"),
    Workload("W6", ((8000, 128),), runs=3, trials=1, warmup=1, purpose="context near the largest bucket"),
    Workload("W8", tuple((t, 512) for t in CONTENT_TYPES), runs=12, trials=1, warmup=1,
             purpose="speculative decoding's text: each content type's 12 prompts", prompts="content-v1"),
]}


def operating_point(workload, point):
    """A point's record form: prompt and generated tokens, or a content workload's set, content type and generated
    tokens."""
    if workload.prompts is None:
        return {"prompt_tokens": point[0], "generate_tokens": point[1]}
    return {"prompt_set": workload.prompts, "content_type": point[0], "generate_tokens": point[1]}

# name, unit, direction: the metrics of each trial, from its token timestamps
METRICS = [("decode_tok_s", "tok/s", "maximize"), ("ttft_ms", "ms", "minimize"),
           ("prefill_tok_s", "tok/s", "maximize"), ("itl_p50_ms", "ms", "minimize"),
           ("itl_p90_ms", "ms", "minimize")]
# name, unit, direction: the metrics of each run as a whole (its load, its memory) and of each energy run
RUN_METRICS = [("load_ms", "ms", "minimize"), ("memory_gb", "GB", "minimize"), ("peak_footprint_gb", "GB", "minimize"),
               ("wired_growth_gb", "GB", "minimize")]
ENERGY_METRICS = [("energy_per_token_mj", "mJ/tok", "minimize")]
DIRECTIONS = {name: direction for name, _, direction in METRICS + RUN_METRICS + ENERGY_METRICS}
UNITS = {name: unit for name, unit, _ in METRICS + RUN_METRICS + ENERGY_METRICS}

# Relative run-to-run noise floor per metric, for verdicts (stats.compare): the M1 task contract's `relative_noise`
# where it names the metric (decode, TTFT, energy, footprint), the timing value for the other timings.
NOISE_FLOORS = {"decode_tok_s": 0.03, "ttft_ms": 0.03, "prefill_tok_s": 0.03, "itl_p50_ms": 0.03, "itl_p90_ms": 0.03,
                "load_ms": 0.03, "memory_gb": 0.01, "peak_footprint_gb": 0.01, "wired_growth_gb": 0.01,
                "energy_per_token_mj": 0.05}


def trial_metrics(token_times_ns, prompt_tokens):
    """Metrics of one trial from each generated token's time since the request started (ns).

    TTFT is the first token's time; prefill throughput is prompt tokens over TTFT; decode throughput is
    (generated - 1) over the time from the first to the last token; inter-token latencies are the gaps.
    """
    if not token_times_ns or any(b < a for a, b in zip(token_times_ns, token_times_ns[1:], strict=False)):
        raise ValueError("token times must be non-empty and non-decreasing")
    if token_times_ns[0] <= 0:
        raise ValueError("the first token comes after the request starts")
    first, last = token_times_ns[0], token_times_ns[-1]
    gaps = [(b - a) / 1e6 for a, b in zip(token_times_ns, token_times_ns[1:], strict=False)]
    metrics = {"ttft_ms": first / 1e6, "prefill_tok_s": prompt_tokens / (first / 1e9)}
    if len(gaps) >= 1 and last > first:
        deciles = statistics.quantiles(gaps, n=10) if len(gaps) > 1 else [gaps[0]] * 9
        metrics.update({"decode_tok_s": (len(token_times_ns) - 1) / ((last - first) / 1e9),
                        "itl_p50_ms": statistics.median(gaps), "itl_p90_ms": deciles[8]})
    return metrics


def prompt_tokens(seed, count, vocab):
    """A run's random prompt: `count` token ids drawn uniformly from [0, vocab), as mlx_lm.benchmark draws its
    prompts, by Python's generator seeded with `seed`. The harness draws it once and gives every engine of a
    comparison the same ids."""
    if count < 1 or vocab < 1:
        raise ValueError("a prompt has at least one token from a non-empty vocabulary")
    rng = random.Random(seed)
    return [rng.randrange(vocab) for _ in range(count)]
