"""Benchmark workloads and the per-trial metrics computed from token timestamps.

A run is one process with one model loaded. Each run executes `warmup` trials, kept as samples but
excluded from results, then `trials` measured ones; the run's statistic is the mean over its measured
trials, and verdicts compare runs (stats.compare).
"""
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Workload:
    name: str
    points: tuple  # (prompt tokens, generated tokens) per operating point
    runs: int
    trials: int
    warmup: int
    purpose: str


WORKLOADS = {w.name: w for w in [
    Workload("W1", ((512, 1024),), runs=3, trials=5, warmup=1, purpose="parity with mlx_lm.benchmark"),
    Workload("W1-short", ((512, 128),), runs=3, trials=3, warmup=1, purpose="W1 for iteration"),
    Workload("W2", ((4096, 128),), runs=3, trials=3, warmup=1, purpose="prefill-dominated"),
    Workload("W3", tuple((p, g) for p in (64, 512, 2048) for g in (128, 512)), runs=3, trials=1, warmup=1,
             purpose="chunked prefill and partial chunks"),
    Workload("W6", ((8000, 128),), runs=3, trials=1, warmup=1, purpose="context near the largest bucket"),
]}

# name, unit, direction
METRICS = [("decode_tok_s", "tok/s", "maximize"), ("ttft_ms", "ms", "minimize"),
           ("prefill_tok_s", "tok/s", "maximize"), ("itl_p50_ms", "ms", "minimize"),
           ("itl_p90_ms", "ms", "minimize")]


def trial_metrics(token_times_ns, prompt_tokens):
    """Metrics of one trial from each generated token's time since the request started (ns).

    TTFT is the first token's time; prefill throughput is prompt tokens over TTFT; decode throughput is
    (generated - 1) over the time from the first to the last token; inter-token latencies are the gaps.
    """
    if not token_times_ns or any(b < a for a, b in zip(token_times_ns, token_times_ns[1:], strict=False)):
        raise ValueError("token times must be non-empty and non-decreasing")
    first, last = token_times_ns[0], token_times_ns[-1]
    gaps = [(b - a) / 1e6 for a, b in zip(token_times_ns, token_times_ns[1:], strict=False)]
    metrics = {"ttft_ms": first / 1e6, "prefill_tok_s": prompt_tokens / (first / 1e9)}
    if len(gaps) >= 1 and last > first:
        deciles = statistics.quantiles(gaps, n=10) if len(gaps) > 1 else [gaps[0]] * 9
        metrics.update({"decode_tok_s": (len(token_times_ns) - 1) / ((last - first) / 1e9),
                        "itl_p50_ms": statistics.median(gaps), "itl_p90_ms": deciles[8]})
    return metrics
