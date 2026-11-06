"""Verdicts for performance comparisons: ratio of means, Welch's t-test and a noise floor.

The unit of replication is one run: each side contributes one statistic per run (for example that run's
mean decode tok/s). A is the baseline and B the candidate, and ratio = mean(B) / mean(A).

    noise   = max(se_ratio, relative_noise_floor * ratio)      se_ratio by the delta method
    better  : the gain exceeds 2 * noise and Welch's test rejects equality at alpha
    worse   : the same in the other direction
    within_noise : |ratio - 1| <= 2 * noise
    inconclusive : fewer than MIN_RUNS runs on a side, or a difference beyond the noise that the test
                   does not confirm (collect more runs)

For a metric to minimize (latency, energy), a ratio below 1 is the gain.

Paired runs (`compare_paired`: run i of each side on the same prompt, as W8's rounds are, ADR-046) are judged on their
per-prompt log ratios d_i = ln(B_i / A_i): ratio = exp(mean d), the geometric mean of the per-prompt ratios, its
standard error ratio * sd(d) / sqrt(n), and Student's t on mean d with n - 1 degrees of freedom, with the same noise
and verdict rule; the spread between prompts, which both sides share, is then not taken for noise.
"""
import math
from dataclasses import dataclass

import numpy as np

MIN_RUNS = 3
ALPHA = 0.05
DIRECTIONS = ("maximize", "minimize")


@dataclass(frozen=True)
class Comparison:
    verdict: str
    ratio: float
    se_ratio: float
    noise: float
    t: float
    df: float
    p_value: float
    n_baseline: int
    n_candidate: int
    reason: str


def runs(values, side):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{side}: expected a non-empty list of finite run statistics")
    if np.any(a <= 0):
        raise ValueError(f"{side}: run statistics must be positive")
    return a


def ratio_and_se(a, b):
    """mean(b) / mean(a) and its standard error by the delta method (needs at least 2 runs a side)."""
    ma, mb = a.mean(), b.mean()
    ratio = mb / ma
    se = ratio * math.sqrt(a.var(ddof=1) / (a.size * ma**2) + b.var(ddof=1) / (b.size * mb**2))
    return float(ratio), float(se)


def betacf(a, b, x, eps=1e-15, max_iter=1000):
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300

    def guard(v):
        return tiny if abs(v) < tiny else v

    c, d = 1.0, 1.0 / guard(1.0 - (a + b) * x / (a + 1.0))
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((a - 1 + m2) * (a + m2)),
                   -(a + m) * (a + b + m) * x / ((a + m2) * (a + 1 + m2))):
            d = 1.0 / guard(1.0 + aa * d)
            c = guard(1.0 + aa / c)
            h *= d * c
        if abs(d * c - 1.0) < eps:
            return h
    raise ArithmeticError("the incomplete beta function did not converge")


def betainc(a, b, x):
    """The regularized incomplete beta function I_x(a, b), for a, b > 0 and 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * betacf(a, b, x) / a
    return 1.0 - front * betacf(b, a, 1.0 - x) / b


def t_two_sided(t, df):
    """P(|T| >= |t|) for Student's t with `df` degrees of freedom; `df` may be fractional."""
    if math.isinf(t):
        return 0.0
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def welch(a, b):
    """Welch's t statistic for mean(b) - mean(a), the Welch–Satterthwaite df and the two-sided p-value."""
    sa, sb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    diff = float(b.mean() - a.mean())
    if sa + sb == 0.0:
        t = 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
        return t, float(a.size + b.size - 2), 1.0 if diff == 0.0 else 0.0
    t = diff / math.sqrt(sa + sb)
    df = (sa + sb) ** 2 / (sa**2 / (a.size - 1) + sb**2 / (b.size - 1))
    return float(t), float(df), t_two_sided(t, df)


def compare(baseline, candidate, *, direction, relative_noise_floor, alpha=ALPHA, min_runs=MIN_RUNS):
    """Judge `candidate` against `baseline`, each a list of per-run statistics of one metric."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    if not 0.0 <= relative_noise_floor < 1.0:
        raise ValueError("relative_noise_floor must be in [0, 1)")
    a, b = runs(baseline, "baseline"), runs(candidate, "candidate")
    if min(a.size, b.size) < max(min_runs, 2):
        ratio = float(b.mean() / a.mean())
        return Comparison("inconclusive", ratio, math.inf, math.inf, math.nan, math.nan, math.nan, a.size, b.size,
                          f"fewer than {max(min_runs, 2)} runs on a side")
    ratio, se = ratio_and_se(a, b)
    noise = max(se, relative_noise_floor * ratio)
    t, df, p = welch(a, b)
    gain = ratio - 1.0 if direction == "maximize" else 1.0 - ratio
    if abs(ratio - 1.0) <= 2.0 * noise:
        verdict, reason = "within_noise", f"|ratio - 1| = {abs(ratio - 1.0):.4g} <= 2 x noise = {2.0 * noise:.4g}"
    elif p < alpha:
        verdict = "better" if gain > 0 else "worse"
        reason = f"|ratio - 1| = {abs(ratio - 1.0):.4g} > 2 x noise = {2.0 * noise:.4g}, Welch p = {p:.3g}"
    else:
        verdict = "inconclusive"
        reason = f"difference beyond 2 x noise but Welch p = {p:.3g} >= {alpha}; collect more runs"
    return Comparison(verdict, ratio, se, noise, t, df, p, a.size, b.size, reason)


def paired_t(d):
    """Student's t for the mean of paired differences `d`, its n - 1 degrees of freedom and the two-sided p-value."""
    sd, mean = float(d.std(ddof=1)), float(d.mean())
    if sd == 0.0:
        t = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
        return t, float(d.size - 1), 1.0 if mean == 0.0 else 0.0
    t = mean / (sd / math.sqrt(d.size))
    return float(t), float(d.size - 1), t_two_sided(t, d.size - 1)


def compare_paired(baseline, candidate, *, direction, relative_noise_floor, alpha=ALPHA, min_runs=MIN_RUNS):
    """Judge `candidate` against `baseline` from paired run statistics, pair i of each list measured on the same
    prompt, on the per-prompt log ratios d = ln(candidate / baseline): ratio = exp(mean d) (the geometric mean of the
    per-prompt ratios), its standard error ratio * sd(d) / sqrt(n), Student's t on mean d (n - 1 degrees of freedom),
    and compare's noise and verdict rule."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    if not 0.0 <= relative_noise_floor < 1.0:
        raise ValueError("relative_noise_floor must be in [0, 1)")
    a, b = runs(baseline, "baseline"), runs(candidate, "candidate")
    if a.size != b.size:
        raise ValueError("paired statistics come in pairs: one baseline and one candidate statistic each")
    d = np.log(b / a)
    ratio = float(math.exp(d.mean()))
    if a.size < max(min_runs, 2):
        return Comparison("inconclusive", ratio, math.inf, math.inf, math.nan, math.nan, math.nan, a.size, b.size,
                          f"fewer than {max(min_runs, 2)} pairs")
    se = ratio * float(d.std(ddof=1)) / math.sqrt(d.size)
    noise = max(se, relative_noise_floor * ratio)
    t, df, p = paired_t(d)
    gain = ratio - 1.0 if direction == "maximize" else 1.0 - ratio
    if abs(ratio - 1.0) <= 2.0 * noise:
        verdict, reason = "within_noise", f"|ratio - 1| = {abs(ratio - 1.0):.4g} <= 2 x noise = {2.0 * noise:.4g}"
    elif p < alpha:
        verdict = "better" if gain > 0 else "worse"
        reason = f"|ratio - 1| = {abs(ratio - 1.0):.4g} > 2 x noise = {2.0 * noise:.4g}, paired t p = {p:.3g}"
    else:
        verdict = "inconclusive"
        reason = f"difference beyond 2 x noise but paired t p = {p:.3g} >= {alpha}; collect more runs"
    return Comparison(verdict, ratio, se, noise, t, df, p, a.size, b.size, reason)


def against_reference(reference, values, *, relative_noise_floor):
    """Whether repeated measurements reproduce one recorded value.

    Returns (verdict, ratio, noise), with ratio = mean(values) / reference and noise = max(standard error
    of the ratio, relative_noise_floor * ratio). The verdict is `inconclusive` when the measurements are
    too spread to judge (a standard error above twice the floor), else `reproduced` if |ratio - 1| <=
    2 * noise and `differs` otherwise.
    """
    a = runs(values, "measurements")
    if not reference > 0:
        raise ValueError("the reference must be positive")
    ratio = float(a.mean() / reference)
    se = ratio * float(a.std(ddof=1) / a.mean()) / math.sqrt(a.size) if a.size > 1 else 0.0
    noise = max(se, relative_noise_floor * ratio)
    if se > 2.0 * relative_noise_floor * ratio:
        return "inconclusive", ratio, noise
    return ("reproduced" if abs(ratio - 1.0) <= 2.0 * noise else "differs"), ratio, noise


def noise_floor(values):
    """Relative run-to-run noise of one configuration measured repeatedly (A/A): std / mean of its runs."""
    a = runs(values, "runs")
    if a.size < 2:
        raise ValueError("a noise floor needs at least 2 runs")
    return float(a.std(ddof=1) / a.mean())


def bootstrap_ci(values, statistic=np.mean, level=0.95, resamples=10_000, seed=0):
    """Percentile bootstrap interval of `statistic` over runs (runs are resampled, never tokens).

    `statistic` takes an array and `axis`, for example np.mean or functools.partial(np.percentile, q=90).
    """
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("expected a non-empty list of finite values")
    rng = np.random.default_rng(seed)
    estimates = statistic(a[rng.integers(0, a.size, size=(resamples, a.size))], axis=1)
    low, high = np.quantile(estimates, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(low), float(high)


def summarize(values, level=0.95, seed=0):
    """The aggregate fields of a `result` record for one metric at one operating point."""
    a = runs(values, "runs")
    p50, p90, p99 = np.percentile(a, [50, 90, 99])
    low, high = bootstrap_ci(a, level=level, seed=seed)
    return {"n_runs": int(a.size), "mean": float(a.mean()), "p50": float(p50), "p90": float(p90),
            "p99": float(p99), "ci": {"low": low, "high": high, "level": level}}
