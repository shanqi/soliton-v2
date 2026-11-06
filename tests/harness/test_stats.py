"""soliton_harness.stats: verdicts on synthetic data with known answers.

Synthetic runs have a 1.5% run-to-run spread and 5 runs per side; the noise floor is 3%, the initial
`relative_noise` of the M1 metrics.
"""
import functools
import math

import numpy as np
import pytest

from soliton_harness import records, stats

FLOOR = 0.03
# Two-sided 5% critical values of Student's t.
T_CRITICAL = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (10, 2.228), (30, 2.042), (10_000, 1.9602)]


def runs(seed, mean, spread=0.015, n=5):
    return np.random.default_rng(seed).normal(mean, spread * mean, size=n)


@pytest.mark.parametrize("df, t", T_CRITICAL)
def test_two_sided_p_value_matches_t_tables(df, t):
    assert stats.t_two_sided(t, df) == pytest.approx(0.05, abs=5e-4)


@pytest.mark.parametrize("t", [0.1, 0.5, 1.0, 2.0, 5.0, 40.0])
def test_two_sided_p_value_matches_closed_forms(t):
    assert stats.t_two_sided(t, 1.0) == pytest.approx(1 - 2 / math.pi * math.atan(t), rel=1e-9)  # Cauchy
    assert stats.t_two_sided(t, 2.0) == pytest.approx(1 - t / math.sqrt(2 + t * t), rel=1e-9)


def test_two_sided_p_value_limits():
    assert stats.t_two_sided(0.0, 7.0) == 1.0
    assert stats.t_two_sided(math.inf, 7.0) == 0.0
    assert stats.t_two_sided(-2.5, 4.4) == pytest.approx(stats.t_two_sided(2.5, 4.4))


@pytest.mark.parametrize("direction", stats.DIRECTIONS)
def test_a_a_comparisons_are_within_noise(direction):
    for seed in range(100):
        result = stats.compare(runs(seed, 100.0), runs(seed + 1000, 100.0), direction=direction,
                               relative_noise_floor=FLOOR)
        assert result.verdict == "within_noise", (seed, result)


@pytest.mark.parametrize("direction, shift, expected", [
    ("maximize", 1.10, "better"), ("maximize", 0.90, "worse"),
    ("minimize", 0.90, "better"), ("minimize", 1.10, "worse"),
])
def test_ten_percent_shifts_are_detected(direction, shift, expected):
    for seed in range(100):
        result = stats.compare(runs(seed, 100.0), runs(seed + 1000, 100.0 * shift), direction=direction,
                               relative_noise_floor=FLOOR)
        assert result.verdict == expected, (seed, result)


def test_shifts_inside_the_noise_floor_are_not_claimed():
    result = stats.compare([100.0, 100.1, 99.9], [104.0, 104.1, 103.9], direction="maximize",
                           relative_noise_floor=FLOOR)
    assert result.p_value < 1e-4 and result.verdict == "within_noise"


def test_too_few_runs_are_inconclusive():
    result = stats.compare([100.0, 101.0], [120.0, 121.0], direction="maximize", relative_noise_floor=FLOOR)
    assert result.verdict == "inconclusive" and "fewer than 3 runs" in result.reason


def test_a_difference_the_test_does_not_confirm_is_inconclusive():
    # Beyond 2 x noise, but with about 2.9 degrees of freedom Welch's test does not reject at 0.05.
    result = stats.compare([100.0, 101.0, 99.0], [104.0, 106.0, 102.0], direction="maximize", relative_noise_floor=0.0)
    assert result.verdict == "inconclusive"
    assert abs(result.ratio - 1.0) > 2.0 * result.noise
    assert result.df == pytest.approx(2.941, abs=1e-3) and result.t == pytest.approx(3.098, abs=1e-3)
    assert 0.05 < result.p_value < 0.06


def test_ratio_standard_error_by_the_delta_method():
    a, b = np.array([100.0, 101.0, 99.0]), np.array([104.0, 106.0, 102.0])
    ratio, se = stats.ratio_and_se(a, b)
    assert ratio == pytest.approx(1.04)
    assert se == pytest.approx(1.04 * math.sqrt(1 / (3 * 100.0**2) + 4 / (3 * 104.0**2)))


def test_constant_runs():
    same = stats.compare([100.0] * 3, [100.0] * 3, direction="maximize", relative_noise_floor=FLOOR)
    apart = stats.compare([100.0] * 3, [110.0] * 3, direction="maximize", relative_noise_floor=FLOOR)
    assert (same.verdict, same.ratio, same.p_value) == ("within_noise", 1.0, 1.0)
    assert (apart.verdict, apart.p_value) == ("better", 0.0)


@pytest.mark.parametrize("bad", [[100.0, math.nan, 101.0], [100.0, 0.0, 101.0], [], [[100.0, 101.0]]])
def test_invalid_run_statistics_are_refused(bad):
    with pytest.raises(ValueError):
        stats.compare(bad, [100.0, 101.0, 102.0], direction="maximize", relative_noise_floor=FLOOR)


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError, match="direction"):
        stats.compare([1.0] * 3, [1.0] * 3, direction="higher", relative_noise_floor=FLOOR)
    with pytest.raises(ValueError, match="relative_noise_floor"):
        stats.compare([1.0] * 3, [1.0] * 3, direction="maximize", relative_noise_floor=1.5)


def test_noise_floor_is_the_relative_spread_of_repeated_runs():
    assert stats.noise_floor([97.0, 100.0, 103.0]) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        stats.noise_floor([100.0])


def test_bootstrap_interval_over_runs():
    values = runs(1, 100.0, n=8)
    low, high = stats.bootstrap_ci(values, seed=3)
    assert low <= values.mean() <= high
    assert (low, high) == stats.bootstrap_ci(values, seed=3)
    assert stats.bootstrap_ci([5.0, 5.0, 5.0]) == (5.0, 5.0)
    p90_low, p90_high = stats.bootstrap_ci(values, functools.partial(np.percentile, q=90))
    assert values.min() <= p90_low <= p90_high <= values.max()


def test_summary_fills_a_valid_result_record():
    summary = stats.summarize([10.0, 10.5, 9.8, 10.2, 10.1])
    record = {"kind": "result", "run_id": "3f2a9c1e7b6d5a40", "seq": 3, "engine": "soliton/coreml/ne",
              "workload": "W1", "operating_point": {"prompt_tokens": 512, "generate_tokens": 1024},
              "metric": "decode_tok_s", "unit": "tok/s", **summary}
    records.validate(record)
    assert summary["n_runs"] == 5 and summary["mean"] == pytest.approx(10.12)
    assert summary["ci"]["low"] <= summary["mean"] <= summary["ci"]["high"]


def test_paired_runs_find_a_shift_the_spread_between_prompts_hides():
    """Runs paired by prompt: levels spread 4x across twelve prompts, the candidate 8% slower on each. compare (Welch,
    unpaired) calls it within the noise; compare_paired finds it worse, its ratio the geometric mean of the
    per-prompt ratios."""
    levels = np.linspace(10.0, 40.0, 12)
    rng = np.random.default_rng(3)
    base = levels * (1 + rng.normal(0, 0.01, 12))
    cand = levels / 1.08 * (1 + rng.normal(0, 0.01, 12))
    assert stats.compare(base, cand, direction="maximize", relative_noise_floor=FLOOR).verdict == "within_noise"
    c = stats.compare_paired(base, cand, direction="maximize", relative_noise_floor=FLOOR)
    assert c.verdict == "worse" and c.ratio == pytest.approx(np.exp(np.mean(np.log(cand / base)))) and c.df == 11
    assert c.p_value < 1e-6 and c.se_ratio < 0.01


def test_paired_runs_of_one_configuration_land_within_noise():
    levels = np.linspace(10.0, 40.0, 12)
    rng = np.random.default_rng(4)
    a, b = levels * (1 + rng.normal(0, 0.01, 12)), levels * (1 + rng.normal(0, 0.01, 12))
    assert stats.compare_paired(a, b, direction="maximize", relative_noise_floor=FLOOR).verdict == "within_noise"
    same = stats.compare_paired(a, a, direction="minimize", relative_noise_floor=FLOOR)
    assert same.verdict == "within_noise" and same.ratio == 1.0 and same.p_value == 1.0 and same.se_ratio == 0.0


def test_paired_runs_need_pairs_and_enough_of_them():
    assert stats.compare_paired([10.0, 11.0], [9.0, 9.5], direction="maximize",
                                relative_noise_floor=FLOOR).verdict == "inconclusive"
    with pytest.raises(ValueError, match="come in pairs"):
        stats.compare_paired([10.0, 11.0, 12.0], [9.0, 9.5], direction="maximize", relative_noise_floor=FLOOR)
    exact = stats.compare_paired([10.0, 20.0, 30.0], [11.0, 22.0, 33.0], direction="maximize",
                                 relative_noise_floor=FLOOR)
    assert exact.verdict == "better" and exact.ratio == pytest.approx(1.1) and exact.p_value < 0.05
