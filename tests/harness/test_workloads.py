"""soliton_harness.workloads: workload definitions and the metrics of one trial."""
import pytest

from soliton_harness import workloads

MS = 1_000_000


def test_trial_metrics_from_token_times():
    metrics = workloads.trial_metrics([100 * MS, 140 * MS, 180 * MS, 220 * MS, 260 * MS], 512)
    assert metrics["ttft_ms"] == 100
    assert metrics["prefill_tok_s"] == pytest.approx(5120)
    assert metrics["decode_tok_s"] == pytest.approx(4 / 0.16)
    assert metrics["itl_p50_ms"] == pytest.approx(40)
    assert metrics["itl_p90_ms"] == pytest.approx(40)


def test_inter_token_latency_percentiles_follow_the_gaps():
    times = [50 * MS + i * 10 * MS for i in range(10)] + [200 * MS]
    metrics = workloads.trial_metrics(times, 64)
    assert metrics["itl_p50_ms"] == pytest.approx(10)
    assert metrics["itl_p90_ms"] > metrics["itl_p50_ms"]


def test_one_token_has_no_decode_metrics():
    assert set(workloads.trial_metrics([300 * MS], 512)) == {"ttft_ms", "prefill_tok_s"}


@pytest.mark.parametrize("times", [[], [200 * MS, 100 * MS]])
def test_token_times_must_be_non_empty_and_ordered(times):
    with pytest.raises(ValueError):
        workloads.trial_metrics(times, 512)


def test_workloads_name_their_operating_points():
    assert workloads.WORKLOADS["W1"].points == ((512, 1024),)
    assert workloads.WORKLOADS["W1-short"].points == ((512, 128),)
    assert {m for m, _, _ in workloads.METRICS} == set(workloads.trial_metrics([MS, 2 * MS, 3 * MS], 8))


def test_a_rounds_prompt_is_drawn_from_its_seed_over_the_whole_vocabulary():
    a = workloads.prompt_tokens(3, 4096, 1024)
    assert a == workloads.prompt_tokens(3, 4096, 1024) != workloads.prompt_tokens(4, 4096, 1024)
    assert len(a) == 4096 and min(a) >= 0 and max(a) < 1024 and len(set(a)) > 1000
    assert workloads.prompt_tokens(3, 64, 1024) == a[:64]
    with pytest.raises(ValueError):
        workloads.prompt_tokens(0, 0, 1024)


def test_every_metric_has_a_unit_a_direction_and_a_noise_floor():
    names = {m for m, _, _ in workloads.METRICS + workloads.RUN_METRICS + workloads.ENERGY_METRICS}
    assert names == set(workloads.DIRECTIONS) == set(workloads.UNITS) == set(workloads.NOISE_FLOORS)
