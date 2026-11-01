"""soliton_harness.probes: the runner and profile (with stand-in probes), the Core ML helpers, the fingerprint.

The probes' device measurements themselves run in `soliton probe`, not here.
"""
import hashlib
import json
import pathlib
import subprocess
import sys

import pytest

from soliton_harness import hardware, probes, records, schemas, stats
from soliton_harness.probes import base, state_limits

RUN = pathlib.Path(__file__).resolve().parents[2] / "schemas" / "fixtures" / "valid" / "soliton-record" / "run.jsonl"
HELLO = json.loads(RUN.read_text().splitlines()[0])
FINGERPRINT = HELLO["fingerprint"]


def stand_in(name, experiments, profile, checks=()):
    class Probe:
        NAME, EXPERIMENTS = name, experiments

        @staticmethod
        def run(rounds, fingerprint, log):
            return base.ProbeResult(name, experiments, profile, {"rounds": rounds}, list(checks))

    return Probe


CALL_COST = stand_in("call-cost", ["EXP-0007"],
                     {"call_fixed_us": 180.0, "bandwidth_gbps": 70.0, "ne_min_weight_mb": 18.9},
                     [base.exact("Neural Engine cores", 16, 16), base.timing("fixed cost (us)", 182.0, [180.0, 181.0])])
STATE = stand_in("state-limits", ["EXP-0004"], {"state_limits": {"C1T_max_mb": ">=32", "CT1_max_mb": None,
                                                                 "input_max_mb": ">=32"}},
                 [base.exact("8 MiB C1T state", "failed", "ne")])


def run_probes(output, *modules):
    return probes.run([m.NAME for m in modules], output, rounds=2, log=lambda *_: None, fingerprint=FINGERPRINT,
                      modules={m.NAME: m for m in modules})


def test_the_profile_is_valid_and_points_at_kept_samples(tmp_path):
    output = tmp_path / "device-profile.json"
    _, profile = run_probes(output, CALL_COST)
    assert schemas.first_error("soliton-profile", profile) is None
    assert json.loads(output.read_text()) == profile
    samples = probes.samples_dir(output) / "call-cost.json"
    assert profile["probes"]["EXP-0007"] == "sha256:" + hashlib.sha256(samples.read_bytes()).hexdigest()
    assert profile["call_fixed_us"] == 180.0 and profile["device"]["ne_cores"] == FINGERPRINT["ne_cores"]


def test_a_later_run_keeps_the_other_probes_results(tmp_path):
    output = tmp_path / "device-profile.json"
    run_probes(output, CALL_COST)
    _, profile = run_probes(output, STATE)
    assert profile["call_fixed_us"] == 180.0 and profile["state_limits"]["C1T_max_mb"] == ">=32"
    assert set(profile["probes"]) == {"EXP-0004", "EXP-0007"}


def test_an_invalid_profile_is_refused_and_nothing_is_overwritten(tmp_path):
    output = tmp_path / "device-profile.json"
    run_probes(output, CALL_COST)
    before = output.read_text()
    with pytest.raises(probes.ProbeError, match="call_fixed_us"):
        run_probes(output, stand_in("call-cost", ["EXP-0007"], {"call_fixed_us": -1.0}))
    assert output.read_text() == before


def test_the_report_counts_reproduced_results():
    lines = []
    results = [CALL_COST.run(2, FINGERPRINT, None), STATE.run(2, FINGERPRINT, None)]
    assert probes.report(results, lines.append) is False
    assert lines[-1] == "reproduced 2 of 3 recorded results (1 differ, 0 inconclusive); 0 shown for information"
    assert any("DIFFERS" in line for line in lines)


def test_unknown_probes_are_refused():
    proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", "probe", "--only", "nope"],
                          capture_output=True, text=True)
    assert proc.returncode == 2 and "unknown probes nope" in proc.stdout


def test_reproduction_against_a_recorded_value():
    def verdict(values):
        return stats.against_reference(100.0, values, relative_noise_floor=0.03)[0]
    assert verdict([99.0, 101.0, 100.5]) == "reproduced"
    assert verdict([110.0, 110.5, 109.8]) == "differs"
    assert verdict([60.0, 140.0, 100.0]) == "inconclusive"  # too spread to judge either way
    result, ratio, noise = stats.against_reference(100.0, [104.0], relative_noise_floor=0.03)
    assert result == "reproduced" and ratio == pytest.approx(1.04) and noise == pytest.approx(0.0312)
    with pytest.raises(ValueError):
        stats.against_reference(0.0, [1.0, 2.0], relative_noise_floor=0.03)


def test_state_limit_summaries():
    def results(*outcomes):
        return {(1024, int(mib * 512), True, "cpu_and_ne", "C1T"): (o, "") for mib, o in outcomes}
    assert state_limits.limit(results((4, "ne"), (8, "ne"), (32, "ne")), True, "C1T") == ">=32"
    assert state_limits.limit(results((4, "ne"), (8, "failed")), True, "C1T") == 4.0
    assert state_limits.limit(results((4, "failed")), True, "C1T") is None


def test_placement_and_planned_residency_from_compute_plan_rows():
    coreml = pytest.importorskip("soliton_harness.probes.coreml")
    rows = [{"op": "conv", "preferred": "ne", "supported": ["cpu", "ne"], "cost": 0.75},
            {"op": "mul", "preferred": "ne", "supported": ["cpu", "ne"], "cost": 0.05},
            {"op": "reduce_sum", "preferred": "cpu", "supported": ["cpu"], "cost": 0.2}]
    assert coreml.placement(rows) == "mixed" and coreml.placement(rows, {"conv", "mul"}) == "ne"
    assert coreml.planned_residency(rows) == pytest.approx({"neural_engine": 0.8, "cpu": 0.2})
    rows[2]["cost"] = None
    assert coreml.planned_residency(rows) == pytest.approx({"neural_engine": 2 / 3, "cpu": 1 / 3})


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
def test_a_tiny_chain_converts_plans_and_times():
    import numpy as np

    from soliton_harness.probes import call_cost, coreml
    model = coreml.convert(call_cost.chain(64, 2, np.random.default_rng(0)))
    rows = coreml.planned_devices(model)
    assert [r["op"] for r in rows].count("conv") == 2
    assert coreml.placement(rows, {"conv"}) == "cpu"  # 16 KB of weights stays on the CPU (EXP-0007)
    feed = {"x": np.ones((1, 64, 1, 1), np.float16)}
    p50s = coreml.latency_us(model, feed, rounds=2, warmup_s=0.0, reps=5)
    assert len(p50s) == 2 and all(p > 0 for p in p50s)


def test_the_fingerprint_fits_a_hello_record():
    try:
        fingerprint = hardware.fingerprint()
    except hardware.HardwareError as exc:
        pytest.skip(f"no fingerprint here: {exc}")
    records.validate({**HELLO, "fingerprint": fingerprint})
