"""`soliton bench` on a real bundle through the native driver (`soliton-bench-driver run`) and the runtime's C ABI: the
tiny model's bundle on Core ML's CPU, W1-short, two arms of one engine (an A/A comparison) from the command line.
Every record validates; within a round both arms and every trial give the same greedy tokens; the runtime's counters
show each trial's prefill, its reload of the decode functions and a fixed number of calls per decode step. Nothing
runs on the Neural Engine. Skipped without a built driver and runtime library (`make build`)."""
import argparse
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "runtime"))
from test_prototype import packaged  # noqa: E402

from soliton_harness import bench, hardware, matrix, store  # noqa: E402
from soliton_runtime import binding  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    try:
        hardware.driver_path()
        binding.library()
    except (hardware.HardwareError, FileNotFoundError, OSError) as exc:
        pytest.skip(f"no driver or runtime library here: {exc}")
    return packaged(tmp_path_factory.mktemp("bench"), capacity=1024)[0]


def cli(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    bench.add_command(parser.add_subparsers(dest="command", required=True))
    return parser.parse_args(["bench", *map(str, argv)])


def test_an_aa_bench_of_a_bundle_through_the_driver(tiny, tmp_path, capsys, on_a_virtual_machine):
    args = cli(tiny, "--engine", "soliton/coreml/cpu", "--baseline", "soliton/coreml/cpu", "--workload", "W1-short",
               "--runs", "3", "--diagnostic", "--store", tmp_path / "results")
    assert bench.run_command(args) == 0
    out = capsys.readouterr().out
    assert "soliton/coreml/cpu#2 W1-short 512/128: decode_tok_s" in out
    results_store = store.Store(tmp_path / "results")
    (run_id,) = results_store.run_ids()
    recs = results_store.read_run(run_id)  # validates every record and the stream
    hello, plan = recs[0], recs[1]
    assert hello["engine"] == "soliton/coreml/cpu" and hello["run_kind"] == "diagnostic"
    assert hello["placement_summary"] is None and hello["toolchain"]["runtime_abi"] == "3"
    a, b = "soliton/coreml/cpu", "soliton/coreml/cpu#2"
    assert [e["arm"] for e in plan["entries"]] == [a, b, b, a, a, b]  # each round's first arm alternates
    assert not [r for r in recs if r["kind"] == "error"]
    samples = [r for r in recs if r["kind"] == "sample"]
    assert len(samples) == 6 * 4
    by_run = {}
    for s in samples:
        by_run.setdefault(s["plan_index"], []).append(s)
    raw = {i: json.loads((results_store.runs_dir / run_id / "engine" / f"{i:03d}.json").read_text()) for i in by_run}
    for i, result in raw.items():
        tokens = [t["tokens"] for t in result["trials"]]
        assert all(t == tokens[0] for t in tokens) and len(tokens[0]) == 128  # greedy, deterministic on the CPU
        if i % 2:
            assert tokens[0] == raw[i - 1]["trials"][0]["tokens"]  # both arms of a round: one prompt, one answer
        assert result["units"] == "cpuOnly" and result["capacity"] == 1024 and result["prompt_tokens"] == 512
        assert result["versions"]["runtime_abi"] == "3"
    for s in samples:
        rt = s["runtime"]
        # each trial prefills (stage by stage) and reloads its decode functions, then decodes 127 more steps
        assert rt["loads"] >= 2 and rt["decode_predictions"] > 0 and rt["decode_predictions"] % 127 == 0
        assert rt["predictions"] > rt["decode_predictions"] and rt["decode_predict_ns"] > 0
        assert 0 < s["prefill_end_ns"] < s["token_times_ns"][0] < s["token_times_ns"][-1]
        assert s["peak_footprint_bytes"] > 0 and "wired_growth_bytes" in s
    calls = {s["runtime"]["decode_predictions"] for s in samples}
    assert len(calls) == 1
    results = {(r["arm"], r["metric"]): r for r in recs if r["kind"] == "result"}
    decode = results[("soliton/coreml/cpu#2", "decode_tok_s")]
    assert decode["n_runs"] == 3 and decode["comparison"]["baseline_arm"] == "soliton/coreml/cpu"
    # the verdict itself is the device A/A's to judge (EXP-0048); on a busy CPU it is not a fast-tier check. On a
    # virtual machine the two arms' speeds are not held to each other at all: its cores are shared, and CI's runner
    # gave 1.69 between two arms of one engine.
    ratio = decode["comparison"]["ratio"]
    assert (ratio > 0) if on_a_virtual_machine else (0.75 < ratio < 1.33), ratio
    assert results[("soliton/coreml/cpu#2", "memory_gb")]["comparison"]["baseline_arm"] == "soliton/coreml/cpu"


def test_a_matrix_names_the_bundle_its_engines_and_bars(tiny, tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(f"format: soliton-matrix\nformat_version: 1\nmodels: [{tiny}]\n"
                    "engines: [soliton/coreml/cpu, soliton/coreml/ne]\nbaseline: soliton/coreml/cpu\n"
                    "workloads: [W1-short]\nruns: 3\ncooldown_s: 5\nthermal_gate: fair\n"
                    "success_bars:\n  W1-short: {metric: decode_tok_s, minimum_ratio: 1.5}\n")
    arms, names, settings, placement = bench.bench_inputs(cli("--matrix", path))
    assert [(a.label, a.role) for a in arms] == [("soliton/coreml/cpu", "baseline"), ("soliton/coreml/ne", "candidate")]
    assert names == ["W1-short"] and placement == []
    assert settings == {"runs": 3, "energy_runs": False, "cooldown_s": 5, "thermal_gate": "fair", "interleave": True,
                        "source": matrix.load(path)[1], "success_bars": [("W1-short", "decode_tok_s", 1.5)]}
    with pytest.raises(bench.BenchError, match="--matrix sets"):
        bench.bench_inputs(cli("--matrix", path, "--workload", "W2"))


def test_the_bundle_form_refuses_what_it_cannot_run(tiny):
    with pytest.raises(bench.BenchError, match="runs a checkpoint"):
        bench.bench_inputs(cli(tiny, "--engine", "mlx/gpu"))
    with pytest.raises(bench.BenchError, match="needs a baseline"):
        bench.bench_inputs(cli(tiny, "--bar", "decode_tok_s=1"))
    with pytest.raises(bench.BenchError, match="does not run bundles"):
        bench.arms_for_bundle(tiny, "soliton/coreml/gpu")
