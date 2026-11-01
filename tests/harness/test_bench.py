"""soliton_harness.bench: the plan, records and statistics of `soliton bench`, with a fake engine."""
import json
import os
import sys

import pytest

from soliton_harness import bench, hardware, store, workloads

FINGERPRINT = {"chip": "Apple M5", "machine_model": "Mac17,4", "cpu_cores": {"performance": 4, "efficiency": 6},
               "memory_bytes": 25769803776, "ne_cores": 16, "gpu_cores": 10, "os_version": "27.0.1",
               "os_build": "26A434", "xcode": "27.2 (27B52)", "power_source": "ac", "low_power_mode": False,
               "thermal_state": "nominal"}
MS = 1_000_000


def checkpoint(tmp_path):
    folder = tmp_path / "ckpt"
    folder.mkdir()
    (folder / "config.json").write_text('{"vocab_size": 32}')
    return folder


def fake_engine(argv):
    """An engine result: TTFT 100 ms, then one token every (10 + seed) ms."""
    arg = dict(zip(argv[3::2], argv[4::2], strict=False))
    gap, count = 10 + int(arg["--seed"]), int(arg["--generate"])
    trials = [{"warmup": i < int(arg["--warmup"]), "token_times_ns": [100 * MS + t * gap * MS for t in range(count)]}
              for i in range(int(arg["--warmup"]) + int(arg["--trials"]))]
    return {"engine": "mlx/gpu", "load_ns": 5 * MS, "trials": trials, "seed": int(arg["--seed"]),
            "phys_footprint_peak_bytes": 3 << 30, "mlx_peak_bytes": 1 << 30, "max_rss_bytes": 1 << 28,
            "versions": {"mlx": "0.32.4"}}


def run_bench(tmp_path, runner=fake_engine, runs=None):
    return bench.benchmark("mlx/gpu", str(checkpoint(tmp_path)), "W1-short", runs=runs, root=tmp_path / "results",
                           log=lambda line: None, runner=runner, fingerprint=FINGERPRINT,
                           environment=lambda: {"thermal_state": "nominal"})


def test_every_trial_is_a_sample_and_each_metric_a_result(tmp_path):
    run, per_run = run_bench(tmp_path)
    workload = workloads.WORKLOADS["W1-short"]
    recs = store.Store(tmp_path / "results").read_run(run.run_id)  # validates every record and the stream
    samples = [r for r in recs if r["kind"] == "sample"]
    assert len(samples) == workload.runs * (workload.warmup + workload.trials)
    assert sum(r["warmup"] for r in samples) == workload.runs * workload.warmup
    assert all(("load_ns" in r) == (r["trial"] == 0) for r in samples)
    assert {r["peak_footprint_bytes"] for r in samples} == {3 << 30}
    results = {r["metric"]: r for r in recs if r["kind"] == "result"}
    assert set(results) == {m for m, _, _ in workloads.METRICS}
    assert results["decode_tok_s"]["n_runs"] == workload.runs
    assert results["decode_tok_s"]["mean"] == pytest.approx(sum(1000 / (10 + s) for s in range(3)) / 3)
    assert results["ttft_ms"]["mean"] == pytest.approx(100)
    assert len(per_run[(512, 128)]) == workload.runs
    assert sorted(p.name for p in (run.path / "engine").iterdir()) == ["000.json", "001.json", "002.json"]
    plan = json.loads((run.path / "plan.json").read_text())
    assert [e["index"] for e in plan["entries"]] == [0, 1, 2]


def test_a_failed_engine_run_is_an_error_record(tmp_path):
    def runner(argv):
        if argv[argv.index("--seed") + 1] == "1":
            raise bench.EngineError("the engine exited with status 1 and no result")
        return fake_engine(argv)

    run, per_run = run_bench(tmp_path, runner)
    recs = store.Store(tmp_path / "results").read_run(run.run_id)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [(e["plan_index"], e["error"]) for e in errors] == [(1, "runtime_error")]
    decode = next(r for r in recs if r["kind"] == "result" and r["metric"] == "decode_tok_s")
    assert decode["n_runs"] == 2
    assert len(per_run[(512, 128)]) == 2


def test_run_engine_reads_the_result_line():
    code = "print('loading'); print('soliton-engine-result ' + '{\"trials\": []}')"
    assert bench.run_engine([sys.executable, "-c", code]) == {"trials": []}
    with pytest.raises(bench.EngineError, match="status 3"):
        bench.run_engine([sys.executable, "-c", "import sys; print('boom', file=sys.stderr); sys.exit(3)"])


def test_samples_are_kept_without_a_footprint(tmp_path):
    run, _ = run_bench(tmp_path, lambda argv: {**fake_engine(argv), "phys_footprint_peak_bytes": None}, runs=1)
    samples = [r for r in store.Store(tmp_path / "results").read_run(run.run_id) if r["kind"] == "sample"]
    assert len(samples) == 4 and not any("peak_footprint_bytes" in r for r in samples)


def test_peak_footprint_counts_this_process():
    assert hardware.peak_footprint(os.getpid()) > 1 << 20


def test_the_newest_driver_build_is_used(tmp_path, monkeypatch):
    monkeypatch.delenv("SOLITON_DRIVER", raising=False)
    release, debug = (tmp_path / c / "soliton-bench-driver" for c in ("release", "debug"))
    for path, mtime in ((release, 1_000), (debug, 2_000)):
        path.parent.mkdir()
        path.write_text("")
        os.utime(path, (mtime, mtime))
    assert hardware.driver_path(tmp_path) == debug
    os.utime(release, (2_000, 2_000))
    assert hardware.driver_path(tmp_path) == release
    with pytest.raises(hardware.HardwareError):
        hardware.driver_path(tmp_path / "missing")
