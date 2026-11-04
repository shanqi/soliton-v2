"""soliton_harness.bench: plans, interleaving, records, statistics and verdicts of `soliton bench`, with fake engines.

The fake engines return what the real ones print: a TTFT, then one token per step, each run's step scaled by noise
drawn from a seeded generator, so an A/A comparison and a 10% shift give fixed verdicts."""
import json
import os
import random
import subprocess
import sys

import pytest

from soliton_harness import bench, energy, hardware, records, store, workloads
from soliton_harness.engines import soliton_coreml

FINGERPRINT = {"chip": "Apple M5", "machine_model": "Mac17,4", "cpu_cores": {"performance": 4, "efficiency": 6},
               "memory_bytes": 25769803776, "ne_cores": 16, "gpu_cores": 10, "os_version": "27.0.1",
               "os_build": "26A434", "xcode": "27.2 (27B52)", "power_source": "ac", "low_power_mode": False,
               "thermal_state": "nominal"}
ENV = {"thermal_state": "nominal", "low_power_mode": False, "ne_cores": 16, "driver_build": "release"}
MS = 1_000_000
HASH = "sha256:" + "ab" * 32


def info(tmp_path, buckets=(2048,)):
    return soliton_coreml.BundleInfo(path=tmp_path / "fake.soliton", content_hash=HASH, vocab=1024, buckets=buckets,
                                     source="mlx-community/fake", revision="0" * 40,
                                     placement={"verdict": "ne_planned", "levels": ["L0", "L1"]})


def mlx_arm(tmp_path, label="mlx/gpu", role="baseline"):
    return bench.Arm(label, "mlx/gpu", "mlx-community/fake", tmp_path / "ckpt", "sha256:" + "cd" * 32, role, 1024)


def ne_arm(tmp_path, label="soliton/coreml/ne", role="candidate", **kw):
    return bench.bundle_arm("soliton/coreml/ne", info(tmp_path, **kw), "fake.soliton", label, role)


def arg(argv, name):
    return argv[argv.index(name) + 1]


class FakeEngines:
    """Each call is one run: TTFT `ttft_ms`, then a token every `steps(call)` ms times 1 + noise (sd `noise`, from a
    seeded generator), where `call` counts the runs. Records each argv; the calls in `fail` end without a result."""

    def __init__(self, steps, noise=0.01, ttft_ms=100, seed=0, fail=()):
        self.steps, self.noise, self.ttft_ms, self.fail = steps, noise, ttft_ms, set(fail)
        self.rng, self.calls = random.Random(seed), []

    def __call__(self, argv, log_path, timeout_s, guard):
        call = len(self.calls)
        self.calls.append(argv)
        if call in self.fail:
            raise bench.EngineError("the engine exited with status 1 and no result")
        prompt = json.loads(open(arg(argv, "--prompt-file")).read())
        generate, trials, warmup = (int(arg(argv, n)) for n in ("--generate", "--trials", "--warmup"))
        step = self.steps(call) * (1 + self.rng.gauss(0, self.noise))
        soliton = "--bundle" in argv
        out = []
        for i in range(warmup + trials):
            times = [int((self.ttft_ms + t * step) * MS) for t in range(generate)]
            trial = {"warmup": i < warmup, "token_times_ns": times, "wall_start_ns": 1_700_000_000 * 10**9 + i,
                     "tokens": [(prompt[-1] + t) % 1024 for t in range(generate)]}
            if soliton:
                trial.update(prefill_end_ns=int(self.ttft_ms * MS / 2), thermal={"start": "nominal", "end": "fair"},
                             runtime={"predictions": 10 + 3 * generate, "decode_predictions": 3 * (generate - 1),
                                      "loads": 2, "load_ns": 5 * MS, "decode_predict_ns": int(0.9 * step * MS),
                                      "kv_handovers": 4})
            out.append(trial)
        result = {"engine": "soliton/coreml/ne" if soliton else "mlx/gpu", "load_ns": 7 * MS, "trials": out,
                  "phys_footprint_peak_bytes": 3 << 30}
        if soliton:
            result["wired_bytes"] = {"before_open": 4 << 30, "after_load": 20 << 30,
                                     "trial_ends": [21 << 30] * len(out)}
        return result


class Readings:
    """Machine readings for the memory guard: fixed wired memory and swap, pressure from a list."""

    def __init__(self, pressure=(1,), wired=5 << 30, swap=0):
        self.pressure, self.wired, self.swap = list(pressure), wired, swap

    def memory_pressure(self):
        return self.pressure.pop(0) if len(self.pressure) > 1 else self.pressure[0]

    def wired_bytes(self):
        return self.wired

    def swap_used_bytes(self):
        return self.swap


@pytest.fixture(autouse=True)
def driver(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLITON_DRIVER", str(tmp_path / "soliton-bench-driver"))


def run_bench(tmp_path, arms, runner, workload="W1-short", runs=3, **kw):
    kw.setdefault("environment", lambda: dict(ENV))
    kw.setdefault("guard", bench.MemoryGuard(Readings()))
    return bench.benchmark(arms, [workload], runs=runs, root=tmp_path / "results", log=lambda line: None,
                           runner=runner, fingerprint=FINGERPRINT, sleep=lambda s: None, **kw)


def results_of(run):
    recs = store.Store(run.path.parent.parent).read_run(run.run_id)  # validates every record and the stream
    return recs, {(r["arm"], r["metric"]): r for r in recs if r["kind"] == "result"}


def test_arms_take_turns_and_each_round_draws_one_prompt_for_both(tmp_path):
    engines = FakeEngines(lambda call: 10.0)
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], engines)
    recs, _ = results_of(run)
    plan = recs[1]
    assert [e["arm"] for e in plan["entries"]] == ["mlx/gpu", "soliton/coreml/ne"] * 3
    assert [e["seed"] for e in plan["entries"]] == [0, 0, 1, 1, 2, 2]
    assert [a["role"] for a in plan["arms"]] == ["baseline", "candidate"] and plan["interleave"] is True
    prompts = [arg(argv, "--prompt-file") for argv in engines.calls]
    assert prompts[0] == prompts[1] != prompts[2] == prompts[3]
    assert json.loads(open(prompts[0]).read()) == workloads.prompt_tokens(0, 512, 1024)
    # the driver runs the bundle at the smallest bucket that holds 512 + 128 - 1 positions
    assert arg(engines.calls[1], "--capacity") == "2048" and arg(engines.calls[1], "--units") == "cpuAndNeuralEngine"
    assert engines.calls[0][1:3] == ["-m", "soliton_harness.engines.mlx_gpu"]
    assert all(os.path.isabs(argv[0]) for argv in engines.calls)


def test_every_trial_is_a_sample_and_each_metric_a_result(tmp_path):
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda call: 10.0, noise=0))
    recs, results = results_of(run)
    w = workloads.WORKLOADS["W1-short"]
    samples = [r for r in recs if r["kind"] == "sample"]
    assert len(samples) == 2 * 3 * (w.warmup + w.trials)
    assert all(("load_ns" in s) == (s["trial"] == 0) for s in samples)
    ne = [s for s in samples if s["arm"] == "soliton/coreml/ne"]
    assert all(s["runtime"]["decode_predictions"] == 3 * 127 and s["prefill_end_ns"] == 50 * MS for s in ne)
    assert {s["thermal"]["end"] for s in ne} == {"fair"}  # the driver's own reading per trial
    # wired growth: the driver's highest reading over the guard's baseline
    assert {s["wired_growth_bytes"] for s in ne} == {(21 << 30) - (5 << 30)}
    decode = results[("soliton/coreml/ne", "decode_tok_s")]
    assert decode["n_runs"] == 3 and decode["mean"] == pytest.approx(100)
    assert results[("mlx/gpu", "ttft_ms")]["mean"] == pytest.approx(100)
    assert results[("soliton/coreml/ne", "wired_growth_gb")]["mean"] == pytest.approx(16 * 2**30 / 1e9)
    assert results[("soliton/coreml/ne", "load_ms")]["mean"] == pytest.approx(7)
    assert "comparison" not in results[("mlx/gpu", "decode_tok_s")]
    assert decode["comparison"]["baseline"] == "mlx/gpu" and decode["comparison"]["ratio"] == pytest.approx(1)
    assert recs[0]["placement_summary"] == {"verdict": "ne_planned", "levels": ["L0", "L1"]}
    assert recs[0]["engine"] == "soliton/coreml/ne" and recs[0]["bundle_hash"] == HASH
    assert (run.path / "engine" / "000.json").exists() and (run.path / "prompts" / "0-512.json").exists()


def test_an_aa_comparison_lands_within_noise(tmp_path):
    """Two arms of one engine, one distribution of steps (1% noise): within the noise for every metric."""
    arms = [ne_arm(tmp_path, "soliton/coreml/ne", "baseline"), ne_arm(tmp_path, "soliton/coreml/ne#2")]
    run, _ = run_bench(tmp_path, arms, FakeEngines(lambda call: 220.0, seed=1), runs=5)
    _, results = results_of(run)
    verdicts = {m: r["comparison"]["verdict"] for (a, m), r in results.items() if a == "soliton/coreml/ne#2"}
    assert verdicts["decode_tok_s"] == "within_noise" and set(verdicts.values()) == {"within_noise"}


@pytest.mark.parametrize("shift, verdict", [(1 / 1.10, "better"), (1.10, "worse")])
def test_an_injected_10_percent_shift_is_detected(tmp_path, shift, verdict):
    """The candidate's steps 10% shorter (or longer) than the baseline's, 1% noise: better (or worse); TTFT, unshifted,
    stays within noise."""
    arms = [ne_arm(tmp_path, "soliton/coreml/ne", "baseline"), ne_arm(tmp_path, "soliton/coreml/ne#2")]
    engines = FakeEngines(lambda call: 220.0 * (shift if call % 2 else 1.0), seed=2)
    run, _ = run_bench(tmp_path, arms, engines, runs=3)
    _, results = results_of(run)
    decode = results[("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]
    assert decode["verdict"] == verdict and decode["ratio"] == pytest.approx(1 / shift, rel=0.02)
    assert results[("soliton/coreml/ne#2", "itl_p50_ms")]["comparison"]["verdict"] == verdict
    assert results[("soliton/coreml/ne#2", "ttft_ms")]["comparison"]["verdict"] == "within_noise"


def test_success_bars_are_declared_in_the_plan_and_judged(tmp_path):
    arms = [mlx_arm(tmp_path), ne_arm(tmp_path)]
    engines = FakeEngines(lambda call: 10.0 if call % 2 == 0 else 16.0, noise=0.005)
    bars = [("W1-short", "decode_tok_s", 0.55), ("W1-short", "ttft_ms", 1.0)]
    run, _ = run_bench(tmp_path, arms, engines, success_bars=bars)
    recs, results = results_of(run)
    assert recs[1]["success_bars"] == [{"workload": "W1-short", "metric": "decode_tok_s", "minimum_ratio": 0.55},
                                       {"workload": "W1-short", "metric": "ttft_ms", "minimum_ratio": 1.0}]
    decode = results[("soliton/coreml/ne", "decode_tok_s")]["comparison"]
    assert decode["ratio"] == pytest.approx(10 / 16, rel=0.02) and decode["verdict"] == "worse"
    assert decode["success_bar"] == {"minimum_ratio": 0.55, "met": True}
    ttft = results[("soliton/coreml/ne", "ttft_ms")]["comparison"]
    assert ttft["success_bar"]["met"] is True  # equal TTFTs: a gain of 1.0 meets 1.0
    assert "success_bar" not in results[("soliton/coreml/ne", "itl_p50_ms")]["comparison"]


def test_the_same_inputs_expand_to_the_same_plan(tmp_path):
    arms = [mlx_arm(tmp_path), ne_arm(tmp_path)]
    w = [workloads.WORKLOADS["W3"]]
    a, b = bench.plan(arms, w, 3, 0), bench.plan(arms, w, 3, 0)
    assert a == b and len(a["entries"]) == 6 * 3 * 2
    assert bench.plan(arms, w, 3, 1)["matrix_sha256"] != a["matrix_sha256"]
    apart = bench.plan(arms, w, 2, 0, interleave=False)["entries"][:4]
    assert [(e["arm"], e["seed"]) for e in apart] == [("mlx/gpu", 0), ("mlx/gpu", 1), ("soliton/coreml/ne", 0),
                                                     ("soliton/coreml/ne", 1)]
    with_energy = bench.plan(arms, w, 3, 0, energy_runs=True)
    assert [e.get("energy", False) for e in with_energy["entries"][:4]] == [False, False, True, True]
    records.validate({**with_energy, "run_id": "0" * 16, "seq": 1})


def test_a_failed_run_is_an_error_record_and_the_bench_goes_on(tmp_path):
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda c: 10.0, fail={2}))
    recs, results = results_of(run)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [(e["plan_index"], e["error"]) for e in errors] == [(2, "runtime_error")]
    assert results[("mlx/gpu", "decode_tok_s")]["n_runs"] == 2
    assert results[("soliton/coreml/ne", "decode_tok_s")]["n_runs"] == 3


def test_a_scored_bench_of_a_bundle_needs_the_release_driver(tmp_path):
    debug = {**ENV, "driver_build": "debug"}
    with pytest.raises(bench.BenchError, match="release driver"):
        run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda c: 10.0), environment=lambda: debug)
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda c: 10.0), environment=lambda: debug,
                       run_kind="diagnostic")
    recs, _ = results_of(run)
    assert recs[0]["run_kind"] == "diagnostic"
    assert {r["run_kind"] for r in recs if r["kind"] == "sample"} == {"diagnostic"}


def test_a_workload_that_passes_the_kv_capacity_is_refused_before_anything_runs(tmp_path):
    engines = FakeEngines(lambda c: 10.0)
    with pytest.raises(bench.BenchError, match="largest KV bucket"):
        run_bench(tmp_path, [ne_arm(tmp_path, buckets=(256,))], engines)
    assert engines.calls == [] and not (tmp_path / "results").exists()


def test_the_memory_guard_stops_the_bench(tmp_path, monkeypatch):
    """Critical pressure at three readings in a row: the engine process is stopped, an error and a partial record
    written, and nothing after it runs."""
    monkeypatch.setattr(bench, "GUARD_INTERVAL_S", 0.05)
    calls = []

    def runner(argv, log_path, timeout_s, guard):
        calls.append(argv)
        return bench.run_engine([sys.executable, "-c", "import time; time.sleep(60)"], log_path, timeout_s, guard)

    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], runner,
                       guard=bench.MemoryGuard(Readings(pressure=[1, 4, 4, 4])))
    recs, _ = results_of(run)
    assert len(calls) == 1
    assert [(r["kind"], r.get("plan_index")) for r in recs[2:]] == [("error", 0), ("partial", 0)]
    assert "memory guard: memory pressure critical" in recs[2]["message"] and recs[3]["completed"] == 0


@pytest.mark.parametrize("readings, reason", [(Readings(wired=23 * 10**9), "wired memory reached 23.00 GB"),
                                              (Readings(swap=7 * 10**9), "swap grew by 7.0 GB")])
def test_the_memory_guard_watches_wired_memory_and_swap(readings, reason):
    guard = bench.MemoryGuard(readings)
    guard.swap0 = 0
    assert guard.check().startswith(reason)


def test_run_engine_reads_the_result_line_from_the_log(tmp_path):
    code = "print('loading'); print('soliton-engine-result ' + '{\"trials\": []}')"
    assert bench.run_engine([sys.executable, "-c", code], tmp_path / "a.log") == {"trials": []}
    assert "loading" in (tmp_path / "a.log").read_text()
    with pytest.raises(bench.EngineError, match="status 3"):
        bench.run_engine([sys.executable, "-c", "import sys; print('boom', file=sys.stderr); sys.exit(3)"],
                         tmp_path / "b.log")
    with pytest.raises(subprocess.TimeoutExpired):
        bench.run_engine([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "c.log", timeout_s=0.1)


def test_samples_are_kept_without_a_footprint(tmp_path):
    def runner(argv, log_path, timeout_s, guard):
        return {**FakeEngines(lambda c: 10.0)(argv, log_path, timeout_s, guard), "phys_footprint_peak_bytes": None}

    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path, role="candidate")], runner, runs=1)
    recs, results = results_of(run)
    samples = [r for r in recs if r["kind"] == "sample"]
    assert len(samples) == 4 and not any("peak_footprint_bytes" in r for r in samples)
    assert ("mlx/gpu", "peak_footprint_gb") not in results


def test_energy_without_root_is_recorded_as_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(energy, "command_prefix", lambda: None)
    engines = FakeEngines(lambda c: 10.0)
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], engines, energy_runs=True, runs=1)
    recs, _ = results_of(run)
    assert [r["error"] for r in recs if r["kind"] == "error"] == ["requirement_not_met"]
    assert not any(e.get("energy") for e in recs[1]["entries"]) and len(engines.calls) == 1


def test_bars_parse_and_refuse():
    assert bench.parse_bar("decode_tok_s=0.55") == (None, "decode_tok_s", 0.55)
    assert bench.parse_bar("W2:ttft_ms=1.5") == ("W2", "ttft_ms", 1.5)
    for bad in ("decode_tok_s", "nope=1", "decode_tok_s=-1", "W9:decode_tok_s=1"):
        with pytest.raises(bench.BenchError):
            bench.parse_bar(bad)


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


def test_peak_footprint_counts_this_process():
    assert hardware.peak_footprint(os.getpid()) > 1 << 20


def test_tools_are_spawned_by_absolute_paths():
    assert all(os.path.isabs(p) for p in hardware.TOOLS.values())
    assert hardware.wired_bytes() > 1 << 30 and hardware.memory_pressure() in (1, 2, 4)
    assert hardware.swap_used_bytes() >= 0
    with pytest.raises(hardware.HardwareError, match="absolute path"):
        hardware.command("not-a-tool")


def test_the_memory_guard_skips_a_failed_reading_but_not_three(tmp_path):
    class Failing(Readings):
        def wired_bytes(self):
            raise hardware.HardwareError("`vm_stat` failed")

    guard = bench.MemoryGuard(Failing())
    assert guard.check() is None and guard.check() is None
    assert guard.check().startswith("the memory guard cannot read the machine's memory")
