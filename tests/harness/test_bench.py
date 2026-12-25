"""soliton_harness.bench: plans, interleaving, records, statistics and verdicts of `soliton bench`, with fake engines.

The fake engines return what the real ones print: a TTFT, then one token per step, each run's step scaled by noise
drawn from a seeded generator, so an A/A comparison and a 10% shift give fixed verdicts."""
import hashlib
import json
import os
import pathlib
import random
import sqlite3
import statistics
import subprocess
import sys

import pytest

from soliton_harness import bench, content_prompts, energy, hardware, records, stats, store, workloads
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
    """Each call is one run: TTFT `ttft_ms`, then a token every `steps(argv)` ms times 1 + noise (sd `noise`, from a
    seeded generator). Records each argv; the calls (counted from 0) in `fail` end without a result."""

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
        step = self.steps(argv) * (1 + self.rng.gauss(0, self.noise))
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

    def memory_pressure(self, timeout_s=None):
        return self.pressure.pop(0) if len(self.pressure) > 1 else self.pressure[0]

    def wired_bytes(self, timeout_s=None):
        return self.wired

    def swap_used_bytes(self, timeout_s=None):
        return self.swap


@pytest.fixture(autouse=True)
def driver(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLITON_DRIVER", str(tmp_path / "soliton-bench-driver"))


def run_bench(tmp_path, arms, runner, workload="W1-short", runs=3, **kw):
    kw.setdefault("environment", lambda: dict(ENV))
    kw.setdefault("guard", bench.MemoryGuard(Readings()))
    kw.setdefault("sleep", lambda s: None)
    return bench.benchmark(arms, [workload], runs=runs, root=tmp_path / "results", log=lambda line: None,
                           runner=runner, fingerprint=FINGERPRINT, **kw)


def results_of(run):
    recs = store.Store(run.path.parent.parent).read_run(run.run_id)  # validates every record and the stream
    return recs, {(r["arm"], r["metric"]): r for r in recs if r["kind"] == "result"}


def test_arms_take_turns_and_each_round_draws_one_prompt_for_both(tmp_path):
    engines = FakeEngines(lambda argv: 10.0)
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], engines)
    recs, _ = results_of(run)
    plan = recs[1]
    # each round's first arm alternates, so that drift and first-run effects fall on both
    assert [e["arm"] for e in plan["entries"]] == ["mlx/gpu", "soliton/coreml/ne", "soliton/coreml/ne", "mlx/gpu",
                                                   "mlx/gpu", "soliton/coreml/ne"]
    assert [e["seed"] for e in plan["entries"]] == [0, 0, 1, 1, 2, 2]
    assert [a["role"] for a in plan["arms"]] == ["baseline", "candidate"] and plan["interleave"] is True
    prompts = [arg(argv, "--prompt-file") for argv in engines.calls]
    assert prompts[0] == prompts[1] != prompts[2] == prompts[3]
    # one driver serves every run
    assert {argv[0] for argv in engines.calls if "--bundle" in argv} == {str(tmp_path / "soliton-bench-driver")}
    assert json.loads(open(prompts[0]).read()) == workloads.prompt_tokens(0, 512, 1024)
    # the driver runs the bundle at the smallest bucket that holds 512 + 128 - 1 positions
    assert arg(engines.calls[1], "--capacity") == "2048" and arg(engines.calls[1], "--units") == "cpuAndNeuralEngine"
    assert engines.calls[0][1:3] == ["-m", "soliton_harness.engines.mlx_gpu"]
    assert all(os.path.isabs(argv[0]) for argv in engines.calls)


def test_every_trial_is_a_sample_and_each_metric_a_result(tmp_path):
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0, noise=0))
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
    # memory_gb: a bundle engine's footprint plus its wired growth, mlx/gpu's footprint (which holds its weights)
    assert results[("soliton/coreml/ne", "memory_gb")]["mean"] == pytest.approx(19 * 2**30 / 1e9)
    assert results[("mlx/gpu", "memory_gb")]["mean"] == pytest.approx(3 * 2**30 / 1e9)
    assert results[("soliton/coreml/ne", "memory_gb")]["comparison"]["ratio"] == pytest.approx(19 / 3)
    # an engine's own memory measures are not compared across engine families
    assert "comparison" not in results[("soliton/coreml/ne", "peak_footprint_gb")]
    assert "comparison" not in results[("soliton/coreml/ne", "wired_growth_gb")]
    assert results[("soliton/coreml/ne", "load_ms")]["mean"] == pytest.approx(7)
    assert "comparison" not in results[("mlx/gpu", "decode_tok_s")]
    assert decode["comparison"]["baseline"] == "mlx/gpu" and decode["comparison"]["ratio"] == pytest.approx(1)
    assert recs[0]["placement_summary"] == {"verdict": "ne_planned", "levels": ["L0", "L1"]}
    assert recs[0]["engine"] == "soliton/coreml/ne" and recs[0]["bundle_hash"] == HASH
    assert (run.path / "engine" / "000.json").exists() and (run.path / "prompts" / "0-512.json").exists()


def test_an_aa_comparison_lands_within_noise(tmp_path):
    """Two arms of one engine, one distribution of steps (1% noise): within the noise for every metric."""
    arms = [ne_arm(tmp_path, "soliton/coreml/ne", "baseline"), ne_arm(tmp_path, "soliton/coreml/ne#2")]
    run, _ = run_bench(tmp_path, arms, FakeEngines(lambda argv: 220.0, seed=1), runs=5)
    _, results = results_of(run)
    verdicts = {m: r["comparison"]["verdict"] for (a, m), r in results.items() if a == "soliton/coreml/ne#2"}
    assert verdicts["decode_tok_s"] == "within_noise" and set(verdicts.values()) == {"within_noise"}


@pytest.mark.parametrize("shift, verdict", [(1 / 1.10, "better"), (1.10, "worse")])
def test_an_injected_10_percent_shift_is_detected(tmp_path, shift, verdict):
    """The candidate's steps 10% shorter (or longer) than the baseline's, 1% noise: better (or worse); TTFT, unshifted,
    stays within noise."""
    base = ne_arm(tmp_path, "soliton/coreml/ne", "baseline")
    arms = [base, bench.bundle_arm("soliton/coreml/ne", base.bundle, "fake.soliton", "soliton/coreml/ne#2",
                                   "candidate", kv_buffers="host")]  # the candidate's runs: the ones with --kv host
    engines = FakeEngines(lambda argv: 220.0 * (shift if arg(argv, "--kv") == "host" else 1.0), seed=2)
    run, _ = run_bench(tmp_path, arms, engines, runs=3)
    _, results = results_of(run)
    decode = results[("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]
    assert decode["verdict"] == verdict and decode["ratio"] == pytest.approx(1 / shift, rel=0.02)
    assert results[("soliton/coreml/ne#2", "itl_p50_ms")]["comparison"]["verdict"] == verdict
    assert results[("soliton/coreml/ne#2", "ttft_ms")]["comparison"]["verdict"] == "within_noise"


def test_success_bars_are_declared_in_the_plan_and_judged(tmp_path):
    arms = [mlx_arm(tmp_path), ne_arm(tmp_path)]
    engines = FakeEngines(lambda argv: 16.0 if "--bundle" in argv else 10.0, noise=0.005)
    bars = [("W1-short", "decode_tok_s", 0.55), ("W1-short", "ttft_ms", 1.0)]
    run, _ = run_bench(tmp_path, arms, engines, success_bars=bars)
    recs, results = results_of(run)
    assert recs[1]["success_bars"] == [{"workload": "W1-short", "metric": "decode_tok_s", "minimum_ratio": 0.55},
                                       {"workload": "W1-short", "metric": "ttft_ms", "minimum_ratio": 1.0}]
    decode = results[("soliton/coreml/ne", "decode_tok_s")]["comparison"]
    assert decode["ratio"] == pytest.approx(10 / 16, rel=0.02) and decode["verdict"] == "worse"
    # a floor below 1: the candidate is worse than the baseline and still shown to be past 0.55 of it
    assert decode["success_bar"] == {"minimum_ratio": 0.55, "met": True, "verdict": "better"}
    ttft = results[("soliton/coreml/ne", "ttft_ms")]["comparison"]
    # equal TTFTs: a point gain of 1.0 reaches 1.0, but nothing shows a gain, so the bar is not met
    assert ttft["verdict"] == "within_noise"
    assert ttft["success_bar"] == {"minimum_ratio": 1.0, "met": False, "verdict": "within_noise"}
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
    # runs with powermetrics beside them are diagnostic: they score energy alone
    assert [e["run_kind"] for e in with_energy["entries"][:4]] == ["scored", "scored", "diagnostic", "diagnostic"]
    records.validate({**with_energy, "run_id": "0" * 16, "seq": 1})


def test_a_failed_run_is_an_error_record_and_the_bench_goes_on(tmp_path):
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0, fail={2}))
    recs, results = results_of(run)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [(e["plan_index"], e["error"]) for e in errors] == [(2, "runtime_error")]
    assert recs[1]["entries"][2]["arm"] == "soliton/coreml/ne"  # round 1 starts with the candidate
    assert results[("mlx/gpu", "decode_tok_s")]["n_runs"] == 3
    assert results[("soliton/coreml/ne", "decode_tok_s")]["n_runs"] == 2


def test_a_scored_bench_of_a_bundle_needs_the_release_driver(tmp_path):
    debug = {**ENV, "driver_build": "debug"}
    with pytest.raises(bench.BenchError, match="release driver"):
        run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), environment=lambda: debug)
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), environment=lambda: debug,
                       run_kind="diagnostic")
    recs, _ = results_of(run)
    assert recs[0]["run_kind"] == "diagnostic"
    assert {r["run_kind"] for r in recs if r["kind"] == "sample"} == {"diagnostic"}


def test_a_workload_that_passes_the_kv_capacity_is_refused_before_anything_runs(tmp_path):
    engines = FakeEngines(lambda argv: 10.0)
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
        return {**FakeEngines(lambda argv: 10.0)(argv, log_path, timeout_s, guard), "phys_footprint_peak_bytes": None}

    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path, role="candidate")], runner, runs=1)
    recs, results = results_of(run)
    samples = [r for r in recs if r["kind"] == "sample"]
    assert len(samples) == 4 and not any("peak_footprint_bytes" in r for r in samples)
    assert ("mlx/gpu", "peak_footprint_gb") not in results


def test_energy_without_root_is_recorded_as_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(energy, "command_prefix", lambda: None)
    engines = FakeEngines(lambda argv: 10.0)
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


def test_the_driver_refuses_a_command_it_does_not_have_and_trial_counts_that_do_not_add_up(tmp_path, monkeypatch):
    """The built driver itself: a misspelled command once printed the runtime's ABI with status 0, as no command does,
    and a warm-up count whose sum with the trials overflows once stopped the process with a trap and no message."""
    monkeypatch.delenv("SOLITON_DRIVER", raising=False)
    try:
        driver = hardware.driver_path()
    except hardware.HardwareError as exc:
        pytest.skip(str(exc))

    def run(*argv):
        return subprocess.run([str(driver), *argv], capture_output=True, text=True, timeout=60)

    assert run().returncode == 0 and "runtime ABI" in run().stdout
    unknown = run("plans", "--model", "m.mlmodelc")
    assert unknown.returncode == 1 and unknown.stdout == ""
    assert "unknown command plans; the commands are env, run, predict, plan and residency" in unknown.stderr
    prompt = tmp_path / "prompt.json"
    prompt.write_text("[1, 2, 3]")
    for flags, said in ((("--warmup", str(2**63 - 1)), "together are more than a count holds"),
                        (("--capacity", str(2**32)), "usage: run --bundle")):
        refused = run("run", "--bundle", str(tmp_path / "none.soliton"), "--prompt-file", str(prompt),
                      "--generate", "1", *flags)
        assert refused.returncode == 1 and said in refused.stderr, (flags, refused.returncode, refused.stderr)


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
        def wired_bytes(self, timeout_s=None):
            raise hardware.HardwareError("`vm_stat` failed")

    guard = bench.MemoryGuard(Failing())
    assert guard.check() is None and guard.check() is None
    assert guard.check().startswith("the memory guard cannot read the machine's memory")


# --- the review's findings (step 1.10): each test fails without its fix


def test_the_guards_streaks_start_again_with_each_run():
    """Two critical readings at one run's end and one at the next run's start are not three in a row."""
    guard = bench.MemoryGuard(Readings(pressure=[4, 4, 4]))
    guard.baseline()
    assert guard.check() is None and guard.check() is None
    guard.baseline()
    assert guard.check() is None


def test_a_failed_wired_reading_before_a_run_costs_only_that_runs_wired_growth(tmp_path):
    class NoWired(Readings):
        def wired_bytes(self, timeout_s=None):
            raise hardware.HardwareError("`vm_stat` failed")

    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=1,
                       guard=bench.MemoryGuard(NoWired()))
    recs, results = results_of(run)
    samples = [r for r in recs if r["kind"] == "sample"]
    assert len(samples) == 4 and not any("wired_growth_bytes" in s for s in samples)
    assert ("soliton/coreml/ne", "decode_tok_s") in results and ("soliton/coreml/ne", "memory_gb") not in results
    assert [r["message"][:47] for r in recs if r["kind"] == "error"] == [
        "the wired memory before the run could not be re"]


def test_a_thermal_state_that_cannot_be_read_is_an_error_record_and_the_bench_goes_on(tmp_path):
    calls = {"n": 0}

    def environment():
        calls["n"] += 1
        if 2 <= calls["n"] <= 4:  # the first run's three readings before it (the first call checks the build)
            raise hardware.HardwareError("the driver is being rebuilt")
        return dict(ENV)

    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=1,
                       environment=environment)
    recs, results = results_of(run)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [(e["plan_index"], e["message"][:31]) for e in errors] == [(0, "before the run: the thermal sta")]
    assert results[("soliton/coreml/ne", "decode_tok_s")]["n_runs"] == 1


def test_an_output_that_makes_no_valid_sample_is_an_error_record_and_the_bench_goes_on(tmp_path):
    engines = FakeEngines(lambda argv: 10.0)

    def runner(argv, log_path, timeout_s, guard):
        result = engines(argv, log_path, timeout_s, guard)
        if len(engines.calls) == 1:
            result["trials"][0]["token_times_ns"] = []  # a warm-up trial without tokens: only its sample fails
        return result

    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], runner, runs=2)
    recs, results = results_of(run)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [e["plan_index"] for e in errors] == [0] and "valid samples" in errors[0]["message"]
    assert results[("mlx/gpu", "decode_tok_s")]["n_runs"] == 1
    assert results[("soliton/coreml/ne", "decode_tok_s")]["n_runs"] == 2


def test_a_runs_samples_are_kept_when_its_statistics_fail(tmp_path):
    def runner(argv, log_path, timeout_s, guard):
        result = FakeEngines(lambda argv: 10.0)(argv, log_path, timeout_s, guard)
        for trial in result["trials"]:
            trial["warmup"] = True  # no measured trial
        return result

    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], runner, runs=1)
    recs, results = results_of(run)
    assert len([r for r in recs if r["kind"] == "sample"]) == 4
    assert [r["message"] for r in recs if r["kind"] == "error"] == ["the run's statistics: the run has no measured "
                                                                    "trial"]
    assert results == {}


def test_results_are_written_as_each_operating_point_finishes(tmp_path, monkeypatch):
    """W3's first two operating points' results are in the store before the memory guard stops a run of the third."""
    monkeypatch.setattr(bench, "GUARD_INTERVAL_S", 0.05)
    engines = FakeEngines(lambda argv: 10.0)

    class CriticalLater(Readings):
        def memory_pressure(self, timeout_s=None):  # critical from the guard's first reading (only run 5 lasts)
            return 4

    def runner(argv, log_path, timeout_s, guard):
        if len(engines.calls) == 5:  # the third point's second run
            engines.calls.append(argv)
            return bench.run_engine([sys.executable, "-c", "import time; time.sleep(60)"], log_path, timeout_s, guard)
        return engines(argv, log_path, timeout_s, guard)

    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path, buckets=(4096,))], runner, workload="W3",
                       runs=1, guard=bench.MemoryGuard(CriticalLater()))
    recs, _ = results_of(run)
    stop = next(i for i, r in enumerate(recs) if r["kind"] == "error")
    def point(r):
        return r["operating_point"]["prompt_tokens"], r["operating_point"]["generate_tokens"]

    assert {point(r) for r in recs[:stop] if r["kind"] == "result"} == {(64, 128), (64, 512)}
    assert recs[stop]["plan_index"] == 5 and len(engines.calls) == 6
    # after the stop: the third point's results (its baseline's one run), then the partial record
    assert {point(r) for r in recs[stop + 1:-1]} == {(512, 128)} and {r["kind"] for r in recs[stop + 1:-1]} == {
        "result"}
    assert {r["arm"] for r in recs[stop + 1:-1]} == {"mlx/gpu"}
    assert recs[-1]["kind"] == "partial" and recs[-1]["completed"] == 5
    assert len({(r["arm"], point(r), r["metric"]) for r in recs if r["kind"] == "result"}) == len(
        [r for r in recs if r["kind"] == "result"])  # no result twice


def test_an_interrupt_during_the_idle_lead_stops_powermetrics(tmp_path):
    fake = tmp_path / "powermetrics"
    fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(600)\n")
    fake.chmod(0o755)
    started = []

    def sleep(seconds):
        import time

        if seconds != 7:  # the settle between runs, not the idle lead
            return
        for _ in range(50):  # the capture's process may take a moment to appear
            started.extend(p for p in os.popen("/bin/ps -axo pid,command").read().splitlines() if str(fake) in p)
            if started:
                break
            time.sleep(0.1)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=1, energy_runs=True,
                  energy_prefix=[str(fake)], idle_s=7, sleep=sleep)
    assert started  # powermetrics was running during the idle lead
    left = [p for p in os.popen("/bin/ps -axo pid,command").read().splitlines() if str(fake) in p]
    assert left == []
    recs = store.Store(tmp_path / "results").read_run(store.Store(tmp_path / "results").run_ids()[0])
    assert recs[-1]["kind"] == "partial"


def test_terminations_stop_a_bench_at_its_next_safe_point():
    import signal

    before = signal.getsignal(signal.SIGTERM)
    with bench.terminations_interrupt():
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(1000):  # the handler only notes the signal: nothing is raised here
            pass
        noted = bench.Termination.requested
        with pytest.raises(KeyboardInterrupt, match="signal 15"):
            bench.interruptible_sleep(5)  # a safe point: it raises within half a second
    assert noted == signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == before and bench.Termination.requested is None


def test_a_second_signal_is_only_noted_too():
    """A hang-up comes twice within a millisecond: neither may raise where it lands (inside a record's write)."""
    import signal

    with bench.terminations_interrupt():
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGHUP)
        for _ in range(100000):  # not a safe point: a raising handler would end this loop
            pass
        noted = bench.Termination.requested
        with pytest.raises(KeyboardInterrupt, match="signal 15"):
            bench.check_termination()
    assert noted == signal.SIGTERM


CHILD = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(60)"


def gone(pid_file):
    import time

    for _ in range(100):  # the child writes its pid as it starts
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.05)
    pid = int(pid_file.read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_a_termination_stops_the_engine_process_within_a_guard_interval(tmp_path, monkeypatch):
    import signal
    import time

    monkeypatch.setattr(bench, "GUARD_INTERVAL_S", 0.1)
    pid_file = tmp_path / "pid"
    with bench.terminations_interrupt():
        def stop_soon():
            for _ in range(100):  # once the child runs
                if pid_file.exists() and pid_file.read_text():
                    break
                time.sleep(0.05)
            bench.Termination.requested = signal.SIGTERM

        import threading
        threading.Thread(target=stop_soon).start()
        start = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            bench.run_engine([sys.executable, "-c", CHILD, str(pid_file)], tmp_path / "a.log")
        assert time.monotonic() - start < 20 and gone(pid_file)


def test_an_engine_killed_by_a_group_signal_is_a_stop_not_an_engine_failure(tmp_path):
    """A terminal's Ctrl-C reaches the engine too and ends it; the bench must stop, not record an engine failure, and
    an interrupt in the last run must not be lost."""
    import signal

    def runner(argv, log_path, timeout_s, guard):
        bench.Termination.requested = signal.SIGINT  # the group's signal: the harness's handler noted it...
        return bench.run_engine([sys.executable, "-c", "import os, signal; signal.signal(signal.SIGINT, "
                                 "signal.SIG_DFL); os.kill(os.getpid(), signal.SIGINT)"], log_path, timeout_s, guard)

    with bench.terminations_interrupt(), pytest.raises(KeyboardInterrupt):  # ...and the engine died of it
        run_bench(tmp_path, [ne_arm(tmp_path)], runner, runs=1)
    results_store = store.Store(tmp_path / "results")
    recs = results_store.read_run(results_store.run_ids()[0])
    assert not [r for r in recs if r["kind"] == "error"]
    assert recs[-1]["kind"] == "partial" and recs[-1]["plan_index"] == 0 and recs[-1]["completed"] == 0


def test_a_log_that_cannot_print_never_stops_a_bench(tmp_path):
    def log(line):
        raise BlockingIOError(35, "Resource temporarily unavailable")  # a slow, non-blocking stdout

    run, results = bench.benchmark([mlx_arm(tmp_path), ne_arm(tmp_path)], ["W1-short"], runs=1,
                                   root=tmp_path / "results", log=log, runner=FakeEngines(lambda argv: 10.0),
                                   fingerprint=FINGERPRINT, environment=lambda: dict(ENV),
                                   guard=bench.MemoryGuard(Readings()), sleep=lambda s: None)
    assert results and results_of(run)[0][-1]["kind"] == "result"


def test_a_guard_stop_is_marked_on_the_run_for_the_exit_status(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "GUARD_INTERVAL_S", 0.05)

    def runner(argv, log_path, timeout_s, guard):
        return bench.run_engine([sys.executable, "-c", "import time; time.sleep(60)"], log_path, timeout_s, guard)

    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], runner, runs=1,
                       guard=bench.MemoryGuard(Readings(pressure=[4, 4, 4])))
    assert run.stopped.startswith("memory guard: memory pressure critical")


def test_a_prompt_that_cannot_be_made_is_an_error_record_and_the_bench_goes_on(tmp_path, monkeypatch):
    real = workloads.prompt_tokens

    def prompt_tokens(seed, count, vocab):
        if seed == 0:
            raise OSError(28, "No space left on device")
        return real(seed, count, vocab)

    monkeypatch.setattr(workloads, "prompt_tokens", prompt_tokens)
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=2)
    recs, results = results_of(run)
    assert [(r["plan_index"], r["message"][:30]) for r in recs if r["kind"] == "error"] == [
        (0, "the prompt could not be writte")]
    assert results[("soliton/coreml/ne", "decode_tok_s")]["n_runs"] == 1


def test_a_raw_output_that_cannot_be_kept_still_gives_samples(tmp_path):
    engines = FakeEngines(lambda argv: 10.0)

    def runner(argv, log_path, timeout_s, guard):
        (log_path.parent / "000.json").mkdir(exist_ok=True)  # the raw output's path is taken
        return engines(argv, log_path, timeout_s, guard)

    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], runner, runs=1)
    recs, results = results_of(run)
    assert [r["message"][:39] for r in recs if r["kind"] == "error"] == ["the engine's raw output could not be ke"]
    assert len([r for r in recs if r["kind"] == "sample"]) == 4 and results


def test_an_energy_type_error_keeps_the_samples(tmp_path, monkeypatch):
    fake = tmp_path / "powermetrics"
    fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(600)\n")
    fake.chmod(0o755)

    def broken(capture, started_ns, result):
        raise TypeError("an unexpected plist value")

    monkeypatch.setattr(bench, "run_energy", broken)
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=1, energy_runs=True,
                       energy_prefix=[str(fake)], idle_s=0)
    recs, _ = results_of(run)
    assert [r["message"][:34] for r in recs if r["kind"] == "error"] == ["energy: an unexpected plist value;"]
    assert len([r for r in recs if r["kind"] == "sample" and r["plan_index"] == 1]) == 4


def test_the_fingerprint_comes_from_the_benchs_one_driver(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(hardware, "fingerprint",
                        lambda driver=None, timeout_s=None: seen.append((driver, timeout_s)) or FINGERPRINT)
    bench.benchmark([ne_arm(tmp_path)], ["W1-short"], runs=1, root=tmp_path / "results", log=lambda line: None,
                    runner=FakeEngines(lambda argv: 10.0), environment=lambda: dict(ENV), sleep=lambda s: None)
    assert seen == [(tmp_path / "soliton-bench-driver", bench.TOOL_TIMEOUT_S)]


def test_a_neural_engine_baseline_arm_carries_the_placement_verdict(tmp_path):
    base = ne_arm(tmp_path, "soliton/coreml/ne", "baseline")
    cpu = bench.bundle_arm("soliton/coreml/cpu", base.bundle, "fake.soliton", "soliton/coreml/cpu", "candidate")
    hello = bench.hello([base, cpu], FINGERPRINT, "scored", False)
    assert hello["engine"] == "soliton/coreml/cpu" and hello["placement_summary"]["verdict"] == "ne_planned"
    assert bench.hello([cpu], FINGERPRINT, "scored", False)["placement_summary"] is None


def args(**given):
    defaults = {"bundle": None, "matrix": None, "checkpoint": None, "revision": None, "engine": None, "baseline": None,
                "workload": None, "runs": None, "bar": [], "energy": False, "kv": "surface", "capacity": None,
                "cooldown": None, "thermal_gate": None, "timeout": 3600.0, "seed": 0, "diagnostic": False}
    import argparse
    return argparse.Namespace(**{**defaults, **given})


def checkpoint_dir(tmp_path):
    folder = tmp_path / "ckpt"
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text('{"vocab_size": 1024}')
    return str(folder)


@pytest.mark.parametrize("given, error", [
    ({"seed": -1}, "--seed and --cooldown"), ({"cooldown": -5.0}, "--seed and --cooldown"),
    ({"bar": ["decode_tok_s=inf"]}, "positive ratio"),
    ({"bar": ["decode_tok_s=1", "W1-short:decode_tok_s=2"], "baseline": "mlx/gpu"}, "two success bars"),
    ({"bar": ["W2:decode_tok_s=1"], "baseline": "mlx/gpu"}, "which this bench does not run"),
])
def test_the_command_line_refuses_what_the_plan_would_reject(tmp_path, given, error):
    with pytest.raises(bench.BenchError, match=error):
        bench.bench_inputs(args(checkpoint=checkpoint_dir(tmp_path), **given))


def test_a_matrix_refuses_the_settings_it_sets(tmp_path):
    for given in ({"energy": True}, {"cooldown": 5.0}, {"thermal_gate": "fair"}):
        with pytest.raises(bench.BenchError, match="--matrix sets"):
            bench.bench_inputs(args(matrix=tmp_path / "m.yaml", **given))


def test_a_bench_refuses_bad_bars_and_settings_before_writing_anything(tmp_path):
    for kw in ({"success_bars": [("W2", "decode_tok_s", 1.0)]}, {"seed": -1},
               {"success_bars": [("W1-short", "decode_tok_s", float("nan"))]}):
        with pytest.raises(bench.BenchError):
            run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), **kw)
    assert not (tmp_path / "results").exists()


# --- the second review's findings: each test fails without its fix


def test_a_signal_that_is_ignored_stays_ignored():
    import signal

    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as under nohup
    try:
        with bench.terminations_interrupt():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_a_signal_during_a_record_write_waits_for_the_write(tmp_path, monkeypatch):
    """SIGTERM arrives while a record is being synced: the handler only notes it, the write completes, and the stop
    comes at the next safe point, so the stream stays whole and the next record takes the next seq."""
    import signal

    writer = records.RecordWriter(tmp_path / "records.jsonl", "0" * 16)
    hello = {"kind": "hello", "format": "soliton-record", "format_version": 1, "harness": "0.0.0", "run_kind": "scored",
             "engine": "mlx/gpu", "bundle_hash": None, "metrics": [{"name": "ttft_ms", "unit": "ms",
                                                                   "direction": "minimize"}],
             "fingerprint": FINGERPRINT, "toolchain": {"soliton": "0.0.0"}, "placement_summary": None}
    real_fsync = os.fsync

    def fsync(fd):
        os.kill(os.getpid(), signal.SIGTERM)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(KeyboardInterrupt), bench.terminations_interrupt():
        writer.write(hello)
        assert writer.count == 1
        bench.check_termination()
    monkeypatch.setattr(os, "fsync", real_fsync)
    writer.write({"kind": "partial", "completed": 0, "message": "interrupted"})
    writer.close()
    assert [r["seq"] for r in records.read(tmp_path / "records.jsonl")] == [0, 1]


def test_an_interrupt_writes_the_results_of_what_ran_then_the_partial_record(tmp_path):
    engines = FakeEngines(lambda argv: 10.0)

    def runner(argv, log_path, timeout_s, guard):
        if len(engines.calls) == 3:
            raise KeyboardInterrupt
        return engines(argv, log_path, timeout_s, guard)

    with pytest.raises(KeyboardInterrupt):
        run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], runner, runs=3)
    results_store = store.Store(tmp_path / "results")
    recs = results_store.read_run(results_store.run_ids()[0])
    assert recs[-1]["kind"] == "partial" and recs[-1]["completed"] == 3 and recs[-1]["plan_index"] == 3
    results = [r for r in recs if r["kind"] == "result"]
    decode = next(r for r in results if r["arm"] == "soliton/coreml/ne" and r["metric"] == "decode_tok_s")
    assert decode["n_runs"] == 2
    # two runs a side: compared, but no success bar is judged on fewer than stats.MIN_RUNS runs
    assert "comparison" in decode


def test_no_bar_is_judged_on_fewer_than_three_runs_a_side(tmp_path):
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=2,
                       success_bars=[("W1-short", "decode_tok_s", 0.5)])
    _, results = results_of(run)
    comparison = results[("soliton/coreml/ne", "decode_tok_s")]["comparison"]
    assert comparison["verdict"] == "inconclusive" and "success_bar" not in comparison


def test_results_are_never_written_twice(tmp_path):
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=1)
    recs, _ = results_of(run)
    count = len([r for r in recs if r["kind"] == "result"])
    point = bench.point_key({"prompt_tokens": 512, "generate_tokens": 128})
    cells = {("mlx/gpu", "W1-short", point): [{"decode_tok_s": 99.0}]}
    skip = {("mlx/gpu", "W1-short", point, "decode_tok_s")}
    with store.Store(tmp_path / "other").create_run(
            bench.hello([mlx_arm(tmp_path)], FINGERPRINT, "scored", False),
            bench.plan([mlx_arm(tmp_path)], [workloads.WORKLOADS["W1-short"]], 1, 0)) as other:
        assert bench.write_results(other, [mlx_arm(tmp_path)], cells, {}, workloads.METRICS, {}, "scored",
                                   skip=skip) == []
    assert count > 0


def test_bars_on_an_engines_own_memory_measure_are_refused_across_engine_families(tmp_path):
    with pytest.raises(bench.BenchError, match="bar memory_gb instead"):
        run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0),
                  success_bars=[("W1-short", "wired_growth_gb", 1.0)])
    base = ne_arm(tmp_path, "soliton/coreml/ne", "baseline")
    bench.check_bars([("W1-short", "wired_growth_gb", 1.0)], ["W1-short"], [base, base])  # one family: fine


def test_runs_are_at_least_a_few_seconds_apart(tmp_path):
    slept = []
    run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=2,
              sleep=slept.append)
    assert slept == [bench.SETTLE_S] * 3


def test_a_capture_that_cannot_be_stopped_stops_the_bench(tmp_path, monkeypatch):
    fake = tmp_path / "powermetrics"
    fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(600)\n")
    fake.chmod(0o755)
    real_stop = energy.Capture.stop

    def stop(self, settle_s=None):
        real_stop(self, settle_s=0)
        self.stuck = True  # as if powermetrics outlived every signal

    monkeypatch.setattr(energy.Capture, "stop", stop)
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), runs=2, energy_runs=True,
                       energy_prefix=[str(fake)], idle_s=0)
    recs, _ = results_of(run)
    assert recs[-1]["kind"] == "partial" and recs[-1]["completed"] == 2 and "plan_index" not in recs[-1]
    assert [r["message"][:30] for r in recs if r["kind"] == "error"][-1] == "energy capture: powermetrics o"
    assert run.stopped.startswith("energy capture")


def test_the_hello_names_the_commit_the_harness_ran_from(tmp_path):
    import re

    record = bench.hello([ne_arm(tmp_path)], FINGERPRINT, "scored", False)
    assert re.fullmatch(r"\d+(\.\d+)*\+g[0-9a-f]{12}(\.dirty)?", record["toolchain"]["soliton"])
    records.validate({**record, "run_id": "0" * 16, "seq": 0})
    assert bench.source_revision(tmp_path) == ""  # not a git checkout



def test_an_engine_that_outlives_sigkill_stops_the_bench(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "GUARD_INTERVAL_S", 0.05)
    real_stop = bench.stop_process
    monkeypatch.setattr(bench, "stop_process", lambda proc: real_stop(proc) and False)  # as if it never died

    def runner(argv, log_path, timeout_s, guard):
        return bench.run_engine([sys.executable, "-c", "import time; time.sleep(60)"], log_path, timeout_s, guard)

    calls = []
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], lambda *a: calls.append(1) or runner(*a), runs=2,
                       guard=bench.MemoryGuard(Readings(pressure=[4, 4, 4])))
    recs, _ = results_of(run)
    assert len(calls) == 1 and recs[-1]["kind"] == "partial" and recs[-1]["completed"] == 0
    assert [r["message"][:30] for r in recs if r["kind"] == "error"] == ["engine process: the engine pro"]
    assert "stopped for: memory pressure critical" in recs[-1]["message"]  # what it was stopped for is kept
    assert run.stopped.startswith("engine process")


def test_a_stopped_process_is_reported_gone():
    import subprocess

    proc = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, "
                             "signal.SIG_IGN); time.sleep(60)"])
    import time
    time.sleep(0.3)
    assert bench.stop_process(proc, term_wait_s=0.2, kill_wait_s=5) is True  # SIGTERM ignored, SIGKILL is not


def test_a_stuck_capture_during_a_guard_stop_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "GUARD_INTERVAL_S", 0.05)
    fake = tmp_path / "powermetrics"
    fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(600)\n")
    fake.chmod(0o755)
    real_stop = energy.Capture.stop

    def stop(self, settle_s=None):
        real_stop(self, settle_s=0)
        self.stuck = True

    monkeypatch.setattr(energy.Capture, "stop", stop)
    engines = FakeEngines(lambda argv: 10.0)

    def runner(argv, log_path, timeout_s, guard):
        if engines.calls:  # the energy run: stopped by the guard
            return bench.run_engine([sys.executable, "-c", "import time; time.sleep(60)"], log_path, timeout_s, guard)
        return engines(argv, log_path, timeout_s, guard)

    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], runner, runs=1, energy_runs=True, energy_prefix=[str(fake)],
                       idle_s=0, guard=bench.MemoryGuard(Readings(pressure=[4, 4, 4])))
    recs, _ = results_of(run)
    messages = [r["message"][:30] for r in recs if r["kind"] == "error"]
    assert messages == ["memory guard: memory pressure ", "energy capture: powermetrics o"]
    assert recs[-1]["kind"] == "partial"


def test_a_tool_that_hangs_is_stopped():
    import time

    start = time.monotonic()
    with pytest.raises(hardware.HardwareError):
        hardware.command(sys.executable, "-c", "import time; time.sleep(30)", timeout_s=0.5)
    assert time.monotonic() - start < 10



def test_the_guard_bounds_every_reading():
    seen = []

    class Watched(Readings):
        def memory_pressure(self, timeout_s=None):
            seen.append(timeout_s)
            return 1

        def wired_bytes(self, timeout_s=None):
            seen.append(timeout_s)
            return 1 << 30

        def swap_used_bytes(self, timeout_s=None):
            seen.append(timeout_s)
            return 0

    guard = bench.MemoryGuard(Watched())
    guard.baseline()
    guard.check()
    assert seen == [bench.TOOL_TIMEOUT_S] * 5


def test_the_fingerprint_bounds_every_tool(monkeypatch):
    calls = []

    def command(*argv, timeout_s=None):
        calls.append((argv[0], timeout_s))
        return {"env": '{"thermal_state": "nominal", "low_power_mode": false, "ne_cores": 16}',
                "-productVersion": "27.2", "-buildVersion": "26B123", "-version": "Xcode 27.2\nBuild version 27B52",
                "ps": "Now drawing from 'AC Power'", "SPDisplaysDataType": "{}"}.get(argv[-1], "1")

    monkeypatch.setattr(hardware, "command", command)
    record = hardware.fingerprint("/x/driver", timeout_s=7)
    assert record["os_build"] == "26B123" and calls and {t for _, t in calls} == {7}


def test_only_a_closed_stdout_sends_it_to_dev_null():
    import subprocess

    code = """
import os, sys
from soliton_harness import bench
r, w = os.pipe()
os.close(r)
os.dup2(w, 1)            # standard output: a pipe nobody reads
say = bench.quiet_failures(print)
for _ in range(100):
    say("x" * 1000)      # EPIPE once the pipe's buffer fills: stdout goes to /dev/null
sys.exit(3)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, close_fds=False)
    assert proc.returncode == 3, proc.stderr  # the flush at exit cannot turn it into 120
    before = sys.stdout

    def blocked(line):
        raise BlockingIOError(35, "Resource temporarily unavailable")

    bench.quiet_failures(blocked)("a line")
    assert sys.stdout is before  # a slow stdout only loses its line


def test_a_full_stdout_never_changes_the_exit_status():
    import subprocess

    code = """
import os, sys
from soliton_harness import bench
r, w = os.pipe()
os.dup2(w, 1)
os.set_blocking(1, False)  # a full, non-blocking pipe: its reader never reads (r stays open)
say = bench.quiet_failures(print)
for _ in range(100):
    say("x" * 1000)        # EAGAIN once it fills: the line is lost, stdout stays
bench.settle_stdout()      # what run_command does on the way out
sys.exit(3)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, close_fds=False)
    assert proc.returncode == 3, proc.stderr


def test_a_tool_that_outlives_sigkill_is_given_up(monkeypatch):
    import subprocess
    import time

    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)  # as if SIGKILL did not end it
    start = time.monotonic()
    with pytest.raises(hardware.HardwareError, match="ran longer"):
        hardware.command(sys.executable, "-c", "import time; time.sleep(12)", timeout_s=0.5)
    assert time.monotonic() - start < 10


def test_a_tool_that_prints_invalid_utf8_still_gives_text():
    out = hardware.command(sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ok\\xff')")
    assert out == "ok�"


# --- W8: a workload on a content prompt set (ADR-046)


def rendered(vocab=1024, lengths=None):
    """content-v1's main split as ids a fake tokenizer gives: lengths from each prompt's place, ids from its id."""
    out = {}
    for i, e in enumerate(content_prompts.prompts("content-v1", split="main")):
        start = int(hashlib.sha256(e["id"].encode()).hexdigest()[:8], 16)
        out[e["id"]] = [(start + k) % vocab for k in range((lengths or {}).get(e["id"], 20 + 7 * i))]
    return out


class Render:
    """A fake renderer: records each call (folder, set, vocabulary); gives `by_folder`'s rendering or `rendered()`."""

    def __init__(self, by_folder=None):
        self.calls, self.by_folder = [], by_folder or {}

    def __call__(self, folder, name, vocab):
        self.calls.append((folder, name, vocab))
        return self.by_folder.get(folder, rendered(vocab))


def by_type():
    main = content_prompts.prompts("content-v1", split="main")
    return {t: [e["id"] for e in main if e["type"] == t] for t in content_prompts.TYPES}


def test_w8_rounds_walk_each_types_prompts_and_both_arms_get_the_same_ids(tmp_path):
    engines, render = FakeEngines(lambda argv: 10.0, noise=0), Render()
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], engines, workload="W8", runs=3, render=render)
    recs, _ = results_of(run)
    plan, ids, types = recs[1], rendered(), by_type()
    # rendered once by each tokenizer the arms read: the checkpoint's folder, the bundle's own
    assert sorted(c[0] for c in render.calls) == sorted([tmp_path / "ckpt", tmp_path / "fake.soliton" / "tokenizer"])
    assert {c[1:] for c in render.calls} == {("content-v1", 1024)}
    entries = plan["entries"]
    assert len(entries) == 4 * 3 * 2 and all("seed" not in e for e in entries)
    assert [(e["operating_point"]["content_type"], e["prompt"]["id"]) for e in entries] == [
        (t, types[t][r]) for t in content_prompts.TYPES for r in range(3) for _ in range(2)]
    assert all(e["operating_point"] == {"prompt_set": "content-v1",
                                        "content_type": e["operating_point"]["content_type"], "generate_tokens": 512}
               for e in entries)
    assert all(e["prompt"]["tokens"] == len(ids[e["prompt"]["id"]]) for e in entries)
    assert [e["arm"] for e in entries[:4]] == ["mlx/gpu", "soliton/coreml/ne", "soliton/coreml/ne", "mlx/gpu"]
    canonical = json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()
    assert plan["prompt_set"] == {"revision": content_prompts.revision("content-v1"),
                                  "ids_sha256": "sha256:" + hashlib.sha256(canonical).hexdigest()}
    # each run's prompt is its entry's content prompt, one file for both arms of a round
    for entry, argv in zip(entries, engines.calls, strict=True):
        path = pathlib.Path(arg(argv, "--prompt-file"))
        prompt_id = entry["prompt"]["id"]
        assert path.name == f"content-v1.{prompt_id}.json" and json.loads(path.read_text()) == ids[prompt_id]
        assert arg(argv, "--generate") == "512"
        if "--bundle" in argv:
            assert arg(argv, "--capacity") == "2048"
    # a result per arm, content type and metric, prefill throughput from each run's own prompt
    results = [r for r in recs if r["kind"] == "result"]
    assert {(r["arm"], r["operating_point"]["content_type"]) for r in results} == {
        (a, t) for a in ("mlx/gpu", "soliton/coreml/ne") for t in content_prompts.TYPES}
    prefill = {(r["arm"], r["operating_point"]["content_type"]): r["mean"] for r in results
               if r["metric"] == "prefill_tok_s"}
    for t in content_prompts.TYPES:
        assert prefill[("mlx/gpu", t)] == pytest.approx(statistics.fmean(len(ids[p]) / 0.1 for p in types[t][:3]))
    assert all(r["comparison"]["baseline_arm"] == "mlx/gpu" for r in results
               if r["arm"] == "soliton/coreml/ne" and r["metric"] == "decode_tok_s")
    summary = bench.summary([mlx_arm(tmp_path), ne_arm(tmp_path)], results)
    assert "soliton/coreml/ne W8 prose/512: decode_tok_s" in summary
    assert "(the geometric mean over 3 prompts both ran)" in summary


def test_w8_takes_every_prompt_of_a_type_by_default(tmp_path):
    arms = [ne_arm(tmp_path)]
    content = bench.content_prompts_for(arms, "content-v1", Render())
    w8 = workloads.WORKLOADS["W8"]
    assert w8.runs == len(by_type()["prose"]) == 12
    entries = bench.plan(arms, [w8], w8.runs, 0, content=content)["entries"]
    assert [e["prompt"]["id"] for e in entries if e["operating_point"]["content_type"] == "chat"] == by_type()["chat"]
    assert workloads.CONTENT_TYPES == content_prompts.TYPES


def test_a_w8_plan_is_reproducible_and_names_the_ids_it_gives(tmp_path):
    arms = [mlx_arm(tmp_path), ne_arm(tmp_path)]
    content = bench.content_prompts_for(arms, "content-v1", Render())
    w = [workloads.WORKLOADS["W8"]]
    a = bench.plan(arms, w, 12, 0, content=content)
    assert a == bench.plan(arms, w, 12, 0, content=content) and len(a["entries"]) == 4 * 12 * 2
    records.validate({**a, "run_id": "0" * 16, "seq": 1})
    other = bench.ContentPrompts(content.revision, {**content.ids, "chat-05": content.ids["chat-05"][1:]},
                                 content.order)
    b = bench.plan(arms, w, 12, 0, content=other)
    assert b["matrix_sha256"] != a["matrix_sha256"] and b["prompt_set"]["ids_sha256"] != a["prompt_set"]["ids_sha256"]
    # the seed draws nothing on a content workload
    assert bench.plan(arms, w, 12, 5, content=content)["entries"] == a["entries"]


def test_w8_refuses_more_runs_than_a_type_has_prompts(tmp_path):
    with pytest.raises(bench.BenchError, match="has 12 prompts in content-v1's main split, fewer than the 13 runs"):
        run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), workload="W8", runs=13,
                  render=Render())
    assert not (tmp_path / "results").exists()


def other_rendering(change):
    found = rendered()
    change(found)
    return found


@pytest.mark.parametrize("change, error", [
    (lambda r: r.update({"chat-03": r["chat-03"][:-1]}), "renders chat-03 of content-v1 otherwise than"),
    (lambda r: r.update({"prose-01": [1024]}), "renders prose-01 of content-v1 as no ids, or as ids outside the "
                                               "vocabulary of 1024"),
    (lambda r: r.update({"prose-02": []}), "renders prose-02 of content-v1 as no ids"),
    (lambda r: r.pop("random-15"), "did not render every prompt of content-v1's main split"),
    (lambda r: r.update({"prose-04": [1]}), "did not render every prompt of content-v1's main split"),
], ids=["another rendering", "outside the vocabulary", "no ids", "a prompt missing", "a held-out prompt"])
def test_w8_refuses_renderings_the_arms_could_not_share(tmp_path, change, error):
    render = Render({tmp_path / "ckpt": other_rendering(change)})
    engines = FakeEngines(lambda argv: 10.0)
    with pytest.raises(bench.BenchError, match=error):
        run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], engines, workload="W8", runs=3, render=render)
    assert engines.calls == [] and not (tmp_path / "results").exists()


def test_w8_refuses_a_prompt_the_kv_capacity_cannot_hold_before_anything_runs(tmp_path):
    render = Render({tmp_path / "fake.soliton" / "tokenizer": rendered(lengths={"code-copy-02": 1600})})
    engines = FakeEngines(lambda argv: 10.0)
    with pytest.raises(bench.BenchError, match="W8 code-copy-02 on fake.soliton: 2111 positions pass the bundle's "
                                               "largest KV bucket 2048"):
        run_bench(tmp_path, [ne_arm(tmp_path)], engines, workload="W8", runs=3, render=render)
    assert engines.calls == []


def test_a_bench_takes_one_content_prompt_set(tmp_path, monkeypatch):
    monkeypatch.setitem(workloads.WORKLOADS, "W8b", workloads.Workload("W8b", (("prose", 8),), runs=3, trials=1,
                                                                       warmup=1, purpose="test", prompts="content-v2"))
    with pytest.raises(bench.BenchError, match="one content prompt set, not content-v1, content-v2"):
        bench.benchmark([ne_arm(tmp_path)], ["W8", "W8b"], root=tmp_path / "results", render=Render())


def test_w8_results_are_indexed_by_content_type(tmp_path):
    run, _ = run_bench(tmp_path, [ne_arm(tmp_path)], FakeEngines(lambda argv: 10.0), workload="W8", runs=3,
                       render=Render())
    results_store = store.Store(tmp_path / "results")
    assert results_store.rebuild_index() == 1
    con = sqlite3.connect(results_store.index_path)
    try:
        rows = con.execute("SELECT workload, prompt_tokens, generate_tokens, prompt_set, content_type FROM results "
                           "WHERE metric = 'decode_tok_s' ORDER BY content_type").fetchall()
    finally:
        con.close()
    assert rows == [("W8", None, 512, "content-v1", t) for t in sorted(content_prompts.TYPES)]


def test_plans_of_random_prompt_workloads_are_what_they_were():
    """Content points changed how the bench keys its points; the plans of the other workloads are byte for byte those
    of the code before them (main at 66024f7, whose bench last changed in de520ee), keys in the order they are
    written, so the same inputs still expand to the same plan."""
    root = pathlib.Path("/x")
    info = soliton_coreml.BundleInfo(path=root / "fake.soliton", content_hash=HASH, vocab=1024, buckets=(2048,),
                                     source="mlx-community/fake", revision="0" * 40,
                                     placement={"verdict": "ne_planned", "levels": ["L0", "L1"]})
    arms = [bench.Arm("mlx/gpu", "mlx/gpu", "mlx-community/fake", root / "ckpt", "sha256:" + "cd" * 32, "baseline",
                      1024), bench.bundle_arm("soliton/coreml/ne", info, "fake.soliton", "soliton/coreml/ne",
                                              "candidate")]
    for names, digest in ((["W1-short"], "253ddbf6d953b37beb2ca40e934123a06120c7db0a104aec667134c173a65f98"),
                          (["W1", "W2", "W3", "W6"],
                           "24b035cc7665d96cae42564ace441c43eeb1900aadb884b1e15295c41502fc12")):
        p = bench.plan(arms, [workloads.WORKLOADS[n] for n in names], 3, 7, energy_runs=True,
                       success_bars=[(names[0], "decode_tok_s", 1.1)])
        assert hashlib.sha256(json.dumps(p, separators=(",", ":")).encode()).hexdigest() == digest, names


def test_the_prompts_are_rendered_in_a_process_of_their_own(tmp_path):
    """engines.tokens, spawned by the bench, renders the set as content_prompts does in this process, with a tokenizer
    on disk (the tiny model's word-level tokenizer, given a chat template); a folder without one is refused."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "runtime"))
    from mlx_lm.tokenizer_utils import load
    from test_prototype import tokenizer_files

    folder = tmp_path / "tokenizer"
    folder.mkdir()
    for name, text in tokenizer_files().items():
        (folder / name).write_text(text)
    config = json.loads((folder / "tokenizer_config.json").read_text())
    config["chat_template"] = ("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
                               "{% if add_generation_prompt %}assistant:{% endif %}")
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    tokenizer = load(folder)
    want = {e["id"]: content_prompts.tokens(e, tokenizer, 1024) for e in content_prompts.prompts("content-v1",
                                                                                                   split="main")}
    assert bench.spawn_render(folder, "content-v1", 1024) == want
    with pytest.raises(bench.BenchError, match="could not be rendered with"):
        bench.spawn_render(tmp_path / "nowhere", "content-v1", 1024)


def prompt_step(slower=1.0):
    """A fake engine's step in ms that grows with its run's prompt (so prompts differ a lot), a bundle engine's
    `slower` times mlx/gpu's."""
    def step(argv):
        prompt = json.loads(open(arg(argv, "--prompt-file")).read())
        return (10.0 + len(prompt) / 10) * (slower if "--bundle" in argv else 1.0)
    return step


def comparisons(recs, metric):
    return {r["operating_point"]["content_type"]: r["comparison"] for r in recs
            if r["kind"] == "result" and r["metric"] == metric and "comparison" in r}


def test_a_w8_run_lost_on_one_side_never_compares_one_set_of_prompts_with_another(tmp_path):
    """An A/A W8 bench whose candidate loses its run on the longest of its four code-copy prompts: the comparison
    pairs the three prompts both arms measured, so the ratio stays 1 and a bar of 1.01 stays missed; pooled, the lost
    prompt would have moved the ratio and met the bar. The comparison that lost a run says so and is inconclusive.
    With fewer than three pairs a comparison judges no bar."""
    arms = [ne_arm(tmp_path, label="soliton/coreml/ne", role="baseline"),
            ne_arm(tmp_path, label="soliton/coreml/ne#2", role="candidate")]
    content = bench.content_prompts_for(arms, "content-v1", Render())
    def longest_code_copy_run(runs):
        entries = bench.plan(arms, [workloads.WORKLOADS["W8"]], runs, 0, content=content)["entries"]
        return max((e for e in entries if e["arm"] == "soliton/coreml/ne#2"
                    and e["operating_point"]["content_type"] == "code_copy"), key=lambda e: e["prompt"]["tokens"])

    lost = longest_code_copy_run(4)
    engines = FakeEngines(prompt_step(), noise=0, fail={lost["index"]})
    run, _ = run_bench(tmp_path, arms, engines, workload="W8", runs=4, render=Render(),
                       success_bars=[("W8", "decode_tok_s", 1.01)])
    recs, _ = results_of(run)
    decode = comparisons(recs, "decode_tok_s")
    assert decode["code_copy"]["pairs"] == 3 and {decode[t]["pairs"] for t in ("prose", "chat", "random")} == {4}
    assert all(c["ratio"] == pytest.approx(1.0) for c in decode.values())
    assert {t: c["verdict"] for t, c in decode.items()} == {
        "code_copy": "inconclusive", "prose": "within_noise", "chat": "within_noise", "random": "within_noise"}
    assert decode["code_copy"]["lost_runs"] == {"baseline": 0, "candidate": 1}
    assert decode["prose"]["lost_runs"] == {"baseline": 0, "candidate": 0}
    assert decode["code_copy"]["success_bar"] == {"minimum_ratio": 1.01, "met": False, "verdict": "inconclusive"}
    assert decode["prose"]["success_bar"] == {"minimum_ratio": 1.01, "met": False, "verdict": "within_noise"}
    assert comparisons(recs, "prefill_tok_s")["code_copy"]["ratio"] == pytest.approx(1.0)
    own = [r for r in recs if r["kind"] == "result" and r["metric"] == "decode_tok_s"
           and r["operating_point"]["content_type"] == "code_copy"]
    assert sorted(r["n_runs"] for r in own) == [3, 4]    # each arm's own result keeps all of its runs
    # pooled over each arm's runs, the lost prompt would have moved the ratio past the bar
    by_arm = {r["arm"]: r["mean"] for r in own}
    assert by_arm["soliton/coreml/ne#2"] / by_arm["soliton/coreml/ne"] > 1.01
    two = FakeEngines(prompt_step(), noise=0, fail={longest_code_copy_run(3)["index"]})
    run, _ = run_bench(tmp_path / "three", arms, two, workload="W8", runs=3, render=Render(),
                       success_bars=[("W8", "decode_tok_s", 1.01)])
    recs, _ = results_of(run)
    few = comparisons(recs, "decode_tok_s")["code_copy"]
    assert few["pairs"] == 2 and few["verdict"] == "inconclusive" and "success_bar" not in few


def test_a_w8_shift_on_every_prompt_is_found_though_the_prompts_spread_far_more(tmp_path):
    """A candidate 8% slower on every prompt, prompts whose steps differ by up to 4x: the paired comparison finds it
    worse on every content type, where an unpaired test of the same runs cannot tell (the spread between prompts
    is its standard error)."""
    engines = FakeEngines(prompt_step(slower=1.08), noise=0.01)
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], engines, workload="W8", runs=12,
                       render=Render())
    recs, _ = results_of(run)
    decode = comparisons(recs, "decode_tok_s")
    assert set(decode) == set(content_prompts.TYPES)
    for t, c in decode.items():
        assert c["verdict"] == "worse" and c["pairs"] == 12 and c["ratio"] == pytest.approx(1 / 1.08, rel=0.01), t
    values = {}
    for r in (r for r in recs if r["kind"] == "sample" and not r["warmup"] and r["workload"] == "W8"
              and r["operating_point"]["content_type"] == "prose"):
        values.setdefault(r["arm"], []).append(workloads.trial_metrics(r["token_times_ns"], 1)["decode_tok_s"])
    unpaired = stats.compare(values["mlx/gpu"], values["soliton/coreml/ne"], direction="maximize",
                             relative_noise_floor=workloads.NOISE_FLOORS["decode_tok_s"])
    assert unpaired.verdict == "inconclusive"


# ------------------------------------------------------------------------------------------- the judge fails closed


def aa_arms(tmp_path):
    return [ne_arm(tmp_path, "soliton/coreml/ne", "baseline"), ne_arm(tmp_path, "soliton/coreml/ne#2")]


def shifted_arms(tmp_path):
    """An A/B of one engine whose candidate runs are the ones with --kv host (as the 10% shift test's are)."""
    base = ne_arm(tmp_path, "soliton/coreml/ne", "baseline")
    return [base, bench.bundle_arm("soliton/coreml/ne", base.bundle, "fake.soliton", "soliton/coreml/ne#2",
                                   "candidate", kv_buffers="host")]


def faster_candidate(argv):
    return 220.0 / (1.3 if arg(argv, "--kv") == "host" else 1.0)


def candidate_calls(plan, count):
    """The call numbers of the candidate's first `count` runs (a call is a plan entry when none is skipped)."""
    return [e["index"] for e in plan["entries"] if e["arm"] == "soliton/coreml/ne#2"][:count]


def test_identical_engines_never_meet_a_bar(tmp_path):
    """A/A: one engine as both arms, 10% run-to-run noise, 3 runs a side, a declared bar of 1.05 on decode
    throughput, 40 benches. The point ratio passes 1.05 in about a quarter of them; none shows a gain, so none meets
    the bar, and a bar is met only under the verdict `better`."""
    met = past = 0
    for seed in range(40):
        run, _ = run_bench(tmp_path / str(seed), aa_arms(tmp_path),
                           FakeEngines(lambda argv: 220.0, noise=0.10, seed=seed),
                           success_bars=[("W1-short", "decode_tok_s", 1.05)])
        _, results = results_of(run)
        c = results[("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]
        past += c["ratio"] >= 1.05
        met += c["success_bar"]["met"]
        assert not c["success_bar"]["met"] or c["verdict"] == "better"
        assert c["lost_runs"] == {"baseline": 0, "candidate": 0}
    assert past >= 5       # the trap is there: the point ratio alone would have met the bar
    assert met == 0


def test_a_bar_is_met_only_past_the_noise(tmp_path):
    """A candidate 30% faster, 1% noise: better, and bars of 1.1 and of 0.5 are met; a bar of 1.29, which the point
    ratio reaches but only within the noise, is not."""
    outcomes = {}
    for bar in (0.5, 1.1, 1.29, 1.5):
        run, _ = run_bench(tmp_path / str(bar), shifted_arms(tmp_path), FakeEngines(faster_candidate, seed=3),
                           success_bars=[("W1-short", "decode_tok_s", bar)])
        c = results_of(run)[1][("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]
        assert c["verdict"] == "better" and c["ratio"] == pytest.approx(1.3, rel=0.02)
        outcomes[bar] = (c["success_bar"]["met"], c["success_bar"]["verdict"], c["ratio"] >= bar)
    assert outcomes == {0.5: (True, "better", True), 1.1: (True, "better", True),
                        1.29: (False, "within_noise", True), 1.5: (False, "worse", False)}


def test_a_bar_on_a_metric_to_minimize_is_judged_on_the_inverted_ratio(tmp_path):
    """Inter-token latency 30% lower: its gain is 1 / ratio, so a bar of 1.1 is met and one of 1.5 is not."""
    for bar, met in ((1.1, True), (1.5, False)):
        run, _ = run_bench(tmp_path / str(bar), shifted_arms(tmp_path), FakeEngines(faster_candidate, seed=3),
                           success_bars=[("W1-short", "itl_p50_ms", bar)])
        c = results_of(run)[1][("soliton/coreml/ne#2", "itl_p50_ms")]["comparison"]
        assert c["ratio"] == pytest.approx(1 / 1.3, rel=0.02) and c["success_bar"]["met"] is met


class TimeOuts(FakeEngines):
    """Fake engines whose calls in `fail` time out."""

    def __call__(self, argv, log_path, timeout_s, guard):
        if len(self.calls) in self.fail:
            self.calls.append(argv)
            raise subprocess.TimeoutExpired(argv, timeout_s)
        return super().__call__(argv, log_path, timeout_s, guard)


def test_a_comparison_that_lost_runs_is_inconclusive_and_meets_no_bar(tmp_path):
    """Two of the candidate's five runs time out: its three survivors alone would be `better` with the bar met, but
    they are not the planned sample. The comparison counts the lost runs, is inconclusive and meets no bar; the
    summary says so."""
    arms = shifted_arms(tmp_path)
    plan = bench.plan(arms, [workloads.WORKLOADS["W1-short"]], 5, 0)
    lost = candidate_calls(plan, 2)
    run, written = run_bench(tmp_path, arms, TimeOuts(faster_candidate, seed=3, fail=lost), runs=5,
                             success_bars=[("W1-short", "decode_tok_s", 1.1)])
    recs, results = results_of(run)
    assert [(e["plan_index"], e["error"]) for e in recs if e["kind"] == "error"] == [(i, "timeout") for i in lost]
    decode = results[("soliton/coreml/ne#2", "decode_tok_s")]
    c = decode["comparison"]
    assert decode["n_runs"] == 3 and c["ratio"] == pytest.approx(1.3, rel=0.02)
    assert c["lost_runs"] == {"baseline": 0, "candidate": 2} and c["verdict"] == "inconclusive"
    assert c["success_bar"] == {"minimum_ratio": 1.1, "met": False, "verdict": "inconclusive"}
    assert {r["comparison"]["verdict"] for (a, m), r in results.items() if "comparison" in r} == {"inconclusive"}
    assert run.unmeasured == []       # every arm still measured something
    line = next(x for x in bench.summary(arms, written).splitlines() if "#2 W1-short 512/128: decode_tok_s" in x)
    assert "inconclusive (planned runs lost: 2 of soliton/coreml/ne#2, 0 of soliton/coreml/ne)" in line
    assert "bar 1.1 not met (inconclusive against the bar)" in line
    # the survivors alone are what a comparison without the count would have judged: better, and past the bar
    values = {}
    for r in (r for r in recs if r["kind"] == "sample" and not r["warmup"]):
        values.setdefault((r["arm"], r["plan_index"]), []).append(
            workloads.trial_metrics(r["token_times_ns"], 512)["decode_tok_s"])
    per_run = {arm: [statistics.fmean(v) for (a, _), v in values.items() if a == arm] for arm in ("soliton/coreml/ne",
                                                                                                 "soliton/coreml/ne#2")}
    survivors = stats.compare(per_run["soliton/coreml/ne"], per_run["soliton/coreml/ne#2"], direction="maximize",
                              relative_noise_floor=workloads.NOISE_FLOORS["decode_tok_s"])
    assert survivors.verdict == "better" and survivors.n_candidate == 3 and survivors.ratio >= 1.1


def test_a_baseline_that_lost_a_run_makes_the_comparison_inconclusive_too(tmp_path):
    arms = shifted_arms(tmp_path)
    plan = bench.plan(arms, [workloads.WORKLOADS["W1-short"]], 4, 0)
    first_baseline = next(e["index"] for e in plan["entries"] if e["arm"] == "soliton/coreml/ne")
    run, _ = run_bench(tmp_path, arms, FakeEngines(faster_candidate, seed=3, fail={first_baseline}), runs=4)
    c = results_of(run)[1][("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]
    assert c["lost_runs"] == {"baseline": 1, "candidate": 0} and c["verdict"] == "inconclusive"


def test_an_arm_that_lost_every_run_is_marked_for_the_exit_status(tmp_path, monkeypatch):
    """Every run of the candidate fails: there is no comparison, the run names the arm (`unmeasured`), and `soliton
    bench` exits with 4, not 0."""
    arms = shifted_arms(tmp_path)
    plan = bench.plan(arms, [workloads.WORKLOADS["W1-short"]], 3, 0)
    run, _ = run_bench(tmp_path / "direct", arms, FakeEngines(faster_candidate, fail=candidate_calls(plan, 3)))
    recs, results = results_of(run)
    assert not any(a == "soliton/coreml/ne#2" for a, _ in results)
    assert not any("comparison" in r for r in results.values())
    assert run.unmeasured == ["soliton/coreml/ne#2 at W1-short 512/128"]
    fine, _ = run_bench(tmp_path / "fine", arms, FakeEngines(faster_candidate))
    assert fine.unmeasured == []

    printed = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: printed.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(bench, "MemoryGuard", lambda: None)
    for name, fail, status in (("lost", candidate_calls(plan, 3), 4), ("kept", [], 0)):
        settings = {"runs": 3, "runner": FakeEngines(faster_candidate, fail=fail), "fingerprint": FINGERPRINT,
                    "environment": lambda: dict(ENV), "sleep": lambda s: None, "log": lambda line: None}
        monkeypatch.setattr(bench, "bench_inputs", lambda a, settings=settings: (arms, ["W1-short"], settings, []))
        assert bench.bench_command(args(store=tmp_path / name)) == status
    assert any(line.startswith("error: no run gave a measurement for soliton/coreml/ne#2 at W1-short 512/128")
               for line in printed)


def hot_after(readings, state="serious"):
    """An environment whose thermal state is nominal for its first `readings` readings and `state` from then on (the
    first call of a bench only checks the driver's build)."""
    calls = {"n": 0}

    def environment():
        calls["n"] += 1
        return {**ENV, "thermal_state": "nominal" if calls["n"] <= readings else state}
    return environment


def test_a_run_the_thermal_gate_refuses_is_not_measured(tmp_path):
    """The machine stays above the gate: after the gate's longest wait each run is an error record, no engine starts,
    there is no sample and no result, and every arm is unmeasured."""
    engines, slept = FakeEngines(lambda argv: 10.0), []
    run, written = run_bench(tmp_path, aa_arms(tmp_path), engines, runs=2, thermal_gate="fair",
                             environment=hot_after(1), sleep=slept.append)
    recs, results = results_of(run)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [(e["plan_index"], e["error"]) for e in errors] == [(i, "requirement_not_met") for i in range(4)]
    assert "still serious, above the gate fair" in errors[0]["message"] and "not measured" in errors[0]["message"]
    assert engines.calls == [] and written == [] and results == {}
    assert not any(r["kind"] == "sample" for r in recs)
    assert sum(s for s in slept if s == 15) >= 4 * bench.THERMAL_WAIT_S     # it waited the gate's time out, each run
    assert len(run.unmeasured) == 2


def test_a_run_lost_to_the_thermal_gate_makes_its_comparison_inconclusive(tmp_path):
    """The machine goes above the gate before the last run only (the candidate's, 6 readings in): five runs are
    measured, and the comparison, which lost one, is inconclusive. Without a gate the same machine is measured."""
    arms = shifted_arms(tmp_path)
    readings = 1 + 2 * 5        # the build check, then two readings (before and after) for each of five runs
    run, _ = run_bench(tmp_path / "gated", arms, FakeEngines(faster_candidate, seed=3), thermal_gate="fair",
                       environment=hot_after(readings))
    recs, results = results_of(run)
    assert [(e["plan_index"], e["error"]) for e in recs if e["kind"] == "error"] == [(5, "requirement_not_met")]
    c = results[("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]
    assert c["lost_runs"] == {"baseline": 0, "candidate": 1} and c["verdict"] == "inconclusive"
    assert {s["plan_index"] for s in recs if s["kind"] == "sample"} == {0, 1, 2, 3, 4}
    run, _ = run_bench(tmp_path / "ungated", arms, FakeEngines(faster_candidate, seed=3),
                       environment=hot_after(readings))
    assert results_of(run)[1][("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]["verdict"] == "better"
    assert bench.above_gate("serious", "fair") and not bench.above_gate("fair", "fair")
    assert not bench.above_gate("critical", None)


def test_every_result_names_its_runs_kind(tmp_path):
    """A --diagnostic bench's results and summary lines say diagnostic; a scored bench's say scored."""
    arms = aa_arms(tmp_path)
    run, written = run_bench(tmp_path / "d", arms, FakeEngines(lambda argv: 10.0), run_kind="diagnostic")
    recs, results = results_of(run)
    assert results and {r["run_kind"] for r in results.values()} == {"diagnostic"}
    lines = [x for x in bench.summary(arms, written).splitlines() if not x.startswith("placement of")]
    assert lines and all(x.startswith("[diagnostic] soliton/coreml/ne") for x in lines)
    run, written = run_bench(tmp_path / "s", arms, FakeEngines(lambda argv: 10.0))
    assert {r["run_kind"] for r in results_of(run)[1].values()} == {"scored"}
    assert "[diagnostic]" not in bench.summary(arms, written)


def test_an_energy_result_is_diagnostic_in_a_scored_bench(tmp_path):
    """Energy runs have powermetrics beside them and are diagnostic: their result says so whatever the bench's kind,
    and counts its lost runs against the plan's energy runs."""
    arms = aa_arms(tmp_path)
    point = bench.point_key({"prompt_tokens": 512, "generate_tokens": 128})
    cells = {(a.label, "W1-short", point): [{"decode_tok_s": 4.5, "load_ms": 7.0}] * 3 + [{"energy_per_token_mj": e}
                                                                                         for e in energies]
             for a, energies in zip(arms, ([50.0, 50.5, 49.5], [50.2, 49.8]), strict=True)}
    planned = {(a.label, "W1-short", point, energy_run): 3 for a in arms for energy_run in (False, True)}
    with store.Store(tmp_path / "results").create_run(
            bench.hello(arms, FINGERPRINT, "scored", True),
            bench.plan(arms, [workloads.WORKLOADS["W1-short"]], 3, 0, energy_runs=True)) as run:
        written = bench.write_results(run, arms, cells, {}, bench.metric_list(True), planned, "scored")
    kinds = {(r["arm"], r["metric"]): r["run_kind"] for r in written}
    assert kinds[("soliton/coreml/ne", "energy_per_token_mj")] == "diagnostic"
    assert kinds[("soliton/coreml/ne", "decode_tok_s")] == "scored"
    by = {(r["arm"], r["metric"]): r for r in written}
    energy_comparison = by[("soliton/coreml/ne#2", "energy_per_token_mj")]["comparison"]
    assert energy_comparison["lost_runs"] == {"baseline": 0, "candidate": 1}
    assert energy_comparison["verdict"] == "inconclusive"
    assert by[("soliton/coreml/ne#2", "decode_tok_s")]["comparison"]["lost_runs"] == {"baseline": 0, "candidate": 0}
    assert "ci" not in by[("soliton/coreml/ne#2", "energy_per_token_mj")]      # two runs: no interval
    line = next(x for x in bench.summary(arms, written).splitlines() if "#2 W1-short 512/128: energy" in x)
    assert line.startswith("[diagnostic] ") and "no interval on fewer than 3 runs, 2 runs" in line


def short_output(change):
    """Fake engines (10 ms steps) whose first run's output `change` alters before the bench reads it."""
    engines = FakeEngines(lambda argv: 10.0)

    def runner(argv, log_path, timeout_s, guard):
        result = engines(argv, log_path, timeout_s, guard)
        if len(engines.calls) == 1:
            change(result)
        return result
    return runner


def five_tokens(result):
    for trial in result["trials"]:
        trial["token_times_ns"] = trial["token_times_ns"][:5]


def one_measured_trial(result):
    result["trials"] = result["trials"][:2]


def no_warm_up(result):
    result["trials"][0]["warmup"] = False


def another_prompt(result):
    result["prompt_tokens"] = 64


@pytest.mark.parametrize("change, message", [
    (five_tokens, "trial 0 generated 5 tokens, not the plan's 128"),
    (one_measured_trial, "the engine ran 1 warm-up and 1 measured trials, not the plan's 1 and then 3"),
    (no_warm_up, "the engine ran 0 warm-up and 4 measured trials, not the plan's 1 and then 3"),
    (another_prompt, "the engine reports prompt_tokens 64, not the plan's 512"),
])
def test_a_run_that_is_not_the_plans_is_an_error_and_is_not_scored(tmp_path, change, message):
    """An engine that returns fewer tokens or trials than the plan asked for (or says it ran another prompt length)
    measured another operating point: the run's samples are kept, it gives no statistic, and it is a lost run."""
    run, _ = run_bench(tmp_path, [mlx_arm(tmp_path), ne_arm(tmp_path)], short_output(change))
    recs, results = results_of(run)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [(e["plan_index"], e["error"], e["message"]) for e in errors] == [
        (0, "runtime_error", "the run's statistics: " + message)]
    assert any(r["kind"] == "sample" and r["plan_index"] == 0 for r in recs)       # every sample is kept
    assert results[("mlx/gpu", "decode_tok_s")]["n_runs"] == 2
    c = results[("soliton/coreml/ne", "decode_tok_s")]["comparison"]
    assert c["lost_runs"] == {"baseline": 1, "candidate": 0} and c["verdict"] == "inconclusive"


def test_a_result_on_two_runs_has_no_interval(tmp_path):
    arms = [mlx_arm(tmp_path), ne_arm(tmp_path)]
    run, written = run_bench(tmp_path, arms, FakeEngines(lambda argv: 10.0), runs=2)
    _, results = results_of(run)
    assert results and not any("ci" in r for r in results.values())
    assert "(no interval on fewer than 3 runs, 2 runs)" in bench.summary(arms, written)
    run, written = run_bench(tmp_path / "three", arms, FakeEngines(lambda argv: 10.0), runs=3)
    decode = results_of(run)[1][("mlx/gpu", "decode_tok_s")]
    assert decode["ci"]["method"] == "student_t" and decode["ci"]["low"] <= decode["mean"] <= decode["ci"]["high"]
    assert "(95% CI " in bench.summary(arms, written)
