"""soliton_harness.energy: powermetrics samples read, aligned and integrated over each trial's decode window, and an
energy run end to end with a stand-in for powermetrics (no root here)."""
import datetime
import json
import plistlib
import stat
import sys
import time

import pytest
from test_bench import ENV, FINGERPRINT, MS, FakeEngines, Readings, driver, ne_arm  # noqa: F401

from soliton_harness import bench, energy, store

S = 10**9
# `driver`, imported above, is test_bench's fixture for every test: a bench names its driver, and these runs never
# start one, so none has to be built


def plist(elapsed_ns, end_ns=None, **powers):
    sample = {"elapsed_ns": elapsed_ns, "processor": {f"{c}_power": p for c, p in powers.items()}}
    if end_ns is not None:
        sample["timestamp"] = datetime.datetime.fromtimestamp(end_ns / 1e9, datetime.UTC).replace(microsecond=0)
    return plistlib.dumps(sample)


def test_samples_follow_one_another_from_the_capture_start(tmp_path):
    path = tmp_path / "p.plist"
    path.write_bytes(b"\x00".join([plist(S // 2, cpu=100.0, gpu=10.0, ane=0.0),
                                   plist(S // 2, cpu=300.0, gpu=10.0, ane=50.0), b"<?xml trunc"]))
    samples = energy.read_samples(path, launch_wall_ns=1000 * S)
    assert [(s.start_ns, s.end_ns) for s in samples] == [(1000 * S, 1000 * S + S // 2), (1000 * S + S // 2, 1001 * S)]
    assert samples[1].power_mw == {"cpu": 300.0, "gpu": 10.0, "ane": 50.0}


def test_energy_keys_in_millijoules_are_read_as_power():
    sample = {"elapsed_ns": S // 5, "processor": {"cpu_energy": 40.0, "ane_energy": 10.0}, "gpu": {"gpu_power": 7.0}}
    assert energy.component_power(sample, "cpu", 0.2) == pytest.approx(200.0)
    assert energy.component_power(sample, "ane", 0.2) == pytest.approx(50.0)
    assert energy.component_power(sample, "gpu", 0.2) == 7.0


def test_timestamps_move_the_start_later_but_never_before_the_launch(tmp_path):
    path = tmp_path / "p.plist"
    # the first sample ended at 1003 s by its timestamp, though launched at 1000 s: the capture began at 1002.5 s
    path.write_bytes(b"\x00".join([plist(S // 2, 1003 * S, cpu=1.0), plist(S // 2, 1003 * S + S // 2, cpu=1.0)]))
    assert energy.read_samples(path, 1000 * S)[0].start_ns == 1002 * S + S // 2
    assert energy.read_samples(path, 1004 * S)[0].start_ns == 1004 * S


def test_a_trials_energy_is_its_power_above_idle_over_its_decode_window():
    """Idle 100 mW CPU and 20 mW ANE for 2 s, then 2,100 mW CPU and 1,020 mW ANE: a decode window of 1 s with 10
    tokens costs (2000 + 1000) mJ, 300 mJ per token."""
    samples = [energy.PowerSample(i * S // 4, (i + 1) * S // 4,
                                  {"cpu": 100.0 if i < 8 else 2100.0, "gpu": 0.0, "ane": 20.0 if i < 8 else 1020.0})
               for i in range(20)]
    idle, n = energy.idle_power(samples, until_ns=2 * S, after_ns=0)
    assert idle == {"cpu": 100.0, "gpu": 0.0, "ane": 20.0} and n == 8
    times = [int(0.5 * S) + t * S // 10 for t in range(11)]  # first token at 2.5 s, last at 3.5 s
    out = energy.trial_energy(samples, idle, wall_start_ns=2 * S, token_times_ns=times)
    assert out["tokens"] == 10 and out["window_ns"] == S and out["power_samples"] == 4
    assert out["cpu_mj"] == pytest.approx(2000.0) and out["ane_mj"] == pytest.approx(1000.0)
    assert out["per_token_mj"] == pytest.approx(300.0)
    assert energy.trial_energy(samples, idle, 2 * S, [S]) is None


def test_a_window_the_capture_does_not_cover_is_refused():
    samples = [energy.PowerSample(0, S, {"cpu": 1.0, "gpu": 0.0, "ane": 0.0})]
    with pytest.raises(energy.EnergyError, match="covers"):
        energy.window_energy(samples, S // 2, 3 * S, {"cpu": 0.0, "gpu": 0.0, "ane": 0.0})
    with pytest.raises(energy.EnergyError, match="idle"):
        energy.idle_power(samples, until_ns=S // 2, after_ns=0)


FAKE = """#!{python}
# A stand-in for powermetrics: a sample every -i ms to -o, its CPU power read from {control} (100 mW without it)
import datetime, os, plistlib, signal, sys, time
args = sys.argv[1:]
out, interval = args[args.index("-o") + 1], int(args[args.index("-i") + 1])
running = [True]
signal.signal(signal.SIGINT, lambda *_: running.__setitem__(0, False))
with open(out, "wb") as f:
    last = time.time_ns()
    while running[0]:
        time.sleep(interval / 1000)
        now = time.time_ns()
        power = float(open("{control}").read()) if os.path.exists("{control}") else 100.0
        f.write(plistlib.dumps({{"elapsed_ns": now - last, "timestamp": datetime.datetime.now(datetime.UTC),
                                 "processor": {{"cpu_power": power, "gpu_power": 0.0, "ane_power": power / 2}}}}))
        f.write(b"\\x00")
        f.flush()
        last = now
"""


def test_an_energy_run_end_to_end_with_a_stand_in_for_powermetrics(tmp_path, monkeypatch):
    """Energy runs beside the speed runs: their samples carry the energy above idle, and only they give
    energy_per_token_mj. The stand-in reports 100 mW (CPU) and 50 mW (ANE) idle, and 1,100 and 550 mW for the 1.4 s
    the fake engine runs; its four trials' decode windows lie well inside that span."""
    control = tmp_path / "power"
    fake = tmp_path / "powermetrics"
    fake.write_text(FAKE.format(python=sys.executable, control=control))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("SOLITON_POWERMETRICS", str(fake))
    engines = FakeEngines(lambda argv: 10.0, noise=0, ttft_ms=20)

    def runner(argv, log_path, timeout_s, guard):
        control.write_text("1100")
        start = time.time_ns()
        result = engines(argv, log_path, timeout_s, guard)
        time.sleep(1.4)
        control.unlink()
        for i, trial in enumerate(result["trials"]):  # windows of 0.2 s from 0.2 s in, 0.25 s apart
            trial["wall_start_ns"] = start + int(0.2e9) + i * int(0.25e9) - int(0.01e9)
            n = len(trial["token_times_ns"])
            trial["token_times_ns"] = [int(0.01e9) + t * int(0.2e9) // (n - 1) for t in range(n)]
        return result

    run, results = bench.benchmark([ne_arm(tmp_path)], ["W1-short"], runs=1, root=tmp_path / "results",
                                   log=lambda line: None, runner=runner, fingerprint=FINGERPRINT,
                                   environment=lambda: dict(ENV), guard=bench.MemoryGuard(Readings()),
                                   energy_runs=True, idle_s=4.0, interval_ms=50, sleep=time.sleep)
    recs = store.Store(tmp_path / "results").read_run(run.run_id)
    assert [e.get("energy", False) for e in recs[1]["entries"]] == [False, True]
    samples = [r for r in recs if r["kind"] == "sample"]
    assert not any("energy" in s for s in samples if s["plan_index"] == 0)
    with_energy = [s for s in samples if s["plan_index"] == 1]
    assert len(with_energy) == 4 and all("energy" in s for s in with_energy)
    for s in with_energy:
        e = s["energy"]
        assert e["idle_cpu_mw"] == pytest.approx(100.0, rel=0.05) and e["idle_ane_mw"] == pytest.approx(50.0, rel=0.05)
        assert e["cpu_mj"] == pytest.approx(1000.0 * e["window_ns"] / 1e9, rel=0.2)
        assert e["per_token_mj"] == pytest.approx(1500.0 * e["window_ns"] / 1e9 / e["tokens"], rel=0.2)
    metrics = {(r["metric"], r["n_runs"]) for r in results}
    assert ("energy_per_token_mj", 1) in metrics and ("decode_tok_s", 1) in metrics
    assert (run.path / "energy" / "001.plist").stat().st_size > 0
    assert json.loads((run.path / "engine" / "001.json").read_text())["trials"]


STUBBORN = """#!{python}
import signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(600)
"""


def test_stopping_a_capture_never_raises_even_when_powermetrics_ignores_signals(tmp_path):
    fake = tmp_path / "powermetrics"
    fake.write_text(STUBBORN.format(python=sys.executable))
    fake.chmod(0o755)
    capture = energy.Capture([str(fake)], tmp_path / "p.plist", interval_ms=50, stop_timeout_s=0.5).start()
    time.sleep(0.3)
    proc = capture.proc
    capture.stop(settle_s=0)  # SIGINT and SIGTERM are ignored; SIGKILL ends it
    assert proc.poll() is not None and capture.stuck is False and capture.proc is None


def test_an_energy_run_whose_capture_cannot_be_read_keeps_its_samples(tmp_path, monkeypatch):
    silent = tmp_path / "powermetrics"
    silent.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(600)\n")  # writes no sample
    silent.chmod(0o755)
    run, results = bench.benchmark([ne_arm(tmp_path)], ["W1-short"], runs=1, root=tmp_path / "results",
                                   log=lambda line: None, runner=FakeEngines(lambda argv: 10.0),
                                   fingerprint=FINGERPRINT, environment=lambda: dict(ENV),
                                   guard=bench.MemoryGuard(Readings()), energy_runs=True,
                                   energy_prefix=[str(silent)], idle_s=0, interval_ms=50, sleep=lambda s: None)
    recs = store.Store(tmp_path / "results").read_run(run.run_id)
    errors = [r for r in recs if r["kind"] == "error"]
    assert [(e["plan_index"], e["message"][:23]) for e in errors] == [(1, "energy: no powermetrics")]
    energy_samples = [r for r in recs if r["kind"] == "sample" and r["plan_index"] == 1]
    assert len(energy_samples) == 4 and not any("energy" in s for s in energy_samples)
    assert {s["run_kind"] for s in energy_samples} == {"diagnostic"}
    assert "energy_per_token_mj" not in {r["metric"] for r in results}



def test_a_capture_counts_as_running_only_while_its_own_process_runs(tmp_path):
    import subprocess

    script = tmp_path / "pm"
    script.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    script.chmod(0o755)
    mine, other = tmp_path / "mine.plist", tmp_path / "other.plist"
    proc = subprocess.Popen([str(script), "-i", "200", "-f", "plist", "-o", str(other)])
    try:
        time.sleep(0.5)
        assert energy.capture_running(other) and not energy.capture_running(mine)
    finally:
        proc.kill()
        proc.wait()
    assert not energy.capture_running(other)



@pytest.mark.parametrize("name", ["results (old)", "c++ results", "a.b[1]"])
def test_a_capture_path_with_regex_characters_is_matched_as_it_is(tmp_path, name):
    import subprocess

    folder = tmp_path / name
    folder.mkdir()
    script = tmp_path / "pm"
    script.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    script.chmod(0o755)
    path = folder / "000.plist"
    proc = subprocess.Popen([str(script), "-o", str(path)])
    try:
        time.sleep(0.5)
        assert energy.capture_running(path)
        assert not energy.capture_running(folder / "001.plist")
    finally:
        proc.kill()
        proc.wait()
    assert not energy.capture_running(path)



def test_a_pgrep_that_fails_counts_as_the_capture_running(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(energy.subprocess, "run",
                        lambda *a, **kw: subprocess.CompletedProcess(a[0], 2, b"", b"pgrep: bad pattern"))
    assert energy.capture_running(tmp_path / "x.plist")
