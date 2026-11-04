"""`soliton bench`: arms (an engine on a model) measured run by run, interleaved, one process per run, every sample
recorded, and each candidate judged against the baseline.

    soliton bench <bundle> --workload W1 [--engine soliton/coreml/ne] [--baseline mlx/gpu] [--runs N] [--energy]
    soliton bench --checkpoint <repo|dir> [--baseline mlx/gpu] ...      M0's form: mlx/gpu on a checkpoint
    soliton bench --matrix harness/matrices/<name>.yaml

The run plan, with its arms and each declared success bar, is written before anything is measured. Each plan entry
is one run: its own engine process with one model loaded, its trials on a prompt the harness drew for that round,
the same ids for every arm. The arms take turns in each round (baseline, candidate, baseline, candidate, ...), so
drift falls on both. Every trial, warm-ups included, becomes a `sample` record; a run's statistic is the mean over
its measured trials; each arm, workload, operating point and metric gets one `result` over the runs, and a
candidate's results carry the verdict against the baseline (stats.compare) and, where one was declared, whether
the success bar was met. A `mlx/gpu` arm on a bundle runs the checkpoint the bundle was converted from.

Nothing is attached to a scored run: the harness waits on the engine process and, every few seconds, reads the
machine's memory (EXP-0036's guard: critical pressure at three readings in a row, swap growth over 6 GB, wired
memory over 22.5 GB stop the bench) by spawning `sysctl` and `vm_stat` from this process, never the engine's. With
`--energy`, each round also runs every arm once more with `powermetrics` beside it (root); those runs give the
energy per token and nothing else. Each run's raw output and log are kept in the run's engine/ folder, its prompt in
prompts/ and its power samples in energy/.
"""
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import pathlib
import platform
import statistics
import subprocess
import sys
import time

from . import checkpoints, energy, hardware, matrix, stats, store, workloads
from .engines import BUNDLE_ENGINES, CHECKPOINT_ENGINES, RESULT_PREFIX, soliton_coreml

ENGINES = CHECKPOINT_ENGINES + BUNDLE_ENGINES
TIMEOUT_S = 3600
GUARD_INTERVAL_S = 2.0
THERMAL_ORDER = ("nominal", "fair", "serious", "critical")
THERMAL_WAIT_S = 900
ENERGY_IDLE_S = 30.0
CRITICAL, CRITICAL_STREAK = 4, 3
SWAP_GROWTH_LIMIT = 6e9
WIRED_LIMIT = 22.5e9


class EngineError(RuntimeError):
    """An engine process that ended without a result."""


class GuardStop(RuntimeError):
    """The memory guard stopped an engine process."""


class BenchError(ValueError):
    """A bench that cannot be planned as asked."""


@dataclasses.dataclass(frozen=True)
class Arm:
    label: str
    engine: str
    model: str               # the model as the plan names it
    path: pathlib.Path       # the bundle or checkpoint directory
    model_hash: str | None
    role: str                # "baseline" or "candidate"
    vocab: int
    bundle: soliton_coreml.BundleInfo | None = None
    options: tuple = ()      # (name, value) pairs: kv_buffers, capacity

    def record(self):
        arm = {"label": self.label, "engine": self.engine, "model": self.model, "model_hash": self.model_hash,
               "role": self.role}
        if self.options:
            arm["options"] = dict(self.options)
        return arm


# --------------------------------------------------------------------------------------------------------- arms


def checkpoint_arm(checkpoint, revision, label, role, resolve=checkpoints.resolve):
    path = pathlib.Path(resolve(checkpoint, revision))
    return Arm(label, "mlx/gpu", checkpoint, path, checkpoints.content_hash(path), role,
               int(checkpoints.vocab_size(path)))


def bundle_arm(engine, info, model, label, role, kv_buffers="surface", capacity=None):
    options = [("kv_buffers", kv_buffers)] + ([("capacity", capacity)] if capacity is not None else [])
    return Arm(label, engine, model, info.path, info.content_hash, role, info.vocab, info, tuple(options))


def labels(baseline, candidate):
    """Arm labels: each engine's id, the second arm of one engine (an A/A comparison) marked #2."""
    return (baseline, candidate + "#2") if baseline == candidate else (baseline, candidate)


def arms_for_bundle(bundle, engine="soliton/coreml/ne", baseline=None, checkpoint=None, revision=None,
                    kv_buffers="surface", capacity=None, resolve=checkpoints.resolve):
    """The arms of a bench on one bundle: `engine` on it, and the baseline (another engine on the same bundle, or
    `mlx/gpu` on `checkpoint`, by default the checkpoint the bundle was converted from)."""
    if engine not in BUNDLE_ENGINES:
        raise BenchError(f"{engine} does not run bundles (bundle engines: {', '.join(BUNDLE_ENGINES)})")
    try:
        info = soliton_coreml.describe(bundle)
    except soliton_coreml.BundleRefused as exc:
        raise BenchError(str(exc)) from None
    if baseline is None:
        return [bundle_arm(engine, info, str(bundle), engine, "candidate", kv_buffers, capacity)]
    base_label, cand_label = labels(baseline, engine)
    candidate = bundle_arm(engine, info, str(bundle), cand_label, "candidate", kv_buffers, capacity)
    if baseline in BUNDLE_ENGINES:
        return [bundle_arm(baseline, info, str(bundle), base_label, "baseline", kv_buffers, capacity), candidate]
    source = checkpoint or info.source
    if source is None:
        raise BenchError(f"{bundle} names no source checkpoint; give --checkpoint for the {baseline} baseline")
    base = checkpoint_arm(source, revision if checkpoint else (revision or info.revision), base_label, "baseline",
                          resolve)
    if base.vocab != info.vocab:
        raise BenchError(f"the checkpoint's vocabulary ({base.vocab}) is not the bundle's ({info.vocab})")
    return [base, candidate]


def arms_for_checkpoint(checkpoint, revision=None, baseline=None, resolve=checkpoints.resolve):
    """M0's form: mlx/gpu on a checkpoint, alone or against itself (`baseline` mlx/gpu, an A/A comparison)."""
    if baseline not in (None, "mlx/gpu"):
        raise BenchError(f"a checkpoint runs on mlx/gpu only, so it has no {baseline} baseline")
    if baseline is None:
        return [checkpoint_arm(checkpoint, revision, "mlx/gpu", "candidate", resolve)]
    base_label, cand_label = labels("mlx/gpu", "mlx/gpu")
    base = checkpoint_arm(checkpoint, revision, base_label, "baseline", resolve)
    return [base, dataclasses.replace(base, label=cand_label, role="candidate")]


# --------------------------------------------------------------------------------------------------------- plan


def plan(arms, workload_list, runs, seed, *, run_kind="scored", energy_runs=False, cooldown_s=0.0, success_bars=(),
         source=None, interleave=True):
    """The run plan: per workload and operating point, `runs` rounds of one run of each arm in turn (the baseline
    first) and, with `energy_runs`, one energy run of each; without `interleave`, every run of an arm before the next
    arm's. Round r draws its prompt with seed + r."""
    entries = []
    kinds = (False, True) if energy_runs else (False,)
    for workload in workload_list:
        for prompt_tokens, generate in workload.points:
            order = ([(r, e, arm) for r in range(runs) for e in kinds for arm in arms] if interleave else
                     [(r, e, arm) for arm in arms for e in kinds for r in range(runs)])
            for r, energy_run, arm in order:
                entry = {"index": len(entries), "engine": arm.engine, "model": arm.model, "workload": workload.name,
                         "operating_point": {"prompt_tokens": prompt_tokens, "generate_tokens": generate},
                         "run_kind": run_kind, "arm": arm.label, "seed": seed + r}
                if energy_run:
                    entry["energy"] = True
                entries.append(entry)
    bars = [{"workload": w, "metric": m, "minimum_ratio": r} for w, m, r in success_bars]
    identity = {"arms": [a.record() for a in arms], "workloads": [w.name for w in workload_list], "runs": runs,
                "seed": seed, "run_kind": run_kind, "energy": energy_runs, "success_bars": bars,
                "cooldown_s": cooldown_s, "interleave": interleave, "source": source}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"kind": "plan", "matrix_sha256": "sha256:" + digest, "arms": [a.record() for a in arms],
            "entries": entries, "success_bars": bars, "interleave": interleave and len(arms) > 1,
            "cooldown_s": cooldown_s}


def metric_list(energy_runs):
    return workloads.METRICS + workloads.RUN_METRICS + (workloads.ENERGY_METRICS if energy_runs else [])


def hello(arms, fingerprint, run_kind, energy_runs):
    version = importlib.metadata.version
    subject = next((a for a in arms if a.role == "candidate"), arms[0])
    bundle = next((a.bundle for a in [subject, *arms] if a.bundle is not None), None)
    toolchain = {"soliton": version("soliton-harness"), "python": platform.python_version()}
    for name, dist in (("mlx", "mlx"), ("mlx_lm", "mlx-lm"), ("coremltools", "coremltools")):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            toolchain[name] = version(dist)
    if bundle is not None:
        toolchain["runtime_abi"] = str(soliton_coreml.ABI_VERSION)
    placement = subject.bundle.placement if subject.engine == "soliton/coreml/ne" and subject.bundle else None
    return {"kind": "hello", "format": "soliton-record", "format_version": 1, "harness": version("soliton-harness"),
            "run_kind": run_kind, "engine": subject.engine, "bundle_hash": bundle.content_hash if bundle else None,
            "metrics": [{"name": n, "unit": u, "direction": d} for n, u, d in metric_list(energy_runs)],
            "fingerprint": fingerprint, "toolchain": toolchain, "placement_summary": placement}


# ---------------------------------------------------------------------------------------------- running a run


class MemoryGuard:
    """EXP-0036's memory checks, read from this process while an engine process runs: critical pressure at
    CRITICAL_STREAK readings in a row, swap growth over SWAP_GROWTH_LIMIT since the bench began, or wired memory over
    WIRED_LIMIT stops the bench. It also keeps each run's peak wired memory."""

    def __init__(self, readings=hardware):
        self.readings = readings
        self.swap0 = readings.swap_used_bytes()
        self.streak, self.run_peak, self.failures = 0, 0, 0

    def baseline(self):
        """Wired memory before a run starts; the run's peak starts from it."""
        wired = self.readings.wired_bytes()
        self.run_peak = wired
        return wired

    def check(self):
        """None, or why the bench must stop. A reading that fails is skipped; three failures in a row stop the bench,
        since the guard is then blind."""
        try:
            level, swap, wired = (self.readings.memory_pressure(), self.readings.swap_used_bytes(),
                                  self.readings.wired_bytes())
        except hardware.HardwareError as exc:
            self.failures += 1
            return f"the memory guard cannot read the machine's memory: {exc}" if self.failures >= 3 else None
        self.failures = 0
        self.run_peak = max(self.run_peak, wired)
        self.streak = self.streak + 1 if level >= CRITICAL else 0
        if self.streak >= CRITICAL_STREAK:
            return f"memory pressure critical at {self.streak} readings in a row"
        if swap - self.swap0 > SWAP_GROWTH_LIMIT:
            return f"swap grew by {(swap - self.swap0) / 1e9:.1f} GB since the bench began"
        if wired > WIRED_LIMIT:
            return f"wired memory reached {wired / 1e9:.2f} GB"
        return None


def stop_process(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_engine(argv, log_path, timeout_s=TIMEOUT_S, guard=None):
    """Run one engine process, its standard output and error into `log_path`; returns its result (the last line
    after RESULT_PREFIX). The process is spawned by posix_spawn (an absolute path, close_fds=False)."""
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, close_fds=False)
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                try:
                    proc.wait(timeout=GUARD_INTERVAL_S)
                    break
                except subprocess.TimeoutExpired:
                    pass
                reason = guard.check() if guard is not None else None
                if reason is not None:
                    stop_process(proc)
                    raise GuardStop(reason)
                if time.monotonic() > deadline:
                    stop_process(proc)
                    raise subprocess.TimeoutExpired(argv, timeout_s)
        except BaseException:
            stop_process(proc)
            raise
    text = pathlib.Path(log_path).read_text(encoding="utf-8", errors="replace")
    for line in reversed(text.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    raise EngineError(f"the engine exited with status {proc.returncode} and no result: {text.strip()[-400:]}")


def engine_command(arm, point, workload, prompt_file):
    """The argv of one run of `arm` at operating point `point` = (prompt tokens, generated tokens)."""
    if arm.engine == "mlx/gpu":
        return [sys.executable, "-m", "soliton_harness.engines.mlx_gpu", "--checkpoint", str(arm.path.absolute()),
                "--prompt-file", str(pathlib.Path(prompt_file).absolute()), "--generate", str(point[1]),
                "--trials", str(workload.trials), "--warmup", str(workload.warmup)]
    options = dict(arm.options)
    return soliton_coreml.command(arm.engine, arm.bundle, point, workload, prompt_file,
                                  kv_buffers=options.get("kv_buffers", "surface"), capacity=options.get("capacity"))


def thermal_rank(state):
    return THERMAL_ORDER.index(state) if state in THERMAL_ORDER else len(THERMAL_ORDER)


def wait_for_thermal(gate, environment, log, sleep, max_wait_s=THERMAL_WAIT_S, step_s=15):
    """Wait until the thermal state is at or below `gate` (at most `max_wait_s`); returns the state."""
    state, waited = environment()["thermal_state"], 0
    while gate is not None and thermal_rank(state) > thermal_rank(gate) and waited < max_wait_s:
        if waited == 0:
            log(f"    thermal state {state}, above {gate}: waiting")
        sleep(step_s)
        waited += step_s
        state = environment()["thermal_state"]
    return state


@dataclasses.dataclass
class Context:
    """What a bench's runs share: where records go and how processes run (tests replace the runner and readings)."""
    run: store.Run
    log: object
    runner: object
    guard: MemoryGuard | None
    energy_prefix: list | None
    sleep: object
    timeout_s: float
    idle_s: float
    interval_ms: int


def measured_run(ctx, entry, arm, workload, point, prompt_file):
    """Run one plan entry; returns (result, wired growth in bytes or None, energy fields per trial or None)."""
    argv = engine_command(arm, point, workload, prompt_file)
    log_path = ctx.run.path / "engine" / f"{entry['index']:03d}.log"
    wired_before = ctx.guard.baseline() if ctx.guard is not None else None
    capture = None
    if entry.get("energy"):
        capture = energy.Capture(ctx.energy_prefix, ctx.run.path / "energy" / f"{entry['index']:03d}.plist",
                                 ctx.interval_ms).start()
        ctx.sleep(ctx.idle_s)
    started_ns = time.time_ns()
    try:
        result = ctx.runner(argv, log_path, ctx.timeout_s, ctx.guard)
    finally:
        if capture is not None:
            capture.stop()
    wired = None
    if wired_before is not None:
        readings = [ctx.guard.run_peak]
        own = result.get("wired_bytes")
        if own:
            readings += [own["after_load"], *own["trial_ends"]]
        wired = max(0, max(readings) - wired_before)
    trial_energy = None
    if capture is not None:
        samples = energy.read_samples(capture.path, capture.launch_wall_ns)
        # the idle lead without its first and last second: powermetrics' start-up, and the samples' placement, which
        # is only as good as that start-up's length
        idle, _ = energy.idle_power(samples, until_ns=started_ns - int(1e9), after_ns=capture.launch_wall_ns + int(1e9))
        trial_energy = [energy.trial_energy(samples, idle, t["wall_start_ns"], t["token_times_ns"])
                        for t in result["trials"]]
    return result, wired, trial_energy


def write_samples(run, entry, arm, result, wired, trial_energy, thermal):
    for trial, measured in enumerate(result["trials"]):
        own_thermal = measured.get("thermal")
        if not (own_thermal and all(own_thermal.get(k) in THERMAL_ORDER for k in ("start", "end"))):
            own_thermal = thermal
        sample = {"kind": "sample", "plan_index": entry["index"], "engine": arm.engine, "workload": entry["workload"],
                  "operating_point": entry["operating_point"], "trial": trial, "warmup": measured["warmup"],
                  "run_kind": entry["run_kind"], "token_times_ns": measured["token_times_ns"], "function_timings": [],
                  "thermal": {"start": own_thermal["start"], "end": own_thermal["end"]}, "arm": arm.label}
        for key in ("prefill_end_ns", "wall_start_ns", "runtime"):
            if key in measured:
                sample[key] = measured[key]
        if result.get("phys_footprint_peak_bytes"):
            sample["peak_footprint_bytes"] = result["phys_footprint_peak_bytes"]
        if wired is not None:
            sample["wired_growth_bytes"] = wired
        if trial_energy is not None and trial_energy[trial] is not None:
            sample["energy"] = trial_energy[trial]
        if trial == 0:
            sample["load_ns"] = result["load_ns"]
        run.write(sample)


def run_statistics(entry, result, wired, trial_energy):
    """A run's statistic per metric: the mean over its measured trials, and its load and memory; an energy run's
    only statistic is its energy per token."""
    prompt_tokens = entry["operating_point"]["prompt_tokens"]
    measured = [i for i, t in enumerate(result["trials"]) if not t["warmup"]]
    if not measured:
        raise EngineError("the run has no measured trial")
    if entry.get("energy"):
        values = [trial_energy[i]["per_token_mj"] for i in measured if trial_energy and trial_energy[i] is not None]
        return {"energy_per_token_mj": statistics.fmean(values)} if values else {}
    per_trial = [workloads.trial_metrics(result["trials"][i]["token_times_ns"], prompt_tokens) for i in measured]
    out = {m: statistics.fmean(t[m] for t in per_trial) for m in per_trial[0] if all(m in t for t in per_trial)}
    out["load_ms"] = result["load_ns"] / 1e6
    if result.get("phys_footprint_peak_bytes"):
        out["peak_footprint_gb"] = result["phys_footprint_peak_bytes"] / 1e9
    if wired:
        out["wired_growth_gb"] = wired / 1e9
    return out


def write_results(run, arms, cells, bars, metrics):
    """One result per arm, workload, operating point and metric; a candidate's carries the baseline comparison."""
    baseline = next((a for a in arms if a.role == "baseline"), None)
    written = []
    for (label, workload, point), runs in cells.items():
        arm = next(a for a in arms if a.label == label)
        for metric, unit, direction in metrics:
            values = [r[metric] for r in runs if metric in r]
            if not values or any(v <= 0 for v in values):
                continue
            record = {"kind": "result", "engine": arm.engine, "workload": workload,
                      "operating_point": {"prompt_tokens": point[0], "generate_tokens": point[1]}, "metric": metric,
                      "unit": unit, **stats.summarize(values), "arm": arm.label}
            base_runs = cells.get((baseline.label, workload, point), []) if baseline and arm is not baseline else []
            base_values = [r[metric] for r in base_runs if metric in r]
            if base_values and all(v > 0 for v in base_values):
                c = stats.compare(base_values, values, direction=direction,
                                  relative_noise_floor=workloads.NOISE_FLOORS[metric])
                comparison = {"baseline": baseline.engine, "baseline_arm": baseline.label, "ratio": c.ratio,
                              "verdict": c.verdict}
                if math.isfinite(c.noise):
                    comparison["noise"] = c.noise
                if math.isfinite(c.p_value):
                    comparison["p_value"] = min(max(c.p_value, 0.0), 1.0)
                if (workload, metric) in bars:
                    gain = c.ratio if direction == "maximize" else 1.0 / c.ratio
                    comparison["success_bar"] = {"minimum_ratio": bars[(workload, metric)],
                                                 "met": gain >= bars[(workload, metric)]}
                record["comparison"] = comparison
            written.append(run.write(record))
    return written


def benchmark(arms, workload_names, *, runs=None, seed=0, root="harness/results", log=print, runner=run_engine,
              fingerprint=None, environment=hardware.driver_environment, guard=None, energy_runs=False,
              energy_prefix=None, cooldown_s=0.0, thermal_gate=None, success_bars=(), run_kind="scored",
              timeout_s=TIMEOUT_S, idle_s=ENERGY_IDLE_S, interval_ms=200, sleep=time.sleep, source=None,
              interleave=True):
    """Plan and run a bench over `arms`; returns (the run, the result records written).

    `energy_runs` asks for energy runs; without a way to run powermetrics as root (`energy_prefix`, by default
    energy.command_prefix()) the plan has none and an error record says why."""
    workload_list = [workloads.WORKLOADS[name] for name in workload_names]
    runs = runs or max(w.runs for w in workload_list)
    if runs < 1:
        raise BenchError("a bench needs at least one run per arm")
    unavailable = None
    if energy_runs:
        energy_prefix = energy_prefix if energy_prefix is not None else energy.command_prefix()
        if energy_prefix is None:
            energy_runs, unavailable = False, energy.UNAVAILABLE
    for workload in workload_list:
        for prompt_tokens, generate in workload.points:
            for arm in arms:
                if arm.bundle is not None:
                    try:
                        soliton_coreml.capacity_for(arm.bundle, prompt_tokens + generate - 1,
                                                    dict(arm.options).get("capacity"))
                    except soliton_coreml.BundleRefused as exc:
                        raise BenchError(f"{workload.name} on {arm.model}: {exc}") from None
    driver_build = environment().get("driver_build")
    if run_kind == "scored" and driver_build != "release" and any(a.engine in BUNDLE_ENGINES for a in arms):
        raise BenchError("a scored run of a bundle needs the release driver (`swift build -c release --package-path "
                         "harness/driver`, or $SOLITON_DRIVER): a debug build's host work is slower. --diagnostic runs "
                         f"it anyway, every result labeled diagnostic (this driver: {driver_build or 'unknown'} build)")
    run_plan = plan(arms, workload_list, runs, seed, run_kind=run_kind, energy_runs=energy_runs,
                    cooldown_s=cooldown_s, success_bars=success_bars, source=source, interleave=interleave)
    run = store.Store(root).create_run(hello(arms, fingerprint or hardware.fingerprint(), run_kind, energy_runs),
                                       run_plan)
    for folder in ("engine", "prompts") + (("energy",) if energy_runs else ()):
        (run.path / folder).mkdir()
    ctx = Context(run, log, runner, guard, energy_prefix, sleep, timeout_s, idle_s, interval_ms)
    by_label = {a.label: a for a in arms}
    vocab = min(a.vocab for a in arms)
    bars = {(w, m): r for w, m, r in success_bars}
    cells, completed = {}, 0
    with run:
        if unavailable:
            run.write({"kind": "error", "error": "requirement_not_met", "message": unavailable})
            log(f"  {unavailable}")
        try:
            for entry in run_plan["entries"]:
                arm, workload = by_label[entry["arm"]], workloads.WORKLOADS[entry["workload"]]
                op = entry["operating_point"]
                point = (op["prompt_tokens"], op["generate_tokens"])
                prompt_file = run.path / "prompts" / f"{entry['seed']}-{point[0]}.json"
                if not prompt_file.exists():
                    prompt_file.write_text(json.dumps(workloads.prompt_tokens(entry["seed"], point[0], vocab)) + "\n")
                if completed and cooldown_s:
                    sleep(cooldown_s)
                before = wait_for_thermal(thermal_gate, environment, log, sleep)
                log(f"  run {entry['index']}: {arm.label}{' (energy)' if entry.get('energy') else ''}, "
                    f"{entry['workload']} {point[0]}/{point[1]}")
                try:
                    result, wired, trial_energy = measured_run(ctx, entry, arm, workload, point, prompt_file)
                    statistic = run_statistics(entry, result, wired, trial_energy)
                except (EngineError, subprocess.TimeoutExpired, energy.EnergyError, OSError, ValueError,
                        KeyError) as exc:
                    kind = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "runtime_error"
                    run.write({"kind": "error", "plan_index": entry["index"], "error": kind,
                               "message": (str(exc) or type(exc).__name__)[:500]})
                    log(f"    {kind}: {str(exc)[:200]}")
                    completed += 1
                    continue
                thermal = {"start": before, "end": environment()["thermal_state"]}
                (run.path / "engine" / f"{entry['index']:03d}.json").write_text(json.dumps(result) + "\n")
                write_samples(run, entry, arm, result, wired, trial_energy, thermal)
                cells.setdefault((arm.label, entry["workload"], point), []).append(statistic)
                completed += 1
                log("    " + ", ".join(f"{m} {v:.4g}" for m, v in statistic.items()))
        except GuardStop as exc:
            run.write({"kind": "error", "plan_index": entry["index"], "error": "runtime_error",
                       "message": f"memory guard: {exc}"})
            run.write({"kind": "partial", "plan_index": entry["index"], "completed": completed,
                       "message": f"stopped by the memory guard after {completed} of {len(run_plan['entries'])} "
                                  f"runs: {exc}"})
            log(f"  STOPPED by the memory guard: {exc}")
        except KeyboardInterrupt:
            run.write({"kind": "partial", "completed": completed,
                       "message": f"interrupted after {completed} of {len(run_plan['entries'])} runs"})
            raise
        results = write_results(run, arms, cells, bars, metric_list(energy_runs))
    return run, results


# ---------------------------------------------------------------------------------------------------------- CLI


def parse_bar(text):
    """`metric=ratio`, or `workload:metric=ratio`."""
    try:
        target, ratio = text.split("=")
        workload, _, metric = target.rpartition(":")
        ratio = float(ratio)
    except ValueError:
        raise BenchError(f"a success bar is metric=ratio or workload:metric=ratio, not {text}") from None
    if metric not in workloads.DIRECTIONS or not ratio > 0 or (workload and workload not in workloads.WORKLOADS):
        raise BenchError(f"a success bar names a known workload and metric and a positive ratio, not {text}")
    return workload or None, metric, ratio


def add_command(subparsers):
    """Register `soliton bench`."""
    parser = subparsers.add_parser("bench", help="benchmark engines on workloads, interleaved, every sample kept")
    parser.add_argument("bundle", nargs="?", type=pathlib.Path, help="the bundle to run (a .soliton directory)")
    parser.add_argument("--matrix", type=pathlib.Path, help="a benchmark matrix (soliton-matrix v1 YAML)")
    parser.add_argument("--checkpoint", help="a Hugging Face repo or a local checkpoint: M0's form without a bundle, "
                                             "or the mlx/gpu baseline's checkpoint (default: the bundle's source)")
    parser.add_argument("--revision", help="the checkpoint's revision (a Hugging Face commit)")
    parser.add_argument("--engine", choices=ENGINES, help="the engine to judge (default: soliton/coreml/ne on a "
                                                          "bundle, mlx/gpu on a checkpoint)")
    parser.add_argument("--baseline", choices=ENGINES, help="the engine to judge it against; the engine itself makes "
                                                            "an A/A comparison")
    parser.add_argument("--workload", action="append", choices=sorted(workloads.WORKLOADS),
                        help="a workload (repeatable; default W1-short)")
    parser.add_argument("--runs", type=int, help="runs per arm and operating point, one process each (default: the "
                                                 "workload's)")
    parser.add_argument("--bar", action="append", default=[], metavar="[WORKLOAD:]METRIC=RATIO",
                        help="a success bar, declared in the plan before measuring: the candidate's gain over the "
                             "baseline (its ratio, inverted for metrics to minimize) must reach RATIO")
    parser.add_argument("--energy", action="store_true", help="add energy runs with powermetrics (needs root)")
    parser.add_argument("--kv", choices=["surface", "host"], default="surface", help="the bundle engines' KV buffers")
    parser.add_argument("--capacity", type=int, help="the bundle's KV capacity (default: the smallest bucket that "
                                                     "fits)")
    parser.add_argument("--cooldown", type=float, default=0.0, help="seconds between runs")
    parser.add_argument("--thermal-gate", choices=THERMAL_ORDER, help="wait before each run until the thermal state is "
                                                                      "at most this")
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S, help="seconds a run may take")
    parser.add_argument("--seed", type=int, default=0, help="seed of round 0's random prompt (round r uses seed + r)")
    parser.add_argument("--diagnostic", action="store_true", help="label every run diagnostic (allows a debug driver)")
    parser.add_argument("--store", type=pathlib.Path, default=pathlib.Path("harness/results"),
                        help="root of the results store (default: harness/results)")
    parser.set_defaults(handler=run_command)


def bench_inputs(args):
    """The arms, workload names and benchmark() settings the command line asks for."""
    settings = {"runs": args.runs, "energy_runs": args.energy, "cooldown_s": args.cooldown,
                "thermal_gate": args.thermal_gate}
    if args.matrix:
        if args.bundle or args.checkpoint or args.engine or args.baseline or args.workload or args.bar:
            raise BenchError("--matrix takes no bundle, checkpoint, engine, baseline, workload or bar")
        document, digest = matrix.load(args.matrix)
        if len(document["models"]) != 1:
            raise BenchError("this harness runs one model per matrix")
        bundle = matrix.model_path(document["models"][0], args.matrix)
        baseline = matrix.baseline_engine(document)
        candidates = [e for e in document["engines"] if e != baseline]
        if len(candidates) != 1 or candidates[0] not in BUNDLE_ENGINES:
            raise BenchError("a matrix runs one bundle engine, alone or against its baseline")
        arms = arms_for_bundle(bundle, candidates[0], baseline, kv_buffers=args.kv, capacity=args.capacity)
        settings.update(runs=args.runs or document["runs"], energy_runs=document.get("energy", False),
                        cooldown_s=document.get("cooldown_s", 0.0), thermal_gate=document.get("thermal_gate"),
                        interleave=document.get("interleave", True), source=digest,
                        success_bars=[(w, b["metric"], b["minimum_ratio"])
                                      for w, b in document.get("success_bars", {}).items()])
        return arms, document["workloads"], settings, document.get("placement", [])
    names = args.workload or ["W1-short"]
    bars = []
    for text in args.bar:
        workload, metric, ratio = parse_bar(text)
        bars += [(w, metric, ratio) for w in ([workload] if workload else names)]
    if args.bundle and args.engine in CHECKPOINT_ENGINES:
        raise BenchError(f"{args.engine} runs a checkpoint, not a bundle; use --baseline {args.engine}")
    if args.bundle:
        arms = arms_for_bundle(args.bundle, args.engine or "soliton/coreml/ne", args.baseline, args.checkpoint,
                               args.revision, kv_buffers=args.kv, capacity=args.capacity)
    elif args.checkpoint:
        if args.engine not in (None, "mlx/gpu"):
            raise BenchError(f"{args.engine} runs a bundle; give the bundle")
        arms = arms_for_checkpoint(args.checkpoint, args.revision, args.baseline)
    else:
        raise BenchError("give a bundle, --checkpoint or --matrix")
    if bars and len(arms) < 2:
        raise BenchError("a success bar needs a baseline")
    settings["success_bars"] = bars
    return arms, names, settings, []


def run_command(args):
    if args.runs is not None and args.runs < 1:
        print("error: --runs must be at least 1")
        return 2
    try:
        arms, names, settings, placement = bench_inputs(args)
        print("bench " + " vs ".join(f"{a.label} ({a.model})" for a in arms) + f": {', '.join(names)}")
        if placement:
            print(f"placement levels {', '.join(placement)}: collected by `soliton placement` in diagnostic runs, "
                  "not by this bench")
        run, results = benchmark(arms, names, seed=args.seed, root=args.store, guard=MemoryGuard(),
                                 run_kind="diagnostic" if args.diagnostic else "scored", timeout_s=args.timeout,
                                 **settings)
    except (BenchError, matrix.MatrixError, hardware.HardwareError, store.StoreError, OSError) as exc:
        print(f"error: {exc}")
        return 1
    print(summary(arms, results))
    print(f"records: {run.path / 'records.jsonl'}")
    return 0


def summary(arms, results):
    """The headline lines: decode, TTFT, memory and energy per arm, the verdict against the baseline, placement."""
    lines = []
    shown = ("decode_tok_s", "ttft_ms", "peak_footprint_gb", "wired_growth_gb", "energy_per_token_mj")
    for r in results:
        if r["metric"] not in shown:
            continue
        op = r["operating_point"]
        line = (f"{r['arm']} {r['workload']} {op['prompt_tokens']}/{op['generate_tokens']}: {r['metric']} "
                f"{r['mean']:.4g} {r['unit']} (95% CI {r['ci']['low']:.4g}–{r['ci']['high']:.4g}, {r['n_runs']} runs)")
        c = r.get("comparison")
        if c:
            line += f"; vs {c['baseline_arm']}: ratio {c['ratio']:.3f}, {c['verdict']}"
            if "success_bar" in c:
                line += f", bar {c['success_bar']['minimum_ratio']} {'met' if c['success_bar']['met'] else 'missed'}"
        lines.append(line)
    for arm in arms:
        if arm.bundle is not None and arm.engine == "soliton/coreml/ne":
            p = arm.bundle.placement
            lines.append(f"placement of {arm.label}: {p['verdict']} ({', '.join(p['levels'])}); "
                         "not a Neural Engine result until ne_verified")
    return "\n".join(lines)
