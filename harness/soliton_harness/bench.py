"""`soliton bench`: arms (an engine on a model) measured run by run, interleaved, one process per run, every sample
recorded, and each candidate judged against the baseline.

    soliton bench <bundle> --workload W1 [--engine soliton/coreml/ne] [--baseline mlx/gpu] [--runs N] [--energy]
    soliton bench --checkpoint <repo|dir> [--baseline mlx/gpu] ...      M0's form: mlx/gpu on a checkpoint
    soliton bench --matrix harness/matrices/<name>.yaml

The run plan, with its arms and each declared success bar, is written before anything is measured. Each plan entry
is one run: its own engine process with one model loaded, its trials on a prompt the harness drew for that round,
the same ids for every arm. The arms take turns in each round, and the round's first arm alternates (A B, B A, A B,
...), so that drift and a first run's effects fall on both. Every trial, warm-ups included, becomes a `sample`
record; a run's statistic is the mean over its measured trials; each arm, workload, operating point and metric gets
one `result` over the runs as soon as the operating point's runs are done, and a candidate's results carry the
verdict against the baseline (stats.compare; on a content point, the runs paired by prompt, stats.compare_paired)
and, where one was declared, whether the success bar was met (on 3 runs a side, or 3 pairs). A `mlx/gpu` arm on a
bundle runs the checkpoint the bundle was converted from.

The judge fails closed. A run counts only if it ran as planned: one whose engine failed or timed out, whose thermal
state stayed above the gate, or whose output is not the plan's trials and tokens, is an error record and gives no
statistic. A comparison says how many planned runs each arm lost (`lost_runs`); if either lost any, its verdict is
`inconclusive` and no bar is met. A bar is met only when the candidate, judged by the same rule against the baseline
scaled to the bar, is `better` (and, for a bar of 1 or more, the comparison's own verdict is `better` too): the point
ratio alone never meets one. Every result names its runs' kind (`run_kind`), so a --diagnostic bench's results and
every energy result say `diagnostic`. `soliton bench` exits with 4 when an arm lost every run of an operating point
(0: every arm measured; 1: the bench could not be planned; 3: stopped by a guard; 130: interrupted).

A workload on a content prompt set (W8, ADR-046) takes its prompts from the set instead of drawing them: before the
plan, the set's main split is rendered once by every tokenizer the arms read (a bundle's own, a checkpoint's), each in
a process of its own, and the renderings must agree; round r of a content type's point runs that type's r-th prompt on
every arm. The plan records the set's revision and a hash of the ids, and each entry its prompt's id and length.

Nothing is attached to a scored run: the harness waits on the engine process and, every few seconds, reads the
machine's memory (EXP-0036's guard: critical pressure at three readings in a row, swap growth over 6 GB, wired
memory over 22.5 GB stop the bench) by spawning `sysctl` and `vm_stat` from this process, never the engine's. With
`--energy`, each round also runs every arm once more with `powermetrics` beside it (root); those runs are labeled
diagnostic and give the energy per token and nothing else. Each run's raw output and log are kept in the run's
engine/ folder, its prompt in prompts/ and its power samples in energy/.
"""
import contextlib
import dataclasses
import errno
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import signal
import statistics
import subprocess
import sys
import time

from . import checkpoints, content_prompts, energy, hardware, matrix, records, stats, store, workloads
from .engines import BUNDLE_ENGINES, CHECKPOINT_ENGINES, RESULT_PREFIX, soliton_coreml

ENGINES = CHECKPOINT_ENGINES + BUNDLE_ENGINES
TIMEOUT_S = 3600
GUARD_INTERVAL_S = 2.0
THERMAL_ORDER = ("nominal", "fair", "serious", "critical")
THERMAL_WAIT_S = 900
ENERGY_IDLE_S = 30.0
CRITICAL, CRITICAL_STREAK = 4, 3
SETTLE_S = 5.0  # at least this long between runs, so that a run's wired memory is released before the next baseline
SWAP_GROWTH_LIMIT = 6e9
WIRED_LIMIT = 22.5e9
TOOL_TIMEOUT_S = 120  # every tool the bench spawns (the fingerprint's, the driver's env, the guard's) stops after this
# Each engine's own memory measures; across a bundle engine and mlx/gpu only `memory_gb` compares like with like.
OWN_MEASURES = ("peak_footprint_gb", "wired_growth_gb")
PROMPT = "prompt"  # a content run's statistic carries its prompt's id under this key (never a metric's name)


class EngineError(RuntimeError):
    """An engine process that ended without a result."""


class GuardStop(RuntimeError):
    """The memory guard stopped an engine process."""


class EngineStuck(RuntimeError):
    """An engine process that outlived SIGTERM and SIGKILL: it would run beside every later run."""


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


def family(engine):
    return "bundle" if engine in BUNDLE_ENGINES else "checkpoint"


def point_key(op):
    """An operating point's record form as a key; equal points give equal keys, since every record of a point is made
    by workloads.operating_point."""
    return tuple(op.items())


def point_label(op):
    return f"{op['prompt_tokens'] if 'prompt_tokens' in op else op['content_type']}/{op['generate_tokens']}"


def prompt_length(entry):
    """The tokens of a plan entry's prompt: its content prompt's, else its operating point's."""
    return entry["prompt"]["tokens"] if "prompt" in entry else entry["operating_point"]["prompt_tokens"]


# ------------------------------------------------------------------------------------------------ content prompts


@dataclasses.dataclass(frozen=True)
class ContentPrompts:
    """A content prompt set's main split as every arm gets it (ADR-046): each prompt's token ids, and each content
    type's prompts in the set's order (round r of a type's point takes the r-th)."""
    revision: str
    ids: dict       # prompt id -> token ids
    order: dict     # content type -> prompt ids

    def record(self):
        """The plan's `prompt_set`: the set's revision and the SHA-256 of every prompt's ids."""
        canonical = json.dumps(self.ids, sort_keys=True, separators=(",", ":")).encode()
        return {"revision": self.revision, "ids_sha256": "sha256:" + hashlib.sha256(canonical).hexdigest()}


def tokenizer_folder(arm):
    """The tokenizer an arm's engine reads: a bundle's own (its tokenizer/ folder), else its checkpoint's folder."""
    return arm.path / "tokenizer" if arm.bundle is not None else arm.path


def spawn_render(folder, name, vocab):
    """Content set `name`'s main split rendered with the tokenizer in `folder`, by engines.tokens in its own process
    (posix_spawn: an absolute interpreter, close_fds=False)."""
    argv = [sys.executable, "-m", "soliton_harness.engines.tokens", "--tokenizer", str(pathlib.Path(folder).absolute()),
            "--set", name, "--vocab", str(vocab)]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, close_fds=False, stdin=subprocess.DEVNULL,
                              timeout=TOOL_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BenchError(f"the prompts of {name} could not be rendered with {folder}: {exc}") from None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    raise BenchError(f"the prompts of {name} could not be rendered with {folder}: "
                     f"{(proc.stderr or proc.stdout).strip()[-400:]}")


def content_prompts_for(arms, name, render=spawn_render):
    """Content set `name`'s main split rendered by every tokenizer the arms read (each once), at the smallest of their
    vocabularies; the renderings must agree, so that every arm gets the same ids, and each id must lie in the
    vocabulary."""
    vocab = min(a.vocab for a in arms)
    try:
        main = content_prompts.prompts(name, split="main")
        revision = content_prompts.revision(name)
    except content_prompts.PromptSetError as exc:
        raise BenchError(str(exc)) from None
    renderings = {}
    for arm in arms:
        folder = tokenizer_folder(arm)
        if folder not in renderings:
            renderings[folder] = (arm.label, render(folder, name, vocab))
    (first_label, first), *others = renderings.values()
    wanted = [e["id"] for e in main]
    for label, rendered in [(first_label, first)] + others:
        if not isinstance(rendered, dict) or sorted(rendered) != sorted(wanted):
            raise BenchError(f"{label}'s tokenizer did not render every prompt of {name}'s main split")
        for prompt_id in wanted:
            ids = rendered[prompt_id]
            if not (isinstance(ids, list) and ids and all(type(t) is int and 0 <= t < vocab for t in ids)):
                raise BenchError(f"{label}'s tokenizer renders {prompt_id} of {name} as no ids, or as ids outside the "
                                 f"vocabulary of {vocab}")
            if ids != first[prompt_id]:
                raise BenchError(f"{label}'s tokenizer renders {prompt_id} of {name} otherwise than {first_label}'s, "
                                 "so the arms would not get the same ids")
    order = {}
    for e in main:
        order.setdefault(e["type"], []).append(e["id"])
    return ContentPrompts(revision, {k: first[k] for k in wanted}, order)


def round_prompts(workload, point, runs, content):
    """The content prompt ids of a content workload's point, one per round."""
    found = content.order.get(point[0], [])
    if runs > len(found):
        raise BenchError(f"{workload.name} at {point[0]} has {len(found)} prompts in {workload.prompts}'s main split, "
                         f"fewer than the {runs} runs asked for (one prompt per round)")
    return found[:runs]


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
         source=None, interleave=True, content=None):
    """The run plan: per workload and operating point, `runs` rounds; in each, one run of each arm in turn, the
    baseline first in even rounds and last in odd ones, and with `energy_runs` one energy run of each (labeled
    diagnostic). Without `interleave`, every run of an arm comes before the next arm's. Round r draws its prompt with
    seed + r, or on a content workload takes the r-th prompt of its point's type in `content` (ContentPrompts), which
    the plan then names with its ids' hash."""
    entries = []
    kinds = (False, True) if energy_runs else (False,)
    for workload in workload_list:
        for point in workload.points:
            prompts = round_prompts(workload, point, runs, content) if workload.prompts is not None else None
            if interleave:
                order = [(r, e, arm) for r in range(runs) for e in kinds
                         for arm in (arms if r % 2 == 0 else arms[::-1])]
            else:
                order = [(r, e, arm) for arm in arms for e in kinds for r in range(runs)]
            for r, energy_run, arm in order:
                entry = {"index": len(entries), "engine": arm.engine, "model": arm.model, "workload": workload.name,
                         "operating_point": workloads.operating_point(workload, point),
                         "run_kind": "diagnostic" if energy_run else run_kind, "arm": arm.label}
                if prompts is None:
                    entry["seed"] = seed + r
                else:
                    entry["prompt"] = {"id": prompts[r], "tokens": len(content.ids[prompts[r]])}
                if energy_run:
                    entry["energy"] = True
                entries.append(entry)
    bars = [{"workload": w, "metric": m, "minimum_ratio": r} for w, m, r in success_bars]
    identity = {"arms": [a.record() for a in arms], "workloads": [w.name for w in workload_list], "runs": runs,
                "seed": seed, "run_kind": run_kind, "energy": energy_runs, "success_bars": bars,
                "cooldown_s": cooldown_s, "interleave": interleave, "source": source}
    if content is not None:
        identity["prompt_set"] = content.record()
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    out = {"kind": "plan", "matrix_sha256": "sha256:" + digest, "arms": [a.record() for a in arms],
           "entries": entries, "success_bars": bars, "interleave": interleave and len(arms) > 1,
           "cooldown_s": cooldown_s}
    if content is not None:
        out["prompt_set"] = content.record()
    return out


def check_bars(success_bars, workload_names, arms=()):
    """Refuse a bar on an unknown metric, on a workload the bench does not run, on an engine's own memory measure
    when the arms are of two engine families (it is never compared then), a ratio that is not a positive finite
    number, or a second bar on one workload and metric."""
    seen = set()
    mixed = len({family(a.engine) for a in arms}) > 1
    for workload, metric, ratio in success_bars:
        if metric not in workloads.DIRECTIONS:
            raise BenchError(f"a success bar on an unknown metric {metric}")
        if mixed and metric in OWN_MEASURES:
            raise BenchError(f"a success bar on {metric}, which this bench's engines measure differently; bar "
                             "memory_gb instead")
        if workload not in workload_names:
            raise BenchError(f"a success bar for {workload}, which this bench does not run")
        if not (isinstance(ratio, int | float) and math.isfinite(ratio) and ratio > 0):
            raise BenchError(f"a success bar's ratio is a positive finite number, not {ratio}")
        if (workload, metric) in seen:
            raise BenchError(f"two success bars for {workload} {metric}")
        seen.add((workload, metric))


def metric_list(energy_runs):
    return workloads.METRICS + workloads.RUN_METRICS + (workloads.ENERGY_METRICS if energy_runs else [])


SOURCE_ROOT = pathlib.Path(__file__).resolve().parents[2]


def source_revision(root=SOURCE_ROOT):
    """The working tree's commit as a version suffix (`+g<sha>`, `.dirty` when the tree differs from it), or ""
    outside a git checkout; git is spawned by its absolute path, without forking."""
    def git(*argv):
        return subprocess.run(["/usr/bin/git", "-C", str(root), *argv], capture_output=True, text=True,
                              close_fds=False, timeout=30)
    try:
        head = git("rev-parse", "--short=12", "HEAD")
        if head.returncode != 0:
            return ""
        dirty = git("status", "--porcelain").stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return f"+g{head.stdout.strip()}" + (".dirty" if dirty else "")


def hello(arms, fingerprint, run_kind, energy_runs):
    version = importlib.metadata.version
    subject = next((a for a in arms if a.role == "candidate"), arms[0])
    bundle = next((a.bundle for a in [subject, *arms] if a.bundle is not None), None)
    # the harness's version and the commit it ran from: the driver and the runtime it links are built from it
    toolchain = {"soliton": version("soliton-harness") + source_revision(), "python": platform.python_version()}
    for name, dist in (("mlx", "mlx"), ("mlx_lm", "mlx-lm"), ("coremltools", "coremltools")):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            toolchain[name] = version(dist)
    if bundle is not None:
        toolchain["runtime_abi"] = str(soliton_coreml.ABI_VERSION)
    # one bundle per bench: its placement verdict labels every arm that runs it on the Neural Engine
    on_ne = next((a.bundle for a in arms if a.engine == "soliton/coreml/ne" and a.bundle is not None), None)
    return {"kind": "hello", "format": "soliton-record", "format_version": 1, "harness": version("soliton-harness"),
            "run_kind": run_kind, "engine": subject.engine, "bundle_hash": bundle.content_hash if bundle else None,
            "metrics": [{"name": n, "unit": u, "direction": d} for n, u, d in metric_list(energy_runs)],
            "fingerprint": fingerprint, "toolchain": toolchain,
            "placement_summary": on_ne.placement if on_ne is not None else None}


# ---------------------------------------------------------------------------------------------- running a run


class MemoryGuard:
    """EXP-0036's memory checks, read from this process while an engine process runs: critical pressure at
    CRITICAL_STREAK readings in a row, swap growth over SWAP_GROWTH_LIMIT since the bench began, or wired memory over
    WIRED_LIMIT stops the bench. A reading that fails is skipped, but three failures in a row stop the bench, since
    the guard is then blind. It also keeps each run's peak wired memory."""

    def __init__(self, readings=hardware):
        self.readings = readings
        self.swap0 = readings.swap_used_bytes(timeout_s=TOOL_TIMEOUT_S)
        self.streak, self.run_peak, self.failures = 0, 0, 0

    def baseline(self):
        """Wired memory before a run starts (None if it cannot be read); the run's peak starts from it, and the
        streaks start again, since readings in another run are not in a row with this one's."""
        self.streak = self.failures = 0
        try:
            wired = self.readings.wired_bytes(timeout_s=TOOL_TIMEOUT_S)
        except hardware.HardwareError:
            self.run_peak = 0
            return None
        self.run_peak = wired
        return wired

    def check(self):
        """None, or why the bench must stop."""
        try:
            level, swap, wired = (self.readings.memory_pressure(timeout_s=TOOL_TIMEOUT_S),
                                  self.readings.swap_used_bytes(timeout_s=TOOL_TIMEOUT_S),
                                  self.readings.wired_bytes(timeout_s=TOOL_TIMEOUT_S))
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


def stop_process(proc, term_wait_s=15, kill_wait_s=30):
    """SIGTERM, then SIGKILL; whether the process is gone. It gives up waiting `kill_wait_s` after SIGKILL rather than
    block the bench's stop forever."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=term_wait_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=kill_wait_s)
    return proc.poll() is not None


def run_engine(argv, log_path, timeout_s=TIMEOUT_S, guard=None):
    """Run one engine process, its argv and then its standard output and error in `log_path`; returns its result
    (the last line after RESULT_PREFIX). The process is spawned by posix_spawn (an absolute path, close_fds=False)."""
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("# " + " ".join(argv) + "\n")
        log.flush()
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, close_fds=False)
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                try:
                    proc.wait(timeout=GUARD_INTERVAL_S)
                    break
                except subprocess.TimeoutExpired:
                    pass
                check_termination()
                reason = guard.check() if guard is not None else None
                if reason is not None:
                    raise GuardStop(reason)
                if time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired(argv, timeout_s)
        except BaseException as exc:
            if not stop_process(proc):
                why = str(exc) or type(exc).__name__
                raise EngineStuck(f"the engine process {proc.pid} outlived SIGTERM and SIGKILL (stopped for: "
                                  f"{why})") from exc
            raise
    # a signal sent to the process group (a terminal's Ctrl-C or hang-up) ends the engine too: the stop it asked for
    # comes first, so the run counts as stopped, not as an engine failure
    check_termination()
    text = pathlib.Path(log_path).read_text(encoding="utf-8", errors="replace")
    for line in reversed(text.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    raise EngineError(f"the engine exited with status {proc.returncode} and no result: {text.strip()[-400:]}")


def engine_command(arm, point, workload, prompt_file, driver=None):
    """The argv of one run of `arm` at operating point `point` = (prompt tokens, generated tokens)."""
    if arm.engine == "mlx/gpu":
        return [sys.executable, "-m", "soliton_harness.engines.mlx_gpu", "--checkpoint", str(arm.path.absolute()),
                "--prompt-file", str(pathlib.Path(prompt_file).absolute()), "--generate", str(point[1]),
                "--trials", str(workload.trials), "--warmup", str(workload.warmup)]
    options = dict(arm.options)
    return soliton_coreml.command(arm.engine, arm.bundle, point, workload, prompt_file,
                                  kv_buffers=options.get("kv_buffers", "surface"), capacity=options.get("capacity"),
                                  driver=driver)


def thermal_rank(state):
    return THERMAL_ORDER.index(state) if state in THERMAL_ORDER else len(THERMAL_ORDER)


def thermal_state(environment, sleep, attempts=3, step_s=5):
    """The machine's thermal state, read up to `attempts` times; raises BenchError when it cannot be read."""
    for attempt in range(attempts):
        try:
            state = environment()["thermal_state"]
            if state in THERMAL_ORDER:
                return state
            problem = f"an unknown thermal state {state!r}"
        except (hardware.HardwareError, ValueError, KeyError, TypeError) as exc:
            problem = str(exc) or type(exc).__name__
        if attempt + 1 < attempts:
            sleep(step_s)
    raise BenchError(f"the thermal state cannot be read: {problem}")


def wait_for_thermal(gate, environment, log, sleep, max_wait_s=THERMAL_WAIT_S, step_s=15):
    """Wait until the thermal state is at or below `gate` (at most `max_wait_s`); returns the state, which is still
    above the gate when the wait ran out (above_gate): the caller must not measure then."""
    state, waited = thermal_state(environment, sleep), 0
    while gate is not None and thermal_rank(state) > thermal_rank(gate) and waited < max_wait_s:
        if waited == 0:
            log(f"    thermal state {state}, above {gate}: waiting")
        sleep(step_s)
        waited += step_s
        state = thermal_state(environment, sleep)
    return state


def above_gate(state, gate):
    """Whether thermal `state` is above `gate` (no gate: never)."""
    return gate is not None and thermal_rank(state) > thermal_rank(gate)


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
    driver: pathlib.Path | None
    capture_stuck: bool = False  # a powermetrics capture outlived every signal: the bench must stop
    content: ContentPrompts | None = None  # a content workload's prompts, rendered before the plan


def measured_run(ctx, entry, arm, workload, point, prompt_file, error):
    """Run one plan entry; returns (result, wired growth in bytes or None, the energy capture or None, when the
    engine process started on the wall clock)."""
    argv = engine_command(arm, point, workload, prompt_file, ctx.driver)
    log_path = ctx.run.path / "engine" / f"{entry['index']:03d}.log"
    wired_before = ctx.guard.baseline() if ctx.guard is not None else None
    if ctx.guard is not None and wired_before is None:
        error(entry, "runtime_error", "the wired memory before the run could not be read: its wired_growth_gb (and a "
                                      "bundle engine's memory_gb) are not measured; its other measurements are kept")
    capture = None
    try:
        if entry.get("energy"):
            capture = energy.Capture(ctx.energy_prefix, ctx.run.path / "energy" / f"{entry['index']:03d}.plist",
                                     ctx.interval_ms).start()
            ctx.sleep(ctx.idle_s)
        started_ns = time.time_ns()
        result = ctx.runner(argv, log_path, ctx.timeout_s, ctx.guard)
    finally:
        if capture is not None:
            capture.stop()  # never raises, so it cannot hide why the run ended
            ctx.capture_stuck = ctx.capture_stuck or capture.stuck
    wired = None
    if wired_before is not None:
        readings = [ctx.guard.run_peak]
        own = result.get("wired_bytes")
        if own:
            readings += [own["after_load"], *own["trial_ends"]]
        wired = max(0, max(readings) - wired_before)
    return result, wired, capture, started_ns


def run_energy(capture, started_ns, result):
    """Each trial's `energy` field (None for a one-token trial) from a capture beside the run."""
    samples = energy.read_samples(capture.path, capture.launch_wall_ns)
    # the idle lead without its first and last second: powermetrics' start-up, and the samples' placement, which
    # is only as good as that start-up's length
    idle, _ = energy.idle_power(samples, until_ns=started_ns - int(1e9), after_ns=capture.launch_wall_ns + int(1e9))
    return [energy.trial_energy(samples, idle, t["wall_start_ns"], t["token_times_ns"]) for t in result["trials"]]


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


def check_against_plan(entry, result):
    """Refuse (EngineError) an engine's output that is not the run its plan entry asked for: the workload's warm-up
    trials and then its measured ones, each of the operating point's generated tokens, on a prompt of the entry's
    length. A run of fewer tokens or trials measures another operating point, and is never scored as this one."""
    workload = workloads.WORKLOADS[entry["workload"]]
    generate = entry["operating_point"]["generate_tokens"]
    flags = [bool(t["warmup"]) for t in result["trials"]]
    if flags != [True] * workload.warmup + [False] * workload.trials:
        raise EngineError(f"the engine ran {flags.count(True)} warm-up and {flags.count(False)} measured trials, not "
                          f"the plan's {workload.warmup} and then {workload.trials}")
    for i, trial in enumerate(result["trials"]):
        if len(trial["token_times_ns"]) != generate:
            raise EngineError(f"trial {i} generated {len(trial['token_times_ns'])} tokens, not the plan's {generate}")
    for key, planned in (("prompt_tokens", prompt_length(entry)), ("generate", generate)):
        if key in result and result[key] != planned:
            raise EngineError(f"the engine reports {key} {result[key]}, not the plan's {planned}")


def run_statistics(entry, arm, result, wired, trial_energy):
    """A run's statistic per metric: the mean over its measured trials, its load and its memory; an energy run's
    only statistic is its energy per token. `memory_gb` is the measure that compares engines (ADR-031): a bundle
    engine's peak footprint plus its wired growth (the Neural Engine's copies of the weights are wired, outside the
    footprint), mlx/gpu's peak footprint (which holds its GPU buffers)."""
    prompt_tokens = prompt_length(entry)
    measured = [i for i, t in enumerate(result["trials"]) if not t["warmup"]]
    if not measured:
        raise EngineError("the run has no measured trial")
    check_against_plan(entry, result)
    if entry.get("energy"):
        values = [trial_energy[i]["per_token_mj"] for i in measured if trial_energy and trial_energy[i] is not None]
        return {"energy_per_token_mj": statistics.fmean(values)} if values else {}
    per_trial = [workloads.trial_metrics(result["trials"][i]["token_times_ns"], prompt_tokens) for i in measured]
    out = {m: statistics.fmean(t[m] for t in per_trial) for m in per_trial[0] if all(m in t for t in per_trial)}
    out["load_ms"] = result["load_ns"] / 1e6
    footprint = result.get("phys_footprint_peak_bytes")
    if footprint:
        out["peak_footprint_gb"] = footprint / 1e9
    if wired:
        out["wired_growth_gb"] = wired / 1e9
    if footprint and family(arm.engine) == "checkpoint":
        out["memory_gb"] = footprint / 1e9
    elif footprint and wired is not None:
        out["memory_gb"] = (footprint + wired) / 1e9
    return out


def paired_values(runs, base_runs, metric):
    """A content point's runs paired by prompt (each run statistic carries its prompt's id under PROMPT): the
    baseline's and the candidate's values of `metric` on the prompts both sides measured, in the candidate's order."""
    base = {r[PROMPT]: r[metric] for r in base_runs if metric in r}
    pairs = [(base[r[PROMPT]], r[metric]) for r in runs if metric in r and r[PROMPT] in base]
    return [a for a, _ in pairs], [b for _, b in pairs]


def energy_metric(metric):
    return any(metric == name for name, _, _ in workloads.ENERGY_METRICS)


def bar_outcome(compare, base_values, values, bar, direction, floor, verdict, lost):
    """A declared bar's outcome, its `success_bar` record. The bar is met only when the data show it: the candidate,
    judged by the comparison's own rule (`compare`) against the baseline scaled to the bar, must be `better`, that is,
    past the bar by more than the noise and confirmed by the test; a bar of 1 or more claims a gain, so the comparison's
    own `verdict` must be `better` as well; and no bar is met by a comparison that lost a run (`lost`)."""
    if lost:
        return {"minimum_ratio": bar, "met": False, "verdict": "inconclusive"}
    scaled = [v * bar for v in base_values] if direction == "maximize" else [v / bar for v in base_values]
    against_bar = compare(scaled, values, direction=direction, relative_noise_floor=floor).verdict
    met = against_bar == "better" and (bar < 1 or verdict == "better")
    return {"minimum_ratio": bar, "met": met, "verdict": against_bar}


def write_results(run, arms, cells, bars, metrics, planned, run_kind, keys=None, skip=None):
    """One result per arm, workload, operating point and metric (for the cells in `keys`, or all; a cell is keyed by
    its operating point's point_key), none already in `skip` (to which each one written is added); a candidate's
    carries the baseline comparison, except for an engine's own memory measures against another engine family, and a
    declared bar's outcome once each side has stats.MIN_RUNS runs (bar_outcome). On a content point (W8) a comparison
    pairs the two arms' runs by prompt over the prompts both measured, and says how many (`pairs`): its ratio is the
    geometric mean of the per-prompt ratios and its test Student's t on their logarithms (stats.compare_paired), so
    that a run lost on one side never compares one set of prompts with another, and the spread between prompts, which
    both sides share, is not taken for noise.

    `planned` gives the runs the plan holds for (arm, workload, point, whether an energy run). A comparison records
    how many of them gave each arm no value of the metric (`lost_runs`); when either arm lost any, the survivors are
    not the planned sample, so the verdict is `inconclusive` whatever they say. Each result carries the kind of its
    runs: `run_kind`, the bench's, or `diagnostic` for an energy metric, whose runs always are."""
    baseline = next((a for a in arms if a.role == "baseline"), None)
    skip = set() if skip is None else skip
    written = []
    for (label, workload, point), runs in cells.items():
        if keys is not None and (workload, point) not in keys:
            continue
        arm = next(a for a in arms if a.label == label)
        for metric, unit, direction in metrics:
            values = [r[metric] for r in runs if metric in r]
            if not values or any(v <= 0 for v in values) or (label, workload, point, metric) in skip:
                continue
            op = dict(point)
            content = "content_type" in op
            energy_runs = energy_metric(metric)
            record = {"kind": "result", "engine": arm.engine, "workload": workload, "operating_point": op,
                      "metric": metric, "unit": unit, "run_kind": "diagnostic" if energy_runs else run_kind,
                      **stats.summarize(values), "arm": arm.label}
            comparable = baseline is not None and arm is not baseline and (
                metric not in OWN_MEASURES or family(arm.engine) == family(baseline.engine))
            base_runs = cells.get((baseline.label, workload, point), []) if comparable else []
            base_values = [r[metric] for r in base_runs if metric in r]
            lost = {"baseline": 0, "candidate": 0}
            if comparable:
                lost = {"baseline": max(0, planned[(baseline.label, workload, point, energy_runs)] - len(base_values)),
                        "candidate": max(0, planned[(label, workload, point, energy_runs)] - len(values))}
            if content:
                base_values, values = paired_values(runs, base_runs, metric)
            if values and base_values and all(v > 0 for v in base_values):
                compare = stats.compare_paired if content else stats.compare
                floor = workloads.NOISE_FLOORS[metric]
                c = compare(base_values, values, direction=direction, relative_noise_floor=floor)
                any_lost = bool(lost["baseline"] or lost["candidate"])
                verdict = "inconclusive" if any_lost else c.verdict
                comparison = {"baseline": baseline.engine, "baseline_arm": baseline.label, "ratio": c.ratio,
                              "verdict": verdict, "lost_runs": lost}
                if math.isfinite(c.noise):
                    comparison["noise"] = c.noise
                if math.isfinite(c.p_value):
                    comparison["p_value"] = min(max(c.p_value, 0.0), 1.0)
                if content:
                    comparison["pairs"] = len(values)
                if (workload, metric) in bars and min(len(values), len(base_values)) >= stats.MIN_RUNS:
                    comparison["success_bar"] = bar_outcome(compare, base_values, values, bars[(workload, metric)],
                                                            direction, floor, verdict, any_lost)
                record["comparison"] = comparison
            written.append(run.write(record))
            skip.add((label, workload, point, metric))
    return written


def benchmark(arms, workload_names, *, runs=None, seed=0, root="harness/results", log=print, runner=run_engine,
              fingerprint=None, environment=None, guard=None, energy_runs=False, energy_prefix=None, cooldown_s=0.0,
              thermal_gate=None, success_bars=(), run_kind="scored", timeout_s=TIMEOUT_S, idle_s=ENERGY_IDLE_S,
              interval_ms=200, sleep=None, source=None, interleave=True, driver=None, render=spawn_render):
    """Plan and run a bench over `arms`; returns (the run, the result records written).

    The bench driver is found once (`driver`, else hardware.driver_path()) and serves every run and every thermal
    reading (`environment`, by default the driver's `env`). `energy_runs` asks for energy runs; without a way to run
    powermetrics as root (`energy_prefix`, by default energy.command_prefix()) the plan has none and an error record
    says why. A workload on a content prompt set has the set rendered by the arms' tokenizers first (`render`, by
    default engines.tokens in a process of its own per tokenizer)."""
    workload_list = [workloads.WORKLOADS[name] for name in workload_names]
    runs = runs or max(w.runs for w in workload_list)
    if runs < 1 or seed < 0 or cooldown_s < 0 or not timeout_s > 0:
        raise BenchError("a bench needs at least one run per arm, a seed and cooldown of at least 0 and a timeout")
    check_bars(success_bars, workload_names, arms)
    sets = sorted({w.prompts for w in workload_list if w.prompts is not None})
    if len(sets) > 1:
        raise BenchError(f"a bench takes one content prompt set, not {', '.join(sets)}")
    content = content_prompts_for(arms, sets[0], render) if sets else None
    for workload in workload_list:
        for point in workload.points:
            if workload.prompts is None:
                prompts = [(None, point[0])]
            else:
                prompts = [(p, len(content.ids[p])) for p in round_prompts(workload, point, runs, content)]
            for arm in arms:
                for prompt_id, prompt_tokens in prompts if arm.bundle is not None else ():
                    try:
                        soliton_coreml.capacity_for(arm.bundle, prompt_tokens + point[1] - 1,
                                                    dict(arm.options).get("capacity"))
                    except soliton_coreml.BundleRefused as exc:
                        what = f"{workload.name}" + (f" {prompt_id}" if prompt_id else "")
                        raise BenchError(f"{what} on {arm.model}: {exc}") from None
    sleep = sleep or interruptible_sleep
    log = quiet_failures(log)
    driver = pathlib.Path(driver) if driver is not None else hardware.driver_path()
    if environment is None:
        def environment():
            return hardware.driver_environment(driver, timeout_s=TOOL_TIMEOUT_S)
    driver_build = environment().get("driver_build")
    if run_kind == "scored" and driver_build != "release" and any(a.engine in BUNDLE_ENGINES for a in arms):
        raise BenchError("a scored run of a bundle needs the release driver (`swift build -c release --package-path "
                         "harness/driver`, or $SOLITON_DRIVER): a debug build's host work is slower. --diagnostic runs "
                         f"it anyway, every result labeled diagnostic (this driver: {driver_build or 'unknown'} build)")
    unavailable = None
    if energy_runs:
        energy_prefix = energy_prefix if energy_prefix is not None else energy.command_prefix()
        if energy_prefix is None:
            energy_runs, unavailable = False, energy.UNAVAILABLE
    run_plan = plan(arms, workload_list, runs, seed, run_kind=run_kind, energy_runs=energy_runs,
                    cooldown_s=cooldown_s, success_bars=success_bars, source=source, interleave=interleave,
                    content=content)
    fingerprint = fingerprint or hardware.fingerprint(driver, timeout_s=TOOL_TIMEOUT_S)
    run = store.Store(root).create_run(hello(arms, fingerprint, run_kind, energy_runs), run_plan)
    for folder in ("engine", "prompts") + (("energy",) if energy_runs else ()):
        (run.path / folder).mkdir()
    ctx = Context(run, log, runner, guard, energy_prefix, sleep, timeout_s, idle_s, interval_ms, driver,
                  content=content)
    by_label = {a.label: a for a in arms}
    vocab = min(a.vocab for a in arms)
    bars = {(w, m): r for w, m, r in success_bars}
    metrics = metric_list(energy_runs)
    cells, results = {}, []
    entries = run_plan["entries"]
    last_of_cell = {}
    # per (arm, workload, point, energy run): the plan's runs, and those that gave a statistic
    planned, measured = {}, {}
    for entry in entries:
        last_of_cell[(entry["workload"], point_key(entry["operating_point"]))] = entry["index"]
        slot = (entry["arm"], entry["workload"], point_key(entry["operating_point"]), bool(entry.get("energy")))
        planned[slot] = planned.get(slot, 0) + 1

    def error(entry, kind, message):
        run.write({"kind": "error", **({"plan_index": entry["index"]} if entry else {}), "error": kind,
                   "message": (message or kind)[:500]})
        log(f"    {kind}: {message[:200]}")

    def stuck_capture(entry):
        if ctx.capture_stuck:
            error(entry, "runtime_error", "energy capture: powermetrics outlived SIGINT, SIGTERM and SIGKILL and may "
                                          "still run")

    written = set()  # (arm, workload, point, metric) of every result written, so none is ever written twice

    def finish(keys=None):
        todo = set(last_of_cell) if keys is None else set(keys)
        results.extend(write_results(run, arms, cells, bars, metrics, planned, run_kind, keys=todo, skip=written))

    completed, entry = 0, None  # completed: the entries done with, their run ended or skipped with an error record
    with run:
        if unavailable:
            error(None, "requirement_not_met", unavailable)
        try:
            for entry in entries:
                check_termination()
                arm, workload = by_label[entry["arm"]], workloads.WORKLOADS[entry["workload"]]
                key = point_key(entry["operating_point"])
                point = (prompt_length(entry), entry["operating_point"]["generate_tokens"])
                cell = (arm.label, entry["workload"], key)
                before = len(cells.get(cell, ()))
                one_run(ctx, entry, arm, workload, point, cells, vocab,
                        max(cooldown_s, SETTLE_S) if completed else 0, thermal_gate, environment, error)
                completed += 1
                if len(cells.get(cell, ())) > before:
                    slot = (*cell, bool(entry.get("energy")))
                    measured[slot] = measured.get(slot, 0) + 1
                if ctx.capture_stuck:
                    raise energy.CaptureStuck("powermetrics outlived SIGINT, SIGTERM and SIGKILL, and would run beside "
                                              "every later run")
                if last_of_cell[(entry["workload"], key)] == entry["index"]:
                    finish([(entry["workload"], key)])
        except (GuardStop, EngineStuck, energy.CaptureStuck) as exc:
            # the results of what ran, then the partial record, which ends the stream
            guard_stop = not isinstance(exc, energy.CaptureStuck)
            what = {GuardStop: "memory guard", EngineStuck: "engine process"}.get(type(exc), "energy capture")
            error(entry, "runtime_error", f"{what}: {exc}")
            if guard_stop:
                stuck_capture(entry)
            finish()
            # a guard stop names the run it stopped; a capture stop comes after its run ended
            run.write({"kind": "partial", **({"plan_index": entry["index"]} if guard_stop else {}),
                       "completed": completed,
                       "message": f"stopped by the {what} after {completed} of {len(entries)} runs: {exc}"})
            log(f"  STOPPED by the {what}: {exc}")
            run.stopped = f"{what}: {exc}"
        except KeyboardInterrupt:
            stuck_capture(entry)
            finish()
            run.write({"kind": "partial", **({"plan_index": entry["index"]} if entry else {}), "completed": completed,
                       "message": f"interrupted after {completed} of {len(entries)} runs"})
            raise
        else:
            finish()
    # the arms that have an operating point where no planned run of a kind gave a statistic: nothing was measured there
    run.unmeasured = sorted({f"{slot[0]} at {slot[1]} {point_label(dict(slot[2]))}" + (" (energy runs)" * slot[3])
                             for slot in planned if not measured.get(slot)})
    return run, results


def one_run(ctx, entry, arm, workload, point, cells, vocab, cooldown_s, thermal_gate, environment, error):
    """One plan entry, start to finish, at `point` = (its prompt's tokens, generated tokens); a failure becomes an
    error record and the bench goes on (the memory guard's stop and an interrupt are the exceptions), the run giving
    no statistic: one the thermal gate refuses is not measured at all, and one whose output is not the plan's trials
    and tokens keeps its samples and is not scored. Its prompt is
    its content prompt's ids (prompts/<set>.<id>.json, which no <seed>-<length>.json can name), or the draw of its
    round's seed."""
    run = ctx.run
    content_id = entry["prompt"]["id"] if "prompt" in entry else None
    name = f"{entry['operating_point']['prompt_set']}.{content_id}" if content_id else f"{entry['seed']}-{point[0]}"
    prompt_file = run.path / "prompts" / f"{name}.json"
    try:
        if not prompt_file.exists():
            ids = ctx.content.ids[content_id] if content_id else workloads.prompt_tokens(entry["seed"], point[0], vocab)
            prompt_file.write_text(json.dumps(ids) + "\n")
    except OSError as exc:
        return error(entry, "runtime_error", f"the prompt could not be written: {exc}")
    if cooldown_s:
        ctx.sleep(cooldown_s)
    try:
        before = wait_for_thermal(thermal_gate, environment, ctx.log, ctx.sleep)
    except BenchError as exc:
        return error(entry, "runtime_error", f"before the run: {exc}")
    if above_gate(before, thermal_gate):
        return error(entry, "requirement_not_met", f"the thermal state was still {before}, above the gate "
                                                   f"{thermal_gate}, after {THERMAL_WAIT_S} s: the run was not "
                                                   "measured")
    ctx.log(f"  run {entry['index']}: {arm.label}{' (energy)' if entry.get('energy') else ''}, "
            f"{entry['workload']} " + (f"{content_id} ({point[0]} tokens)/{point[1]}" if content_id else
                                       f"{point[0]}/{point[1]}"))
    try:
        result, wired, capture, started_ns = measured_run(ctx, entry, arm, workload, point, prompt_file, error)
    except (EngineError, subprocess.TimeoutExpired, OSError, ValueError, KeyError, energy.EnergyError) as exc:
        kind = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "runtime_error"
        return error(entry, kind, str(exc) or type(exc).__name__)
    try:
        after = thermal_state(environment, ctx.sleep)
    except BenchError as exc:
        after = before
        error(entry, "runtime_error", f"after the run: {exc}; its samples record the state before it at both ends, "
                                      "and its measurements are kept")
    try:
        (run.path / "engine" / f"{entry['index']:03d}.json").write_text(json.dumps(result) + "\n")
    except OSError as exc:
        error(entry, "runtime_error", f"the engine's raw output could not be kept: {exc}; its samples are written")
    trial_energy = None
    if capture is not None:
        try:
            trial_energy = run_energy(capture, started_ns, result)
        except (energy.EnergyError, KeyError, ValueError, TypeError) as exc:
            error(entry, "runtime_error", f"energy: {exc}; the run's samples are kept without energy")
    try:
        write_samples(run, entry, arm, result, wired, trial_energy, {"start": before, "end": after})
    except (records.RecordError, KeyError, TypeError) as exc:
        return error(entry, "runtime_error", f"the engine's output does not make valid samples: {exc}")
    try:
        statistic = run_statistics(entry, arm, result, wired, trial_energy)
    except (EngineError, ValueError, KeyError) as exc:
        return error(entry, "runtime_error", f"the run's statistics: {exc}")
    cells.setdefault((arm.label, entry["workload"], point_key(entry["operating_point"])), []).append(
        {**statistic, PROMPT: content_id} if content_id else statistic)
    ctx.log("    " + ", ".join(f"{m} {v:.4g}" for m, v in statistic.items()))


# ---------------------------------------------------------------------------------------------------------- CLI


def parse_bar(text):
    """`metric=ratio`, or `workload:metric=ratio`."""
    try:
        target, ratio = text.split("=")
        workload, _, metric = target.rpartition(":")
        ratio = float(ratio)
    except ValueError:
        raise BenchError(f"a success bar is metric=ratio or workload:metric=ratio, not {text}") from None
    if (metric not in workloads.DIRECTIONS or not math.isfinite(ratio) or not ratio > 0
            or (workload and workload not in workloads.WORKLOADS)):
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
    parser.add_argument("--cooldown", type=float, help="seconds between runs (default 0)")
    parser.add_argument("--thermal-gate", choices=THERMAL_ORDER, help="wait before each run until the thermal state is "
                                                                      "at most this")
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S, help="seconds a run may take")
    parser.add_argument("--seed", type=int, default=0, help="seed of round 0's random prompt (round r uses seed + r)")
    parser.add_argument("--diagnostic", action="store_true", help="label every run diagnostic (allows a debug driver)")
    parser.add_argument("--store", type=pathlib.Path, default=pathlib.Path("harness/results"),
                        help="root of the results store (default: harness/results)")
    parser.set_defaults(handler=run_command)


def bench_inputs(args):
    """The arms, workload names, benchmark() settings and placement levels the command line asks for."""
    if args.seed < 0 or (args.cooldown is not None and args.cooldown < 0) or not args.timeout > 0:
        raise BenchError("--seed and --cooldown are at least 0, and --timeout is positive")
    settings = {"runs": args.runs, "energy_runs": args.energy, "cooldown_s": args.cooldown or 0.0,
                "thermal_gate": args.thermal_gate}
    if args.matrix:
        given = [f"--{n}" for n, v in (("energy", args.energy), ("cooldown", args.cooldown is not None),
                                        ("thermal-gate", args.thermal_gate)) if v]
        if args.bundle or args.checkpoint or args.engine or args.baseline or args.workload or args.bar or given:
            raise BenchError("--matrix sets the model, engines, workloads, bars, energy, cooldown and thermal gate; "
                             "give none of them beside it")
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
    check_bars(bars, names)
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


class Termination:
    """The signal (SIGINT, SIGTERM or SIGHUP) that asked a running bench to stop, if one did."""
    requested = None


def check_termination():
    """Raise KeyboardInterrupt if a signal asked the bench to stop. The handlers only note the signal, and the bench
    calls this where stopping is safe (while it waits on an engine process, in its sleeps, between runs), so that an
    interrupt never lands inside a record's write and the engine process and any capture are stopped."""
    if Termination.requested is not None:
        raise KeyboardInterrupt(f"signal {Termination.requested}")


def quiet_failures(log):
    """`log` whose failures to print never stop a bench. After one that says standard output is gone (a closed
    terminal's EIO, a closed pipe's EPIPE), standard output goes to /dev/null, so that the interpreter's flush at exit
    cannot fail and change the exit status; any other failure only loses its line."""
    def say(line):
        try:
            log(line)
        except OSError as exc:
            if exc.errno in (errno.EIO, errno.EPIPE):
                with contextlib.suppress(OSError):
                    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # it lives until the process exits
    return say


def interruptible_sleep(seconds):
    """time.sleep in slices of at most 0.5 s, each followed by check_termination()."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        time.sleep(min(left, 0.5))
        check_termination()


@contextlib.contextmanager
def terminations_interrupt():
    """While a bench runs, SIGINT, SIGTERM and SIGHUP ask it to stop at its next safe point (check_termination), so
    that it stops its engine process and any capture and writes its partial record instead of leaving them running.
    A handler never raises, so no signal (a hang-up comes twice) can land inside a record's write; what the bench
    waits on is bounded instead (its tools time out, a stopped engine is given up after SIGKILL). A signal this
    process ignores (SIGHUP under nohup) stays ignored."""
    def request(signum, frame):
        Termination.requested = Termination.requested or signum

    Termination.requested = None
    previous = {s: signal.signal(s, request) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                if signal.getsignal(s) is not signal.SIG_IGN}
    try:
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
        Termination.requested = None


def settle_stdout():
    """Flush standard output; if it cannot be (closed, full, gone), point it at /dev/null, so that the interpreter's
    flush at exit cannot fail and change the exit status to 120."""
    try:
        sys.stdout.flush()
    except OSError:
        with contextlib.suppress(OSError):
            sys.stdout = open(os.devnull, "w", encoding="utf-8")  # it lives until the process exits


def run_command(args):
    try:
        return bench_command(args)
    finally:
        settle_stdout()


def bench_command(args):
    say = quiet_failures(print)
    if args.runs is not None and args.runs < 1:
        print("error: --runs must be at least 1")
        return 2
    try:
        arms, names, settings, placement = bench_inputs(args)
        print("bench " + " vs ".join(f"{a.label} ({a.model})" for a in arms) + f": {', '.join(names)}")
        if placement:
            print(f"placement levels {', '.join(placement)}: collected by `soliton placement` in diagnostic runs, "
                  "not by this bench")
        with terminations_interrupt():
            run, results = benchmark(arms, names, seed=args.seed, root=args.store, guard=MemoryGuard(),
                                     run_kind="diagnostic" if args.diagnostic else "scored", timeout_s=args.timeout,
                                     **settings)
    except (BenchError, matrix.MatrixError, hardware.HardwareError, store.StoreError, records.RecordError,
            OSError) as exc:
        print(f"error: {exc}")
        return 1
    except KeyboardInterrupt as exc:
        say(f"interrupted ({exc or 'keyboard'}): the run's records end with a partial record")
        return 130
    say(summary(arms, results))
    say(f"records: {run.path / 'records.jsonl'}")
    if getattr(run, "stopped", None):
        say(f"stopped by the {run.stopped}: the run's records end with a partial record")
        return 3
    if getattr(run, "unmeasured", None):
        say("error: no run gave a measurement for " + "; ".join(run.unmeasured) + ": see the run's error records")
        return 4
    return 0


def summary(arms, results):
    """The headline lines: decode, TTFT, memory and energy per arm, the verdict against the baseline, placement. A
    result of diagnostic runs says so first; one on fewer than 3 runs has no interval; a comparison names the runs it
    lost, and a bar is `met` or `not met` with the candidate's verdict against the bar."""
    lines = []
    shown = ("decode_tok_s", "ttft_ms", "memory_gb", "wired_growth_gb", "energy_per_token_mj")
    for r in results:
        if r["metric"] not in shown:
            continue
        ci = r.get("ci")
        interval = (f"{ci['level']:.0%} CI {ci['low']:.4g}–{ci['high']:.4g}" if ci else
                    f"no interval on fewer than {stats.MIN_RUNS} runs")
        line = ("[diagnostic] " if r.get("run_kind") == "diagnostic" else "") + (
            f"{r['arm']} {r['workload']} {point_label(r['operating_point'])}: {r['metric']} "
            f"{r['mean']:.4g} {r['unit']} ({interval}, {r['n_runs']} runs)")
        c = r.get("comparison")
        if c:
            line += f"; vs {c['baseline_arm']}: ratio {c['ratio']:.3f}"
            if "pairs" in c:
                line += f" (the geometric mean over {c['pairs']} prompts both ran)"
            line += f", {c['verdict']}"
            lost = c.get("lost_runs", {})
            if lost.get("baseline") or lost.get("candidate"):
                line += (f" (planned runs lost: {lost['candidate']} of {r['arm']}, {lost['baseline']} of "
                         f"{c['baseline_arm']})")
            if "success_bar" in c:
                bar = c["success_bar"]
                line += f", bar {bar['minimum_ratio']} {'met' if bar['met'] else 'not met'}"
                if not bar["met"] and "verdict" in bar:
                    line += f" ({bar['verdict']} against the bar)"
        lines.append(line)
    for arm in arms:
        if arm.bundle is not None and arm.engine == "soliton/coreml/ne":
            p = arm.bundle.placement
            lines.append(f"placement of {arm.label}: {p['verdict']} ({', '.join(p['levels'])}); "
                         "not a Neural Engine result until ne_verified")
    return "\n".join(lines)
