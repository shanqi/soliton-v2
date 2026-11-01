"""`soliton bench` for baselines (M0): one engine, one workload, one process per run, every sample recorded.

The run plan is written before anything is measured. Every trial, warm-ups included, becomes a `sample`
record; each operating point gets one `result` record per metric, aggregating the runs' statistics (a run's
statistic is the mean over its measured trials). The raw output of each engine process is kept in the run's
engine/ folder. The peak footprint is the engine process's peak phys_footprint, which counts the GPU buffers
that hold the weights (its resident set does not). Soliton bundles and matrices join with the native driver (M1).
"""
import hashlib
import importlib.metadata
import itertools
import json
import pathlib
import platform
import statistics
import subprocess
import sys

from . import checkpoints, hardware, stats, store, workloads
from .engines import mlx_gpu

ENGINES = {"mlx/gpu": "soliton_harness.engines.mlx_gpu"}
TIMEOUT_S = 3600


class EngineError(RuntimeError):
    """An engine process that ended without a result."""


def engine_command(engine, path, point, workload, seed):
    prompt_tokens, generate = point
    return [sys.executable, "-m", ENGINES[engine], "--checkpoint", str(path), "--prompt-tokens", str(prompt_tokens),
            "--generate", str(generate), "--trials", str(workload.trials), "--warmup", str(workload.warmup),
            "--seed", str(seed)]


def run_engine(argv, timeout_s=TIMEOUT_S):
    """Run one engine process; returns its result (the last line after RESULT_PREFIX)."""
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(mlx_gpu.RESULT_PREFIX):
            return json.loads(line[len(mlx_gpu.RESULT_PREFIX):])
    raise EngineError(f"the engine exited with status {proc.returncode} and no result: "
                      f"{(proc.stderr or proc.stdout).strip()[-400:]}")


def hello(engine, fingerprint):
    version = importlib.metadata.version
    return {"kind": "hello", "format": "soliton-record", "format_version": 1, "harness": version("soliton-harness"),
            "run_kind": "scored", "engine": engine, "bundle_hash": None,
            "metrics": [{"name": n, "unit": u, "direction": d} for n, u, d in workloads.METRICS],
            "fingerprint": fingerprint,
            "toolchain": {"soliton": version("soliton-harness"), "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
                          "python": platform.python_version()},
            "placement_summary": None}


def plan(engine, checkpoint, revision, digest, workload, runs, seed):
    entries = [{"index": i, "engine": engine, "model": checkpoint, "workload": workload.name,
                "operating_point": {"prompt_tokens": p, "generate_tokens": g}, "run_kind": "scored"}
               for i, (_, (p, g)) in enumerate(itertools.product(range(runs), workload.points))]
    matrix = {"models": [checkpoint], "revision": revision, "checkpoint_hash": digest, "engines": [engine],
              "workloads": [workload.name], "runs": runs, "seed": seed}
    return {"kind": "plan", "matrix_sha256": "sha256:" + hashlib.sha256(json.dumps(matrix, sort_keys=True).encode())
            .hexdigest(), "entries": entries, "success_bars": [], "interleave": False, "cooldown_s": 0}


def benchmark(engine, checkpoint, workload_name, *, runs=None, revision=None, seed=0, root="harness/results",
              log=print, runner=run_engine, fingerprint=None, environment=hardware.driver_environment):
    """Run the plan and write every record; returns (run, {operating point: [per-run statistics]})."""
    workload = workloads.WORKLOADS[workload_name]
    path = checkpoints.resolve(checkpoint, revision)
    digest = checkpoints.content_hash(path)
    run_plan = plan(engine, checkpoint, revision, digest, workload, runs or workload.runs, seed)
    run = store.Store(root).create_run(hello(engine, fingerprint or hardware.fingerprint()), run_plan)
    (run.path / "engine").mkdir()
    per_run = {point: [] for point in workload.points}
    with run:
        for entry in run_plan["entries"]:
            op = entry["operating_point"]
            point = (op["prompt_tokens"], op["generate_tokens"])
            log(f"  run {entry['index']}: {point[0]} prompt tokens, {point[1]} generated")
            before = environment()["thermal_state"]
            try:
                result = runner(engine_command(engine, path, point, workload, seed + entry["index"]))
            except (EngineError, subprocess.TimeoutExpired) as exc:
                kind = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "runtime_error"
                run.write({"kind": "error", "plan_index": entry["index"], "error": kind, "message": str(exc)[:500]})
                log(f"    {kind}: {str(exc)[:200]}")
                continue
            thermal = {"start": before, "end": environment()["thermal_state"]}
            (run.path / "engine" / f"{entry['index']:03d}.json").write_text(json.dumps(result) + "\n")
            for trial, measured in enumerate(result["trials"]):
                sample = {"kind": "sample", "plan_index": entry["index"], "engine": engine, "workload": workload.name,
                          "operating_point": op, "trial": trial, "warmup": measured["warmup"], "run_kind": "scored",
                          "token_times_ns": measured["token_times_ns"], "function_timings": [], "thermal": thermal}
                if result.get("phys_footprint_peak_bytes") is not None:
                    sample["peak_footprint_bytes"] = result["phys_footprint_peak_bytes"]
                run.write({**sample, "load_ns": result["load_ns"]} if trial == 0 else sample)
            trials = [workloads.trial_metrics(t["token_times_ns"], point[0])
                      for t in result["trials"] if not t["warmup"]]
            per_run[point].append({m: statistics.fmean(t[m] for t in trials) for m in trials[0]})
            log("    " + ", ".join(f"{m} {v:.1f}" for m, v in per_run[point][-1].items()))
        for point, run_statistics in per_run.items():
            for metric, unit, _ in workloads.METRICS:
                values = [r[metric] for r in run_statistics if metric in r]
                if values:
                    run.write({"kind": "result", "engine": engine, "workload": workload.name,
                               "operating_point": {"prompt_tokens": point[0], "generate_tokens": point[1]},
                               "metric": metric, "unit": unit, **stats.summarize(values)})
    return run, per_run


def add_command(subparsers):
    """Register `soliton bench --checkpoint <repo|dir> [--engine mlx/gpu] [--workload W1-short] [--runs N]`."""
    parser = subparsers.add_parser("bench", help="benchmark an engine on a workload, recording every sample")
    parser.add_argument("--engine", choices=sorted(ENGINES), default="mlx/gpu")
    parser.add_argument("--checkpoint", required=True, help="a Hugging Face repo or a local checkpoint directory")
    parser.add_argument("--revision", help="the checkpoint's revision (a Hugging Face commit)")
    parser.add_argument("--workload", choices=sorted(workloads.WORKLOADS), default="W1-short")
    parser.add_argument("--runs", type=int, help="runs, one process each (default: the workload's)")
    parser.add_argument("--seed", type=int, default=0, help="seed of run 0's random prompt (run i uses seed + i)")
    parser.add_argument("--store", type=pathlib.Path, default=pathlib.Path("harness/results"),
                        help="root of the results store (default: harness/results)")
    parser.set_defaults(handler=run_command)


def run_command(args):
    if args.runs is not None and args.runs < 1:
        print("error: --runs must be at least 1")
        return 2
    print(f"bench {args.engine} {args.checkpoint} {args.workload}")
    try:
        run, per_run = benchmark(args.engine, args.checkpoint, args.workload, runs=args.runs, revision=args.revision,
                                 seed=args.seed, root=args.store)
    except (hardware.HardwareError, store.StoreError, OSError) as exc:  # OSError: checkpoint downloads
        print(f"error: {exc}")
        return 1
    for point, run_statistics in per_run.items():
        if run_statistics:
            summary = stats.summarize([r["decode_tok_s"] for r in run_statistics])
            ttft = statistics.fmean(r["ttft_ms"] for r in run_statistics)
            print(f"{point[0]}/{point[1]}: decode {summary['mean']:.2f} tok/s (95% CI {summary['ci']['low']:.2f}–"
                  f"{summary['ci']['high']:.2f}, {summary['n_runs']} runs), TTFT {ttft:.0f} ms")
    print(f"records: {run.path / 'records.jsonl'}")
    return 0
