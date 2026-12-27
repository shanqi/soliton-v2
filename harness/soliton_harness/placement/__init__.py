"""Placement verification (`soliton placement`): where a model's functions actually run.

L1 (`plan`) reads Core ML's compute plan. L2 (`trace`) records the bench driver's signposted predictions with
Instruments three times: on CPU_AND_NE, and as controls on CPU_ONLY and CPU_AND_GPU, which check the
attribution itself. The evidence records go into a diagnostic run of the results store and the traces into
its traces/ folder; the verdict is computed from the records. A collection that fails leaves its run too, which
is never deleted: an error record in it says why it holds no evidence.
"""
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import re
import shutil
import subprocess
import tempfile

from .. import hardware, store
from . import evidence, trace

LEVELS = ("plan", "trace")
# compute units, engine id, control
RUNS = [("cpuAndNeuralEngine", "soliton/coreml/ne", None), ("cpuOnly", "soliton/coreml/cpu", "cpu_only"),
        ("cpuAndGPU", "soliton/coreml/gpu", "cpu_and_gpu")]
ENTITLEMENTS = pathlib.Path(__file__).resolve().parents[2] / "driver" / "diagnostic.entitlements"


class PlacementError(RuntimeError):
    """A placement run that could not collect its evidence."""


def package_hash(package):
    """SHA-256 over a model package's files, in path order."""
    digest = hashlib.sha256()
    for path in sorted(p for p in pathlib.Path(package).rglob("*") if p.is_file()):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _token(text, fallback):
    token = re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_") or fallback
    return token if token[0].isalpha() else "m" + token


def display_name(package, digest, function="main"):
    """soliton-<hash8>-<component>-<package>-<function>: a standalone model is component `model`; its function is
    `main` unless a function of a multifunction package is named."""
    return f"soliton-{digest[:8]}-model-{_token(pathlib.Path(package).stem, 'model')}-{_token(function, 'main')}"


def diagnostic_driver(directory):
    """A copy of the bench driver signed with get-task-allow, so that Core ML fills its event table."""
    copy = directory / "soliton-bench-driver-diagnostic"
    shutil.copy2(hardware.driver_path(), copy)
    proc = subprocess.run(["codesign", "-s", "-", "-f", "--entitlements", str(ENTITLEMENTS), str(copy)],
                          capture_output=True, text=True)
    if proc.returncode:
        raise PlacementError(f"codesign failed: {proc.stderr.strip()}")
    return copy


def predict_args(driver, compiled, *, units, name, calls_out, iterations, function=None):
    """The bench driver's `predict` command line: signposted predictions on zero inputs."""
    args = [driver, "predict", "--model", compiled, "--units", units, "--display-name", name,
            "--calls-out", calls_out, "--iterations", iterations]
    return args + (["--function", function] if function else [])


def planned_rows(compiled, function=None, units="cpuAndNeuralEngine"):
    """The compute plan of one function of a compiled model, from the bench driver: per operation, its preferred and
    supported devices and estimated cost. (coremltools reads only the plan of a package's default function.)"""
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "plan.json"
        hardware.command(str(hardware.driver_path()), "plan", "--model", str(compiled), "--units", units,
                         "--out", str(out), *(["--function", function] if function else []))
        rows = json.loads(out.read_text(encoding="utf-8"))
    # the driver omits a cost that Core ML does not estimate; planned_residency then counts operations
    return [dict(op=row["op"].split(".")[-1], preferred=row["preferred"], supported=row.get("supported", []),
                 cost=row.get("cost")) for row in rows]


def tree_digest(root):
    """sha256 over each file's path and digest in path order, Finder's `.DS_Store` aside: the compiled package a
    residency was planned for, which `soliton package` checks (`soliton.bundle.tree_digest` computes the same)."""
    root, lines = pathlib.Path(root), []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != ".DS_Store"):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        lines.append(f"{path.relative_to(root).as_posix()}\t{h.hexdigest()}\n")
    return "sha256:" + hashlib.sha256("".join(lines).encode()).hexdigest()


POLICY_UNITS = {"ne": "cpuAndNeuralEngine", "gpu": "cpuAndGPU", "cpu": "cpuOnly"}      # a compute policy's units
POLICY_ENGINES = {"ne": "neural_engine", "gpu": "gpu", "cpu": "cpu"}                    # and the device it means


def plan_directory(directory, log=print):
    """Every function's planned residency in a back end's output (`lowered/coreml/`: its `functions.json` and the
    compiled packages it names) as the residency file `soliton package` records in the bundle: {"format":
    "soliton-residency", "packages": {package: {"compiled_digest", "functions": {function: {device: share}}}}}, each
    package planned with the units its compute policy asks for (functions.json's `compute_policy`; the Neural Engine
    without one), as the runtime loads it. Nothing runs."""
    from ..probes import coreml

    directory = pathlib.Path(directory)
    index = json.loads((directory / "functions.json").read_text(encoding="utf-8"))
    packages = {}
    for package, info in sorted(index["packages"].items()):
        policy = info.get("compute_policy", "ne")
        planned = packages[package] = {"compiled_digest": tree_digest(directory / info["compiled"]), "functions": {},
                                       **({"compute_policy": policy} if policy != "ne" else {})}
        for function in info["functions"]:
            share = coreml.planned_residency(planned_rows(directory / info["compiled"], function,
                                                          POLICY_UNITS[policy]))
            planned["functions"][function] = share
            log(f"{package} {function}: {share}")
    return {"format": "soliton-residency", "format_version": 1, "packages": packages}


def traced_run(driver, compiled, name, units, iterations, folder, function=None):
    """Record one signposted run and attribute its trace; returns (observation, trace path)."""
    trace_path, calls_path = folder / f"{units}.trace", folder / f"{units}-calls.json"
    trace.record(trace_path, predict_args(driver, compiled, units=units, name=name, calls_out=calls_path,
                                          iterations=iterations, function=function))
    log = json.loads(calls_path.read_text(encoding="utf-8"))
    tables = {schema: trace.parse_table(trace.export(trace_path, schema)) for schema in trace.TABLES}
    numer, denom = log["timebase_numer"], log["timebase_denom"]
    calls = [(start * numer // denom, end * numer // denom) for start, end in log["calls"]]
    observation = evidence.observe(calls, tables["ane-hw-intervals"], tables["metal-gpu-intervals"],
                                   tables["coreml-os-signpost"], display_name=name, pid=log["pid"],
                                   to_ns=trace.clock(tables["time-info"]))
    return observation, trace_path


def collect(package, *, name, levels, iterations, folder, function=None, log=print):
    """Evidence records (without run_id and seq) for one model package, or one function of a multifunction
    package; traces are written to `folder`."""
    from ..probes import coreml  # imports Core ML tooling, so only when evidence is collected

    folder.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        compiled = coreml.compile_model(package, pathlib.Path(tmp) / "model.mlmodelc")
        if "plan" in levels:
            rows = planned_rows(compiled, function)
            if not rows:
                raise PlacementError(f"the compute plan of function {function or 'main'} has no operations")
            residency = coreml.planned_residency(rows)
            records.append(evidence.plan_record(residency, function=name))
            log(f"  plan: {', '.join(f'{k} {v:.1%}' for k, v in residency.items())}")
        if "trace" in levels:
            driver = diagnostic_driver(folder)
            for units, engine, control in RUNS:
                observation, path = traced_run(driver, compiled, name, units, iterations, folder, function)
                records.append(evidence.evidence_record(observation, engine=engine, function=name, control=control,
                                                        artifacts=[path.relative_to(folder.parent)]))
                log(f"  trace {units}: {observation.calls} calls, {observation.ne_intervals} Neural Engine intervals, "
                    f"{observation.gpu_intervals} GPU intervals, {observation.cpu_segments} CPU segments")
    return records


def hello(fingerprint, digest):
    return {"kind": "hello", "format": "soliton-record", "format_version": 1,
            "harness": importlib.metadata.version("soliton-harness"), "run_kind": "diagnostic",
            "engine": "soliton/coreml/ne", "bundle_hash": f"sha256:{digest}",
            "metrics": [{"name": "ne_share", "unit": "fraction", "direction": "maximize"}],
            "fingerprint": fingerprint,
            "toolchain": {"soliton": importlib.metadata.version("soliton-harness"),
                          "coremltools": importlib.metadata.version("coremltools"),
                          "python": platform.python_version()},
            "placement_summary": None}


def failure(exc):
    """The error record (without run_id and seq) of a collection that `exc` stopped."""
    return {"kind": "error", "error": "runtime_error", "message": (str(exc) or type(exc).__name__)[:500]}


def add_command(subparsers):
    """Register `soliton placement (<model.mlpackage> | --probe) [--function F] [--levels plan,trace]
    [--iterations N]`, `soliton placement --plan-all <lowered/coreml> --out <residency.json>`, and `soliton placement
    --ready` (whether --plan-all can run here)."""
    parser = subparsers.add_parser("placement", help="verify where a model's functions run")
    parser.add_argument("model", nargs="?", type=pathlib.Path, help="a Core ML model package (.mlpackage)")
    parser.add_argument("--probe", action="store_true", help="verify EXP-0013's probe model")
    parser.add_argument("--function", help="a function of a multifunction package (default: its main function)")
    parser.add_argument("--levels", default="plan,trace", help="evidence levels to collect (default: plan,trace)")
    parser.add_argument("--iterations", type=int, default=1000, help="predictions per traced run (default: 1000)")
    parser.add_argument("--store", type=pathlib.Path, default=pathlib.Path("harness/results"),
                        help="root of the results store (default: harness/results)")
    parser.add_argument("--plan-all", type=pathlib.Path, metavar="DIR",
                        help="plan every function of a back end's output (lowered/coreml) and write their residency "
                             "to --out, for soliton package")
    parser.add_argument("--out", type=pathlib.Path, help="the residency file --plan-all writes")
    parser.add_argument("--ready", action="store_true",
                        help="only check that --plan-all can run here (the bench driver is built), as soliton convert "
                             "does before its first stage")
    parser.set_defaults(handler=run_command)


def ready():
    """Why --plan-all cannot run here (it asks the bench driver for each function's plan), or None."""
    try:
        path = hardware.driver_path()
    except hardware.HardwareError as exc:
        return str(exc)
    return None if path.is_file() else f"no bench driver at {path}"


def run_command(args):
    if args.ready:
        if args.model is not None or args.probe or args.plan_all is not None:
            print("error: --ready checks the planner alone; give it nothing else")
            return 2
        if problem := ready():
            print(f"error: the planner cannot run here: {problem}")
            return 1
        print(f"the planner can run here: the bench driver at {hardware.driver_path()}")
        return 0
    if args.plan_all is not None:
        if args.out is None or not args.out.parent.is_dir():
            print("error: --plan-all takes --out, the residency file to write, in a folder that exists")
            return 2
        try:
            residency = plan_directory(args.plan_all)
            args.out.write_text(json.dumps(residency, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except (OSError, ValueError, KeyError, hardware.HardwareError) as exc:
            print(f"error: {exc}")
            return 1
        for policy, engine in POLICY_ENGINES.items():
            shares = [share for planned in residency["packages"].values() for share in planned["functions"].values()
                      if planned.get("compute_policy", "ne") == policy]
            if shares or policy == "ne":
                wholly = sum(share == {engine: 1.0} for share in shares)
                name = {"ne": "Neural Engine", "gpu": "GPU, as their component asks",
                        "cpu": "CPU, as their component asks"}[policy]
                print(f"{wholly} of {len(shares)} functions planned wholly on the {name}")
        print(f"wrote {args.out}")
        return 0
    levels = args.levels.split(",")
    if (args.model is None) == (not args.probe) or set(levels) - set(LEVELS) or args.iterations < 1:
        print("error: give a model package or --probe, levels from plan,trace, and --iterations of at least 1")
        return 2
    from ..probes import coreml

    run = None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            package = coreml.placement_probe(pathlib.Path(tmp)) if args.probe else args.model
            digest = package_hash(package)
            name = display_name(package, digest, args.function or "main")
            print(f"placement of {name}")
            run = store.Store(args.store).create_run(hello(hardware.fingerprint(), digest), None)
            with run:
                try:
                    collected = collect(package, name=name, levels=levels, iterations=args.iterations,
                                        folder=run.path / "traces", function=args.function)
                except Exception as exc:
                    run.write(failure(exc))  # the run stays, sealed: it says why it holds no evidence
                    raise
                records = [run.write(r) for r in collected]
    except (PlacementError, trace.TraceError, hardware.HardwareError, store.StoreError) as exc:
        print(f"error: {exc}")
        if run is not None:
            print(f"the run records the failure: {run.path / 'records.jsonl'}")
        return 1
    result, reasons = evidence.verdict(records)
    print(f"verdict: {result}")
    for reason in reasons:
        print(f"  {reason}")
    print(f"evidence: {run.path / 'records.jsonl'}")
    return 0 if result in ("ne_verified", "ne_planned") else 1
