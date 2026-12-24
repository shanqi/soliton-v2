"""The bundle forms of `soliton eval` and their reports (schemas/soliton-eval-report.v1.schema.json).

Each command reads the bundle's manifest, builds or reads its reference entries (refs.py; the reference runs in its
own process and has exited before the bundle loads), runs the bundle through the runtime under the memory guard,
judges the gates of its fidelity mode (gates.py) and writes one report, checked against the schema first, to
<store>/eval/<UTC time>-<command>-<bundle hash>.json, with every measured sample beside it in a .samples.json. The
report names the fidelity mode whose gates it judged. The exit status is 0 when every gate passes, 1 when one fails or
was not evaluated, 2 when the evaluation could not run (a bundle whose mode has no gates among them).
"""
import datetime
import importlib.metadata
import json
import pathlib
import subprocess
import traceback

from .. import hardware, records, schemas
from . import documents, long, metrics, oracles, parity, refs, runner

FORMAT = "soliton-eval-report"
COMMANDS = {"parity": parity, "oracles": oracles, "long": long}
TOOL_TIMEOUT_S = 120


class ReportError(ValueError):
    """A report that cannot be written as the schema requires."""


def dataset_name(entry):
    found = entry.meta.get("dataset", {}).get("name")
    return found or entry.meta["key"]["dataset"].split("/", 1)[-1].split("@", 1)[0]


def reference_section(found):
    """The report's `reference` for its entries: one checkpoint and MLX version, each entry built in reference mode
    (TF32 off and the matmul check passed), the datasets and protocols named together when there are several."""
    for e in found:
        tf32 = e.meta["settings"]["tf32"]
        if tf32.get("MLX_ENABLE_TF32") != "0" or tf32["matmul_error"] > tf32["limit"]:
            raise ReportError(f"{e.folder} was not built in reference mode: TF32 was not off")
    if len({(e.meta["key"]["checkpoint_hash"], e.meta["key"]["mlx"]) for e in found}) != 1:
        raise ReportError("the entries do not share one checkpoint and MLX version")
    first = found[0]
    revision = first.meta["checkpoint"].get("snapshot") or first.meta["checkpoint"].get("revision")
    protocols = [e.meta["key"]["protocol"] for e in found]
    return {"checkpoint": first.meta["checkpoint"]["name"],
            "revision": revision if revision and refs.COMMIT.match(revision) else None,
            "mlx": first.meta["key"]["mlx"], "mode": "reference",
            "device": "gpu" if "gpu" in first.meta["settings"]["device"] else "cpu", "tf32": False,
            "dataset": {"name": "+".join(dataset_name(e) for e in found),
                        "revision": "+".join(e.meta["key"]["dataset"] for e in found)},
            "protocol_sha256": protocols[0] if len(protocols) == 1 else refs.sha256(protocols)}


def validate(report):
    try:
        records.check_finite(report)
    except records.RecordError as exc:
        raise ReportError(str(exc)) from None
    error = schemas.first_error(FORMAT, report)
    if error is not None:
        raise ReportError(f"the report breaks its schema: {error}")
    return report


def build(command, bundle, found, fingerprint, gate_list, section, run=None):
    """The report of `command`; `run` names the runtime and compute units the bundle ran on (every command but
    `refs`, which runs none). It names the bundle's fidelity mode, whose gates `gate_list` holds, and passes only when
    every gate did: a gate that was not evaluated has not, and a command that judges a bundle (every one but `refs`)
    does not pass on no gates at all."""
    report = {"format": FORMAT, "format_version": 1, "command": command, "bundle_hash": bundle.content_hash,
              "fidelity_mode": bundle.mode, "harness": importlib.metadata.version("soliton-harness"),
              "reference": reference_section(found), "fingerprint": fingerprint}
    if run is not None:
        report["run"] = run
    judged = bool(gate_list) or command == "refs"
    report |= {"gates": gate_list, "passed": judged and all(g["passed"] for g in gate_list), command: section}
    return validate(report)


def write(root, report, samples, now=None):
    """The report (and its samples) under <root>/eval/; returns the report's path."""
    now = now or datetime.datetime.now(datetime.UTC)
    folder = pathlib.Path(root) / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{now:%Y%m%dT%H%M%S.%fZ}-{report['command']}-{report['bundle_hash'][len('sha256:'):][:12]}"
    path = folder / f"{stem}.json"
    if samples is not None:
        (folder / f"{stem}.samples.json").write_text(
            json.dumps(metrics.json_safe(samples), ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path


def jobs_for(command, bundle, args):
    """The reference entries a command reads: (dataset, protocol) pairs."""
    if command == "parity":
        return [parity.reference_job(bundle, args.dataset or parity.DATASET, args.positions, args.boundary_positions)]
    if command == "long":
        return [long.reference_job(bundle, args.dataset or long.DATASET, args.positions, args.max_position)]
    if command == "oracles":
        return oracles.reference_jobs(bundle, args.positions, args.boundary_positions)
    jobs = [parity.reference_job(bundle, args.dataset or parity.DATASET, args.positions, args.boundary_positions)]
    jobs += oracles.reference_jobs(bundle, args.positions, args.boundary_positions)
    if getattr(args, "max_position", None) is not None:
        jobs.append(long.reference_job(bundle, long.DATASET, None, args.max_position))
    unique = {}
    for data, protocol in jobs:
        unique.setdefault((data.revision, refs.sha256(protocol)), (data, protocol))
    return list(unique.values())


def run_command(args, command, fingerprint=None, guard=None, log=print):
    """`soliton eval <command> <bundle>`: the reference entries, the run, the gates and the report."""
    try:
        bundle = runner.Bundle.read(args.target)
        check_inputs = getattr(COMMANDS.get(command), "check_inputs", None)
        if check_inputs is not None:          # inputs of the command's own, checked before anything is built or run
            check_inputs(bundle, args)
        checkpoint, revision = refs.bundle_source(bundle.manifest, args.reference, args.revision)
        log(f"eval {command} {bundle.path}: {bundle.mode} bundle {bundle.content_hash[:19]}…, reference {checkpoint}"
            + (f" at {revision}" if revision else ""))
        found = []
        for data, protocol in jobs_for(command, bundle, args):
            e = refs.entry(checkpoint, revision=revision, data=data, protocol_value=protocol, root=args.store)
            found.append(e)
            log(f"reference {'built' if e.built else 'cached'}: {e.folder} ({data.name}, "
                f"{len(e.meta['prompts'])} texts, {e.meta['logprobs']['shape'][1]} positions each)")
        fingerprint = fingerprint or hardware.fingerprint(timeout_s=TOOL_TIMEOUT_S)
        samples, how = None, None
        if command == "refs":
            gate_list, section = [], {"entries": refs.report_entries(found, args.store)}
        else:
            how = {"runtime": args.runtime, "units": args.units}
            with runner.Runner(bundle, args.runtime, args.units, guard or runner.Guard()) as run:
                section, gate_list, samples = COMMANDS[command].measure(bundle, found, run, args, log)
        report = build(command, bundle, found, fingerprint, gate_list, section, how)
        path = write(args.store, report, samples)
    except (refs.RefsError, runner.RunError, ReportError, hardware.HardwareError, documents.DatasetError,
            subprocess.TimeoutExpired, OSError) as exc:
        print(f"error: {exc}")
        return 2
    except Exception as exc:  # anything else: no report, and never the status of a failed gate
        traceback.print_exc()
        print(f"error: the evaluation stopped unexpectedly: {exc!r}")
        return 2
    for g in report["gates"]:
        value = "none" if g["value"] is None else f"{g['value']:.6g}"
        outcome = "pass" if g["passed"] else "NOT EVALUATED" if g.get("evaluated") is False else "FAIL"
        log(f"  {outcome}  {g['name']} = {value} ({g['op']} {g['threshold']:g})")
    log(f"{'passed' if report['passed'] else 'FAILED'}: {path}")
    return 0 if report["passed"] else 1
