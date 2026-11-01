"""Device probes: formalized experiments that measure this machine and write its device profile.

Each probe module has NAME, EXPERIMENTS and run(rounds, fingerprint, log) returning a base.ProbeResult.
The runner writes the profile (schema soliton-profile v1), keeps each probe's raw samples beside it in
<profile>.samples/<probe>.json with their hashes under `probes`, and reports how every recorded result of
the probes' experiments compares with the new measurement.
"""
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import pathlib
import platform

from .. import hardware, schemas

MODULES = {"call-cost": "call_cost", "formats": "formats", "kv-pattern": "kv_pattern", "state-limits": "state_limits"}


class ProbeError(RuntimeError):
    """A probe run that cannot produce a valid device profile."""


def samples_dir(output):
    return output.with_name(output.stem + ".samples")


def base_profile(fingerprint):
    return {
        "format": "soliton-profile", "format_version": 1,
        "device": {"chip": fingerprint["chip"], "ne_cores": fingerprint["ne_cores"],
                   "ram_gb": round(fingerprint["memory_bytes"] / 2**30),
                   "os": f"{fingerprint['os_version']} ({fingerprint['os_build']})"},
        "backend": "coreml",
        "toolchain": {"coremltools": importlib.metadata.version("coremltools"), "python": platform.python_version()},
        "call_fixed_us": None, "bandwidth_gbps": None, "ne_min_weight_mb": None, "ne_max_function_mb": None,
        "state_limits": {"C1T_max_mb": None, "CT1_max_mb": None, "input_max_mb": None},
        "formats": {"exact_affine_overhead": None},
        "kv_pattern": {},
        "state_across_functions": None, "weights_shared_across_functions": None,
        "compile_limits": {"function_compile_s": None, "bundle_cold_load_s": None},
        "gated_delta": {"decode_us_per_layer": None, "prefill_us_per_token_layer": None},
        "probes": {},
    }


def write_samples(directory, result, fingerprint, rounds):
    body = {"probe": result.name, "experiments": result.experiments, "rounds": rounds, "fingerprint": fingerprint,
            "samples": result.samples, "checks": [dataclasses.asdict(c) for c in result.checks]}
    data = (json.dumps(body, indent=2, allow_nan=False) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{result.name}.json").write_bytes(data)
    return "sha256:" + hashlib.sha256(data).hexdigest()


def run(names, output, rounds=3, log=print, fingerprint=None, modules=None):
    """Run the named probes and write the profile; returns (results, profile)."""
    output = pathlib.Path(output)
    fingerprint = fingerprint or hardware.fingerprint()
    profile = base_profile(fingerprint)
    if output.exists():  # keep other probes' results when the machine and toolchain are unchanged
        existing = json.loads(output.read_text(encoding="utf-8"))
        if ({k: existing.get(k) for k in ("device", "toolchain")} == {k: profile[k] for k in ("device", "toolchain")}
                and schemas.first_error("soliton-profile", existing) is None):
            profile = existing
    results = []
    for name in names:
        module = (modules or {}).get(name) or importlib.import_module(f"{__name__}.{MODULES[name]}")
        log(f"probe {name} ({', '.join(module.EXPERIMENTS)})")
        result = module.run(rounds, fingerprint, log)
        profile.update(result.profile)
        digest = write_samples(samples_dir(output), result, fingerprint, rounds)
        profile["probes"].update({experiment: digest for experiment in result.experiments})
        results.append(result)
    error = schemas.first_error("soliton-profile", profile)
    if error is not None:
        raise ProbeError(f"the device profile would be invalid: {error}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return results, profile


def report(results, log=print):
    """Print each check; True if every recorded result was reproduced."""
    rows = [(r.name, c) for r in results for c in r.checks]
    width = max((len(c.quantity) for _, c in rows), default=0)
    for name, c in rows:
        verdict = c.verdict if c.verdict in ("reproduced", "info") else c.verdict.upper()
        log(f"{name:<13} {c.quantity:<{width}}  recorded {c.recorded!s:<11} measured {c.measured!s:<11} {verdict}"
            + (f"  ({c.note})" if c.note else ""))
    graded = [c.verdict for _, c in rows if c.verdict != "info"]
    log(f"reproduced {graded.count('reproduced')} of {len(graded)} recorded results ({graded.count('differs')} "
        f"differ, {graded.count('inconclusive')} inconclusive); {len(rows) - len(graded)} shown for information")
    return graded.count("reproduced") == len(graded)


def add_command(subparsers):
    """Register `soliton probe [--only ...] [-o device-profile.json] [--rounds N] [--check]`."""
    parser = subparsers.add_parser("probe", help="measure this machine and write its device profile")
    parser.add_argument("--only", help="comma-separated probes (default: all of " + ", ".join(MODULES) + ")")
    parser.add_argument("-o", "--output", type=pathlib.Path, default=pathlib.Path("device-profile.json"),
                        help="the profile to write (default: device-profile.json)")
    parser.add_argument("--rounds", type=int, default=3, help="timing rounds per configuration (default: 3)")
    parser.add_argument("--check", action="store_true", help="exit with status 1 unless every recorded result is "
                                                             "reproduced")
    parser.set_defaults(handler=run_command)


def run_command(args):
    names = args.only.split(",") if args.only else list(MODULES)
    unknown = sorted(set(names) - set(MODULES))
    if unknown or args.rounds < 1:
        print(f"error: unknown probes {', '.join(unknown)}" if unknown else "error: --rounds must be at least 1")
        return 2
    try:
        results, _ = run(names, args.output, args.rounds)
    except (ProbeError, hardware.HardwareError) as exc:
        print(f"error: {exc}")
        return 1
    reproduced = report(results)
    print(f"wrote {args.output} and its samples in {samples_dir(args.output)}")
    return 1 if args.check and not reproduced else 0
