"""The Soliton engines: a bundle run by the native bench driver (`soliton-bench-driver run`), which reaches the
runtime only through its C ABI, one process per run.

`soliton/coreml/ne` runs the bundle with Core ML's cpuAndNeuralEngine units, `soliton/coreml/cpu` with cpuOnly (a
placement control). `soliton/coreml/gpu` needs units the C ABI v1 does not offer, so the harness refuses it. The
bundle is read here through the runtime's bundle reader, which refuses what the runtime would refuse. describe()
also hashes the bundle's files against its content hash, once for a bench, so the hash a bench records is the hash of
the files that were there before its first run. The driver does not hash them again at each open (that would add the
hashing of every file to every run), so a bundle changed while a bench runs is not found.
"""
import dataclasses
import pathlib

from soliton_runtime import binding
from soliton_runtime import bundle as bundles

from .. import hardware

UNITS = {"soliton/coreml/ne": "cpuAndNeuralEngine", "soliton/coreml/cpu": "cpuOnly"}
ABI_VERSION = binding.ABI_VERSION  # the C ABI the driver links (it refuses any other)


class BundleRefused(ValueError):
    """A bundle this engine cannot run as asked."""


@dataclasses.dataclass(frozen=True)
class BundleInfo:
    path: pathlib.Path
    content_hash: str
    vocab: int
    buckets: tuple          # the KV capacities a session can take, smallest first
    source: str | None      # the checkpoint it was converted from: a Hugging Face repo or a path
    revision: str | None
    placement: dict | None  # placement_summary for hello records, from the declared and planned residency


def describe(path, verify_hash=True):
    """The facts about a bundle that a bench plan needs, its manifest read and checked by the runtime's reader and,
    unless `verify_hash` is False, every file re-hashed against its content hash (slow for a large bundle, so a bench
    describes its bundle once). BundleRefused for a bundle the reader refuses or whose files are not the ones its
    hash names."""
    try:
        bundle = bundles.Bundle(path, check_hash=verify_hash)
        text = bundle.component("text")
    except bundles.BundleError as exc:
        raise BundleRefused(str(exc)) from None
    except OSError as exc:                      # a file that cannot be read while hashing
        raise BundleRefused(f"{path}: {exc}") from None
    manifest = bundle.manifest
    buckets = sorted({b for s in text["states"] if s["kind"] == "kv" for b in s.get("buckets", [])})
    model = manifest.get("model", {})
    return BundleInfo(path=pathlib.Path(path), content_hash=manifest["content_hash"], vocab=int(text["dims"]["vocab"]),
                      buckets=tuple(buckets), source=model.get("source"), revision=model.get("revision"),
                      placement=placement_summary(manifest, text))


def placement_summary(manifest, component):
    """The placement verdict the bundle itself supports, without traces: L0 (its declared compute policy) and L1 (each
    function's planned residency, from the compute plan the harness measured when the bundle was packaged). Every
    function planned wholly on the Neural Engine under a Neural Engine policy is `ne_planned`; anything else
    `mixed`; a bundle without planned residency is `unverifiable` at L0 alone. Never `ne_verified`: that needs
    traces (soliton placement)."""
    policy = component.get("compute_policy")
    shares = [f.get("planned_residency") for f in component.get("functions", [])]
    if not shares or any(s is None for s in shares):
        return {"verdict": "unverifiable", "levels": ["L0"]}
    on_ne = all(abs(s.get("neural_engine", 0.0) - 1.0) < 1e-9 for s in shares)
    return {"verdict": "ne_planned" if policy == "ne" and on_ne else "mixed", "levels": ["L0", "L1"]}


def capacity_for(info, positions, capacity=None):
    """The KV capacity a run of `positions` positions takes: `capacity` if given (one of the bundle's buckets), else the
    smallest bucket that holds them. A bundle without KV caches takes no capacity (None)."""
    if not info.buckets:
        return None
    if capacity is not None:
        if capacity not in info.buckets:
            raise BundleRefused(f"capacity {capacity} is not one of the bundle's KV buckets {list(info.buckets)}")
        if positions > capacity:
            raise BundleRefused(f"{positions} positions do not fit the KV capacity {capacity}")
        return capacity
    fitting = [b for b in info.buckets if b >= positions]
    if not fitting:
        raise BundleRefused(f"{positions} positions pass the bundle's largest KV bucket {info.buckets[-1]}")
    return fitting[0]


def command(engine, info, point, workload, prompt_file, kv_buffers="surface", capacity=None, driver=None):
    """The driver's argv for one run of `workload` at operating point `point` = (prompt tokens, generated)."""
    if engine not in UNITS:
        raise BundleRefused(f"{engine} is not an engine the C ABI v1 runs (it offers {', '.join(sorted(UNITS))})")
    prompt, generate = point
    # the prompt's tokens and every generated one but the last are written into the caches
    capacity = capacity_for(info, prompt + generate - 1, capacity)
    argv = [str(driver or hardware.driver_path()), "run", "--bundle", str(pathlib.Path(info.path).absolute()),
            "--prompt-file", str(pathlib.Path(prompt_file).absolute()), "--generate", str(generate),
            "--trials", str(workload.trials), "--warmup", str(workload.warmup), "--units", UNITS[engine],
            "--kv", kv_buffers]
    if capacity is not None:
        argv += ["--capacity", str(capacity)]
    return argv
