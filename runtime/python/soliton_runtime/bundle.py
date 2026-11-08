"""The bundle reader (12-bundle.md, 11-runtime.md's `Bundle`): a `.soliton` directory's manifest, refused when its
format or version is not this reader's, a step program holds an op outside the vocabulary, a state has an unknown
kind, a pipeline an unknown driver, a state, step or pipeline a field the schema does not define for it, or the
backend's minimum macOS is newer than this one; and the bundle's content hash, computed as the bundle writer computes
it (every file but `reports/bench/`, `reports/verification.json` and Finder's `.DS_Store`, each path and digest in path
order, the manifest with its hash blanked)."""
import hashlib
import json
import pathlib
import platform
import re

FORMAT, VERSION = "soliton-bundle", 1
# The fields schema v1 defines for each step op, state kind and pipeline; any other makes the reader refuse the bundle.
STEP_FIELDS = {op: frozenset({"op", "in", "out", "attrs"}) for op in (
    "host.embedding_lookup", "host.row_mask", "host.conv_select", "host.decay_scale", "host.logits_merge",
    "host.sample")}
STEP_FIELDS |= {"predict": frozenset({"op", "function", "in", "out", "repeat", "states"}),
                "host.rope_tables": frozenset({"op", "partial_dims", "in", "out", "attrs"}),
                "host.make_mask": frozenset({"op", "kind", "in", "out", "attrs"}),
                "host.kv_store": frozenset({"op", "pattern", "in", "out", "attrs"})}
STATE_FIELDS = {"kv": frozenset({"kind", "layers", "shape_per_layer", "dtype", "buckets", "pattern", "names"}),
                "conv": frozenset({"kind", "layers", "shape_per_layer", "dtype", "update", "names"}),
                "recurrent": frozenset({"kind", "layers", "shape_per_layer", "dtype", "update", "decay", "scale",
                                        "names"})}
PIPELINE_FIELDS = frozenset({"name", "driver", "components", "host"})
HOST_FIELDS, ROPE_FIELDS = frozenset({"embedding", "rope"}), frozenset({"partial_dims", "theta"})
STEP_OPS, STATE_KINDS = frozenset(STEP_FIELDS), frozenset(STATE_FIELDS)
DRIVERS = frozenset({"autoregressive", "speculative"})   # ABI 2 adds `speculative` (ADR-048)
UNHASHED = ("reports/verification.json",)
CHUNK = 1 << 24


class BundleError(ValueError):
    """A bundle this runtime refuses, with the reason."""


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def content_hash(root):
    """The bundle's content hash, as the bundle writer computes it."""
    root, lines = pathlib.Path(root), []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != ".DS_Store"):
        rel = path.relative_to(root).as_posix()
        if rel in UNHASHED or rel.startswith("reports/bench/"):
            continue
        if rel == "manifest.json":
            manifest = {**json.loads(path.read_text()), "content_hash": ""}
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        else:
            digest = _digest(path)
        lines.append(f"{rel}\t{digest}\n")
    return "sha256:" + hashlib.sha256("".join(lines).encode()).hexdigest()


def _version(text):
    return tuple(int(n) for n in re.findall(r"\d+", text or "0"))


def refusals(manifest, os_version=None):
    """Why this runtime refuses a manifest, as messages (none when it reads it)."""
    out = []
    if manifest.get("format") != FORMAT or manifest.get("format_version") != VERSION:
        out.append(f"format {manifest.get('format')} {manifest.get('format_version')}, not {FORMAT} {VERSION}")
        return out
    needed = manifest.get("backend", {}).get("min_os", {}).get("macOS")
    running = os_version if os_version is not None else platform.mac_ver()[0]
    if needed and running and _version(running) < _version(needed):
        out.append(f"the bundle needs macOS {needed}; this is {running}")
    for c in manifest.get("components", []):
        for s in c.get("states", []):
            if s.get("kind") not in STATE_KINDS:
                out.append(f"component {c.get('name')}: unknown state kind {s.get('kind')}")
            elif extra := set(s) - STATE_FIELDS[s["kind"]]:
                out.append(f"component {c.get('name')}: a {s['kind']} state has unknown fields {_list(extra)}")
        for name, steps in c.get("step_programs", {}).items():
            for step in steps:
                if step.get("op") not in STEP_OPS:
                    out.append(f"component {c.get('name')}: step program {name} has unknown op {step.get('op')}")
                elif extra := set(step) - STEP_FIELDS[step["op"]]:
                    out.append(f"component {c.get('name')}: step program {name} has a {step['op']} step with "
                               f"unknown fields {_list(extra)}")
    for p in manifest.get("pipelines", []):
        if p.get("driver") not in DRIVERS:
            out.append(f"pipeline {p.get('name')}: unknown driver {p.get('driver')}")
        host = p.get("host", {})
        for where, value, fields in (("", p, PIPELINE_FIELDS), (" host", host, HOST_FIELDS),
                                     (" host rope", host.get("rope", {}), ROPE_FIELDS)):
            if extra := set(value) - fields:
                out.append(f"pipeline {p.get('name')}{where}: unknown fields {_list(extra)}")
    return out


def _list(names):
    return ", ".join(sorted(names))


class Bundle:
    """A bundle on disk, its manifest read and checked (`check_hash` re-hashes every file too)."""

    def __init__(self, path, check_hash=False, os_version=None):
        self.path = pathlib.Path(path)
        try:
            self.manifest = json.loads((self.path / "manifest.json").read_text())
        except (OSError, ValueError) as e:
            raise BundleError(f"{self.path}: no readable manifest ({e})") from None
        problems = refusals(self.manifest, os_version)
        if problems:
            raise BundleError(f"{self.path}: " + "; ".join(problems))
        if check_hash and content_hash(self.path) != self.manifest["content_hash"]:
            raise BundleError(f"{self.path}: its files do not match its content hash")

    def component(self, name="text"):
        found = [c for c in self.manifest["components"] if c["name"] == name]
        if not found:
            raise BundleError(f"{self.path}: no component {name}")
        return found[0]
