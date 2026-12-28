"""The bundle reader (12-bundle.md, 11-runtime.md's `Bundle`): a `.soliton` directory's manifest, refused when its
format or version is not this reader's, a step program holds an op outside the vocabulary, a state has an unknown
kind, a pipeline an unknown driver, a state, step or pipeline a field the schema does not define for it, or the
backend's minimum macOS is newer than this one, or a path it names leaves the bundle (an absolute path, a `..`, or a
symbolic link on the way); and the bundle's content hash, computed as the bundle writer computes it (every file but
`reports/bench/`, `reports/verification.json` and Finder's `.DS_Store`, each path and digest in path order, the
manifest with its hash blanked). A bundle holds directories and regular files only: the hash refuses one that holds a
symbolic link or any other kind of file, which it could not cover."""
import hashlib
import json
import os
import pathlib
import platform
import re

FORMAT, VERSION = "soliton-bundle", 1
# The fields schema v1 defines for each step op, state kind and pipeline; any other makes the reader refuse the bundle.
STEP_FIELDS = {op: frozenset({"op", "in", "out", "attrs"}) for op in (
    "host.kv_window", "host.row_mask", "host.conv_select", "host.decay_scale", "host.logits_merge", "host.sample")}
STEP_FIELDS |= {**dict.fromkeys(("host.embedding_lookup", "host.image_patches", "host.cluster_sample"),
                                frozenset({"op", "table", "in", "out", "attrs"})),
                "predict": frozenset({"op", "function", "in", "out", "repeat", "states"}),
                "host.rope_tables": frozenset({"op", "partial_dims", "in", "out", "attrs"}),
                "host.make_mask": frozenset({"op", "kind", "in", "out", "attrs"}),
                "host.kv_store": frozenset({"op", "pattern", "in", "out", "attrs"})}
STATE_FIELDS = {"kv": frozenset({"kind", "layers", "shape_per_layer", "dtype", "buckets", "pattern", "names",
                                 "owner"}),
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


def files(root):
    """A bundle's files as (relative path, path), in path order (part by part, as pathlib orders paths), without
    Finder's `.DS_Store`. BundleError for a symbolic link, to a file or a directory, and for anything else that is
    neither a directory nor a regular file: a hash of the bundle's files would not cover what a reader finds there."""
    root, found = pathlib.Path(root), []

    def walk(directory, parts):
        with os.scandir(directory) as entries:
            for entry in entries:
                rel = (*parts, entry.name)
                if entry.is_symlink():
                    raise BundleError(f"{root}: {'/'.join(rel)} is a symbolic link; a bundle holds only directories "
                                      "and regular files")
                if entry.is_dir(follow_symlinks=False):
                    walk(entry.path, rel)
                elif not entry.is_file(follow_symlinks=False):
                    raise BundleError(f"{root}: {'/'.join(rel)} is neither a directory nor a regular file")
                elif entry.name != ".DS_Store":
                    found.append((rel, pathlib.Path(entry.path)))

    walk(root, ())
    return [("/".join(rel), path) for rel, path in sorted(found)]


def content_hash(root):
    """The bundle's content hash, as the bundle writer computes it."""
    lines = []
    for rel, path in files(root):
        if rel in UNHASHED or rel.startswith("reports/bench/"):
            continue
        if rel == "manifest.json":
            manifest = {**json.loads(path.read_text()), "content_hash": ""}
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        else:
            digest = _digest(path)
        lines.append(f"{rel}\t{digest}\n")
    return "sha256:" + hashlib.sha256("".join(lines).encode()).hexdigest()


def inside(root, rel, what):
    """The path `rel` of a bundle at `root`, as the manifest names it for `what`. BundleError unless it stays inside
    the bundle: a relative path without `..`, no part of it a symbolic link, and its resolved path under the
    bundle's."""
    root = pathlib.Path(root)
    if not isinstance(rel, str) or not rel:
        raise BundleError(f"{root}: {what} names no path ({rel!r})")
    parts = pathlib.PurePosixPath(rel).parts
    if rel.startswith("/") or ".." in parts or "\x00" in rel:
        raise BundleError(f"{root}: {what} names {rel}, which leaves the bundle")
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise BundleError(f"{root}: {what} names {rel}, which passes the symbolic link "
                              f"{path.relative_to(root).as_posix()}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise BundleError(f"{root}: {what} names {rel}, which leaves the bundle")
    return path


def named_paths(manifest):
    """Every path a manifest names, as (what names it, the path): each function's package, each table its lookups
    name, each pipeline's host embedding and the fidelity's encodings."""
    out = []
    fidelity = manifest.get("fidelity")
    if isinstance(fidelity, dict) and "encodings" in fidelity:
        out.append(("the fidelity's encodings", fidelity["encodings"]))
    for c in manifest.get("components", []):
        for f in c.get("functions", []):
            out.append((f"component {c.get('name')}: function {f.get('name')}", f.get("package")))
        out += [(f"component {c.get('name')}: a lookup", table) for table in tables(c)]
    for p in manifest.get("pipelines", []):
        host = p.get("host", {})
        if "embedding" in host:
            out.append((f"pipeline {p.get('name')}", host["embedding"]))
    return out


def tables(component):
    """The tables a component's `host.embedding_lookup` steps name, the positions a `host.image_patches` step reads and
    the clusters of a `host.cluster_sample` step, each once, in order. A lookup without one reads the
    pipeline's embedding; one that scales its rows or takes some of their columns names its table, so that a reader
    that knows neither refuses the step."""
    steps = (s for program in component.get("step_programs", {}).values() for s in program)
    return list(dict.fromkeys(s["table"] for s in steps if "table" in s))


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
    """A bundle on disk, its manifest read and checked, every path it names inside the bundle (`check_hash` re-hashes
    every file too, and refuses a bundle that holds a symbolic link)."""

    def __init__(self, path, check_hash=False, os_version=None):
        self.path = pathlib.Path(path)
        try:
            self.manifest = json.loads((self.path / "manifest.json").read_text())
        except (OSError, ValueError) as e:
            raise BundleError(f"{self.path}: no readable manifest ({e})") from None
        if not isinstance(self.manifest, dict):
            raise BundleError(f"{self.path}: the manifest is not a JSON object")
        problems = refusals(self.manifest, os_version)
        if problems:
            raise BundleError(f"{self.path}: " + "; ".join(problems))
        for what, rel in named_paths(self.manifest):
            inside(self.path, rel, what)
        if check_hash and content_hash(self.path) != self.manifest.get("content_hash"):
            raise BundleError(f"{self.path}: its files do not match its content hash")

    def inside(self, rel, what):
        """The path `rel` of the bundle, checked as inside() checks it."""
        return inside(self.path, rel, what)

    def component(self, name="text"):
        found = [c for c in self.manifest["components"] if c["name"] == name]
        if not found:
            raise BundleError(f"{self.path}: no component {name}")
        return found[0]
