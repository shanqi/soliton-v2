"""The family registry and the author stage (03-model-packages.md). A model package registers a Family under the
config.json `model_type` values it takes; resolve() finds a checkpoint's family, and author() checks the config
against the family's guards and returns its ModelSpec with the source, toolchain, overrides and markers recorded. A
family may also author components from checkpoints of their own (ExtraComponent; ADR-045's `mtp` drafter): each
such checkpoint passes the component's guards, which see the main checkpoint's config too, and its component records
its source, quantization, guards and config keys."""
import contextlib
import difflib
import hashlib
import json
import os
import pathlib
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version

from soliton.ir.weights import WeightStore

from .guards import Checkpoint, check_guards, keys_guard, record_keys
from .overrides import installed

REGISTRY = {}
CHUNK = 1 << 24
HUB_SNAPSHOT = re.compile(r"models--(?P<org>[^/]+?)--(?P<name>[^/]+)/snapshots/(?P<revision>[0-9a-f]{40})/?$")
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(eq=False)
class ExtraComponent:
    """A component a family authors from a checkpoint of its own. `build(config, checkpoint, main)` gives its
    Component and `guards(main)` its guards, given the main checkpoint's config (a drafter must match its model);
    `config_levels` as for a family; `quantization(config, checkpoint)` the quantization its loader applies; `tracing`
    its trace plan; `reference` the distribution of the stock definition its parity tests compare against (`mlx-vlm`),
    whose installed version source.json records."""
    name: str
    build: Callable
    guards: Callable
    config_levels: Callable
    quantization: Callable
    tracing: object | None = None
    reference: str | None = None

    def all_guards(self, main):
        return [*self.guards(main), keys_guard(self.config_levels)]


@dataclass(eq=False)
class Family:
    """A model package. `build_spec(config, checkpoint)` gives the ModelSpec's components, entry points, states and
    stages; `config_levels(config)` lists the config's levels with the keys each consumes and ignores;
    `host_files(directory)` names the tokenizer and chat-template files (FileNotFoundError when one is missing);
    `tracing` is the package's trace plan (soliton.trace.TracePlan); `embedding` is the checkpoint parameter the
    runtime's embedding lookup reads, which a bundle carries as host data; `components` maps a name to each
    ExtraComponent the family authors from a checkpoint of its own; `prepare(model, tensors)`, when the family has one,
    returns mlx-lm's loaded model with what it leaves out of the checkpoint's tensors ({name: array}, not read yet) put
    back. The guards, overrides and composite markers are
    the package's declarations."""
    name: str
    model_types: tuple
    mlx_module: str
    build_spec: Callable
    guards: list
    config_levels: Callable
    overrides: list = field(default_factory=list)
    markers: list = field(default_factory=list)
    host_files: Callable | None = None
    support: list = field(default_factory=list)
    tracing: object | None = None
    embedding: str | None = None
    components: dict = field(default_factory=dict)
    prepare: Callable | None = None

    def all_guards(self):
        return [*self.guards, keys_guard(self.config_levels)]

    def patched(self):
        """The overrides, then the markers, installed in the package's MLX module namespace."""
        return installed(*self.overrides, *(m.override() for m in self.markers))


class UnknownFamily(LookupError):
    pass


def register(family):
    for model_type in family.model_types:
        if REGISTRY.get(model_type, family) is not family:
            raise ValueError(f"model_type {model_type} is registered by {REGISTRY[model_type].name}")
        REGISTRY[model_type] = family
    return family


def families():
    return sorted(set(REGISTRY.values()), key=lambda f: f.name)


def resolve(config):
    model_type = config.get("model_type")
    if model_type not in REGISTRY:
        close = difflib.get_close_matches(str(model_type), REGISTRY, n=3, cutoff=0.4)
        hint = f"; closest registered: {', '.join(close)}" if close else ""
        raise UnknownFamily(f"no model package for model_type {model_type!r}{hint}. Adding a model is a model "
                            "package under compiler/soliton/models/ (03-model-packages.md; the add-a-model skill)")
    return REGISTRY[model_type]


def source_of(directory, config_bytes):
    """The checkpoint's repo and revision (from a Hugging Face cache snapshot path) and its config's hash."""
    m = HUB_SNAPSHOT.search(pathlib.Path(directory).resolve().as_posix())
    repo, revision = (f"{m['org']}/{m['name']}", m["revision"]) if m else (str(directory), None)
    return {"repo": repo, "revision": revision, "config_sha256": "sha256:" + hashlib.sha256(config_bytes).hexdigest()}


def installed_version(dist):
    """A distribution's installed version, or None."""
    with contextlib.suppress(PackageNotFoundError):
        return version(dist)
    return None


def toolchain():
    return {name: installed_version(dist) or "0.0.0" for name, dist in (("soliton", "soliton"), ("mlx", "mlx"),
                                                                        ("mlx_lm", "mlx-lm"))}


def read_checkpoint(directory):
    """The checkpoint's file names and its safetensors headers (no tensor data is read)."""
    d = pathlib.Path(directory)
    files = frozenset(p.name for p in d.iterdir() if p.is_file())
    if not any(name.endswith(".safetensors") for name in files):
        return Checkpoint(files)
    return Checkpoint(files, {name: (t[1], t[2]) for name, t in WeightStore(d).tensors.items()})


def read_config(directory):
    """config.json's bytes and object; ValueError when it is not a JSON object."""
    path = pathlib.Path(directory) / "config.json"
    data = path.read_bytes()
    config = json.loads(data)
    if not isinstance(config, dict):
        raise ValueError(f"{path} holds a JSON {type(config).__name__}, not an object")
    return data, config


def extra_component(family, name, directory, main):
    """Component `name` of `family` authored from the checkpoint in `directory`, against the main checkpoint's config
    `main`: its guards passed, its source, quantization, guards and config keys recorded. ValueError when the family
    authors no such component; GuardError when its guards refuse the checkpoint."""
    if name not in family.components:
        known = ", ".join(sorted(family.components)) or "none"
        raise ValueError(f"the {family.name} model package authors no component {name!r} from a checkpoint of its own "
                         f"(it has: {known})")
    extra, directory = family.components[name], pathlib.Path(directory)
    config_bytes, config = read_config(directory)
    checkpoint = read_checkpoint(directory)
    passed = check_guards(f"{family.name} {name}", extra.all_guards(main), config, checkpoint)
    component = extra.build(config, checkpoint, main)
    component.source, component.guards = source_of(directory, config_bytes), passed
    component.quantization = extra.quantization(config, checkpoint)
    component.config_keys = record_keys(extra.config_levels, config)
    return component


def verifying(spec, rows):
    """`spec` with `rows` rows a verify call, a token and rows − 1 drafts, in place of its family's number: those of its
    `verify` entry points, and of the `extend` ones that take a verify call's rows (as many as it, not one that takes
    the last of them alone). ValueError when it has no verify entry point, or for fewer than two rows."""
    entries = [e for c in spec.components for e in c.entry_points]
    own = {e.seq_len for e in entries if e.name == "verify"}
    if not own:
        raise ValueError(f"the {spec.family} model package has no verify entry point to give {rows} rows")
    if rows < 2:
        raise ValueError(f"a verify call takes a token and at least one draft: 2 rows or more, not {rows}")
    for e in entries:
        if e.name in ("verify", "extend") and e.seq_len in own:
            e.seq_len = rows
    return spec


def verify_rows(authored):
    """The rows a verify call takes in the spec at `authored` (authored/spec.json), to author its checkpoint again as it
    was; None when it has no verify entry point."""
    components = json.loads(pathlib.Path(authored).read_text())["components"]
    return next((e["seq_len"] for c in components for e in c["entry_points"] if e["name"] == "verify"), None)


def author(directory, family=None, components=None, verify=None):
    """The ModelSpec of the checkpoint in `directory`, with a component for each of `components` ({name: directory of
    its own checkpoint}) and `verify` rows a verify call (verifying; None for the family's own number); GuardError when
    the family refuses a checkpoint, ValueError when a config.json is not a JSON object, the family authors no such
    component or its verify call cannot take such rows."""
    directory = pathlib.Path(directory)
    config_bytes, config = read_config(directory)
    family = family or resolve(config)
    checkpoint = read_checkpoint(directory)
    passed = check_guards(family.name, family.all_guards(), config, checkpoint)
    spec = family.build_spec(config, checkpoint)
    spec.source, spec.toolchain = source_of(directory, config_bytes), toolchain()
    spec.overrides = [o.declaration() for o in family.overrides]
    spec.markers = [m.declaration() for m in family.markers]
    spec.guards = passed
    spec.config_keys = record_keys(family.config_levels, config)
    spec.components += [extra_component(family, name, d, config) for name, d in sorted((components or {}).items())]
    return spec if verify is None else verifying(spec, verify)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def file_digest(path):
    """A file's sha256: a Hugging Face cache stores each large file as a blob named by its sha256, so a snapshot's
    link to such a blob (the first hop: the blob may link on into a shared store) gives it without reading the file."""
    path = pathlib.Path(path)
    if path.is_symlink():
        first = pathlib.Path(os.readlink(path))
        if first.parent.name == "blobs" and SHA256.fullmatch(first.name):
            return "sha256:" + first.name
    return sha256_file(path)


def license_of(directory):
    """The license in the model card's front matter (README.md), or None."""
    card = pathlib.Path(directory) / "README.md"
    lines = card.read_text(encoding="utf-8", errors="replace").splitlines() if card.is_file() else []
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("license:"):
            return line.split(":", 1)[1].strip() or None
    return None


def files_of(directory):
    """Each file of a checkpoint directory with its size and sha256."""
    return {p.name: {"bytes": p.stat().st_size, "sha256": file_digest(p)}
            for p in sorted(pathlib.Path(directory).iterdir()) if p.is_file()}


def write_authored(directory, work, family=None, components=None, verify=None):
    """Stage 1's artifacts in work/authored/ (02-workflow.md): spec.json; overrides.json, each override and marker
    with its target, reason and parity test; source.json, the checkpoint's repo, revision, file hashes, host files,
    license and MLX definition, and under `components` the same for each component authored from a checkpoint of its
    own (`components`, {name: directory}). `verify` as author() takes it; the spec's entry points record it. Returns
    the ModelSpec; FileNotFoundError when a host file is missing.
    authored/ is built aside and replaces the old one only when the whole stage succeeds, as traced/ and lowered/
    are: a checkpoint that cannot be hashed leaves the old spec.json beside the old source.json, never a new one
    beside a stale one."""
    directory, work = pathlib.Path(directory), pathlib.Path(work)
    family = family or resolve(read_config(directory)[1])
    spec = author(directory, family, components, verify)
    host = family.host_files(directory) if family.host_files else {}
    out, partial = work / "authored", work / "authored.partial"
    shutil.rmtree(partial, ignore_errors=True)
    try:
        partial.mkdir(parents=True)
        (partial / "spec.json").write_text(spec.dumps())
        changes = [*family.overrides, *(m.override() for m in family.markers)]
        (partial / "overrides.json").write_text(json.dumps(
            [{"name": o.name, "target": f"{o.module.__name__}.{o.attribute}", "reason": o.reason,
              "parity_test": o.parity_test} for o in changes], indent=2) + "\n")
        own = {}
        for c in (c for c in spec.components if c.source is not None):
            reference = family.components[c.name].reference
            own[c.name] = {**c.source, "files": files_of(components[c.name]),
                           "license": license_of(components[c.name]), "mlx_module": c.mlx_module,
                           **({"reference": {reference: installed_version(reference)}} if reference else {})}
        (partial / "source.json").write_text(json.dumps(
            {**spec.source, "files": files_of(directory), "host": host, "license": license_of(directory),
             "mlx_module": family.mlx_module, "mlx_lm": spec.toolchain["mlx_lm"],
             **({"components": own} if own else {})}, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    old = work / "authored.old"
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    partial.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    return spec
