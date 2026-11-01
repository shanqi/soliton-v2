"""The family registry and the author stage (03-model-packages.md). A model package registers a Family under the
config.json `model_type` values it takes; resolve() finds a checkpoint's family, and author() checks the config
against the family's guards and returns its ModelSpec with the source, toolchain, overrides and markers recorded."""
import contextlib
import difflib
import hashlib
import json
import pathlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version

from .guards import ConfigKeys, check_guards
from .overrides import installed

REGISTRY = {}
CHUNK = 1 << 24
HUB_SNAPSHOT = re.compile(r"models--(?P<org>[^/]+?)--(?P<name>[^/]+)/snapshots/(?P<revision>[0-9a-f]{40})/?$")


@dataclass(eq=False)
class Family:
    """A model package: `build_spec(config)` gives the ModelSpec's components, entry points, states and stages; the
    guards, overrides and composite markers are the package's declarations."""
    name: str
    model_types: tuple
    mlx_module: str
    build_spec: Callable
    guards: list
    keys: ConfigKeys
    keys_of: Callable
    overrides: list = field(default_factory=list)
    markers: list = field(default_factory=list)
    support: list = field(default_factory=list)

    def all_guards(self):
        return [*self.guards, self.keys.guard(self.keys_of)]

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
                            "package under compiler/soliton/models/ (03-model-packages.md)")
    return REGISTRY[model_type]


def source_of(directory, config_bytes):
    """The checkpoint's repo and revision (from a Hugging Face cache snapshot path) and its config's hash."""
    m = HUB_SNAPSHOT.search(pathlib.Path(directory).resolve().as_posix())
    repo, revision = (f"{m['org']}/{m['name']}", m["revision"]) if m else (str(directory), None)
    return {"repo": repo, "revision": revision, "config_sha256": "sha256:" + hashlib.sha256(config_bytes).hexdigest()}


def toolchain():
    def v(dist):
        with contextlib.suppress(PackageNotFoundError):
            return version(dist)
        return "0.0.0"
    return {"soliton": v("soliton"), "mlx": v("mlx"), "mlx_lm": v("mlx-lm")}


def author(directory, family=None):
    """The ModelSpec of the checkpoint in `directory`; GuardError when the family refuses it."""
    config_bytes = (pathlib.Path(directory) / "config.json").read_bytes()
    config = json.loads(config_bytes)
    family = family or resolve(config)
    passed = check_guards(family.name, family.all_guards(), config)
    spec = family.build_spec(config)
    spec.source, spec.toolchain = source_of(directory, config_bytes), toolchain()
    spec.overrides = [o.declaration() for o in family.overrides]
    spec.markers = [m.declaration() for m in family.markers]
    spec.guards = passed
    spec.config_keys = family.keys.record(family.keys_of(config))
    return spec


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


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


def write_authored(directory, work, family=None):
    """Stage 1's artifacts in work/authored/ (02-workflow.md): spec.json; overrides.json, each override and marker
    with its target, reason and parity test; source.json, the checkpoint's repo, revision, file hashes, license and
    MLX definition. Returns the ModelSpec."""
    directory, out = pathlib.Path(directory), pathlib.Path(work) / "authored"
    family = family or resolve(json.loads((directory / "config.json").read_bytes()))
    spec = author(directory, family)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(spec.dumps())
    changes = [*family.overrides, *(m.override() for m in family.markers)]
    (out / "overrides.json").write_text(json.dumps(
        [{"name": o.name, "target": f"{o.module.__name__}.{o.attribute}", "reason": o.reason,
          "parity_test": o.parity_test} for o in changes], indent=2) + "\n")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
             for p in sorted(directory.iterdir()) if p.is_file()}
    (out / "source.json").write_text(json.dumps(
        {**spec.source, "files": files, "license": license_of(directory), "mlx_module": family.mlx_module,
         "mlx_lm": spec.toolchain["mlx_lm"]}, indent=2) + "\n")
    return spec
