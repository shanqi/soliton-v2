"""The author stage (03-model-packages.md): model spec types, the family registry, config guards and
authoring overrides. A model package registers a Family; author() checks a checkpoint's config against its guards and
returns the ModelSpec written as authored/spec.json."""
from .guards import ConfigKeys, Guard, GuardError, check_guards
from .overrides import Override, installed, namespace_with
from .registry import (
    Family,
    UnknownFamily,
    author,
    families,
    license_of,
    register,
    resolve,
    source_of,
    toolchain,
    write_authored,
)
from .spec import (
    FIDELITY_MODES,
    FORMAT,
    FORMAT_VERSION,
    HOST_STAGES,
    Component,
    EntryPoint,
    ModelSpec,
    Pipeline,
    StateSpec,
)

__all__ = ["FIDELITY_MODES", "FORMAT", "FORMAT_VERSION", "HOST_STAGES", "Component", "ConfigKeys", "EntryPoint",
           "Family", "Guard", "GuardError", "ModelSpec", "Override", "Pipeline", "StateSpec", "UnknownFamily", "author",
           "check_guards", "families", "installed", "license_of", "namespace_with", "register", "resolve", "source_of",
           "toolchain", "write_authored"]
