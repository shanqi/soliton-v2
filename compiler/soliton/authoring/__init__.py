"""The author stage (03-model-packages.md): model spec types, the family registry, config guards and
authoring overrides. A model package registers a Family; author() checks a checkpoint's config against its guards,
and each component authored from a checkpoint of its own against that component's, and returns the ModelSpec written
as authored/spec.json."""
from .guards import Checkpoint, ConfigKeys, Guard, GuardError, check_guards, keys_guard, record_keys
from .overrides import Override, installed, namespace_with
from .registry import (
    ExtraComponent,
    Family,
    UnknownFamily,
    author,
    extra_component,
    families,
    file_digest,
    license_of,
    read_checkpoint,
    register,
    resolve,
    source_of,
    toolchain,
    verify_rows,
    write_authored,
)
from .spec import (
    FIDELITY_MODES,
    FORMAT,
    FORMAT_VERSION,
    HOST_STAGES,
    ClusterHead,
    Component,
    EntryPoint,
    HostTable,
    ImageInputs,
    ModelSpec,
    Pipeline,
    StateSpec,
)

__all__ = ["FIDELITY_MODES", "FORMAT", "FORMAT_VERSION", "HOST_STAGES", "Checkpoint", "ClusterHead", "Component",
           "ConfigKeys", "EntryPoint", "ExtraComponent", "Family", "Guard", "GuardError", "HostTable", "ImageInputs",
           "ModelSpec", "Override", "Pipeline", "StateSpec", "UnknownFamily", "author", "check_guards",
           "extra_component",
           "families", "file_digest", "installed", "keys_guard", "license_of", "namespace_with", "read_checkpoint",
           "record_keys", "register", "resolve", "source_of", "toolchain", "verify_rows", "write_authored"]
