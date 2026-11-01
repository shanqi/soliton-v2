"""Soliton's IR (ADR-003, 05-ir-and-passes.md): typed SSA values and namespaced ops in functions, with weights by
reference, persistent states, block templates and device regions; the `soliton-ir` v1 format; the verifier."""
from .module import (
    DTYPES,
    ENTRIES,
    FORMAT,
    FORMAT_VERSION,
    STAGES,
    Function,
    Instance,
    Module,
    Op,
    Port,
    Region,
    StateDecl,
    Template,
    Value,
    WeightRef,
)
from .serialize import FormatError, dumps, from_dict, loads, to_dict
from .verify import VerifyError, check, verify

__all__ = ["DTYPES", "ENTRIES", "FORMAT", "FORMAT_VERSION", "STAGES", "FormatError", "Function", "Instance", "Module",
           "Op", "Port", "Region", "StateDecl", "Template", "Value", "VerifyError", "WeightRef", "check", "dumps",
           "from_dict", "loads", "to_dict", "verify"]
