"""Soliton's IR (ADR-003, 05-ir-and-passes.md): typed SSA values and namespaced ops in functions, with weights by
reference, persistent states, block templates and device regions; the `soliton-ir` v1 format; type rules; the
verifier; the weight store."""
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
from .typerules import RULES, TypeRuleError, infer
from .verify import TRANSPOSES, VerifyError, check, transposes, verify
from .weights import WeightError, WeightStore, row_range

__all__ = ["DTYPES", "ENTRIES", "FORMAT", "FORMAT_VERSION", "RULES", "STAGES", "TRANSPOSES", "FormatError", "Function",
           "Instance", "Module", "Op", "Port", "Region", "StateDecl", "Template", "TypeRuleError", "Value",
           "VerifyError", "WeightError", "WeightRef", "WeightStore", "check", "dumps", "from_dict", "infer", "loads",
           "row_range", "to_dict", "transposes", "verify"]
