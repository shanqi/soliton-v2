"""The lower stage (02-workflow.md stage 3, 05-ir-and-passes.md): passes over the IR, each with a contract and an
equivalence check against the reference interpreter."""
from . import canonicalize

PASSES = {"P1": canonicalize}

__all__ = ["PASSES", "canonicalize"]
