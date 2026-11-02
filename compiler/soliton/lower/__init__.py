"""The lower stage (02-workflow.md stage 3, 05-ir-and-passes.md): passes over the IR, each with a contract and an
equivalence check against the reference interpreter. PIPELINE is their order so far (P8b at decode only); P4, P9
and P10 are to come."""
from . import attention, canonicalize, hoist, layout, linear_attention, peephole, raising, weights

PIPELINE = [("P1", canonicalize.run), ("P2", raising.run), ("P3", hoist.run), ("P5", weights.run),
            ("P6", layout.run), ("P7", attention.run), ("P8b", linear_attention.run), ("P6", peephole.run)]

__all__ = ["PIPELINE", "attention", "canonicalize", "hoist", "layout", "linear_attention", "peephole", "raising",
           "weights"]
