"""The lower stage (02-workflow.md stage 3, 05-ir-and-passes.md): passes over the IR, each with a contract and an
equivalence check against the reference interpreter. PIPELINE lowers one entry point's module; P10 (`partition`) then
makes its segments and step program, and the device's precision (`precision`, P4's other half) follows the partition.
P9 (MoE) is a later track."""
from . import (
    attention,
    canonicalize,
    hoist,
    layout,
    linear_attention,
    numerics,
    partition,
    peephole,
    precision,
    raising,
    weights,
)

PIPELINE = [("P1", canonicalize.run), ("P2", raising.run), ("P3", hoist.run), ("P4", numerics.run),
            ("P5", weights.run), ("P6", layout.run), ("P7", attention.run), ("P8b", linear_attention.run),
            ("P6", peephole.run)]

__all__ = ["PIPELINE", "attention", "canonicalize", "hoist", "layout", "linear_attention", "numerics", "partition",
           "peephole", "precision", "raising", "weights"]
