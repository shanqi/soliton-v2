"""The qwen3_5 model package: mlx-lm's Qwen3.5 family (Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints; gated attention
and Gated DeltaNet in a three-plus-one layout), the text component."""
from soliton.authoring import Family, register

from . import trace
from .guards import GUARDS, config_levels
from .host import EMBEDDING, host_files
from .overrides import MARKERS, OVERRIDES
from .spec import build_spec

# The support matrix: checkpoint, entry points, fidelity modes, status.
SUPPORT = [
    ("tiny random config (4 layers, 256 hidden)", "decode, prefill, verify, head", "exact, fp16", "authoring tests"),
    ("Qwen3.5-0.8B 4-bit", "decode, prefill, verify, head", "exact, fp16", "planned: first real weights (step 1.8)"),
    ("Qwen3.5-9B 4-bit", "decode, prefill, verify, head", "exact, fp16", "planned: the ladder (step 1.11)"),
    ("Qwen3.8-27B 4-bit", "decode, prefill, verify, head", "exact, fp16", "planned: the target (step 1.12)"),
]

FAMILY = register(Family("qwen3_5", ("qwen3_5",), "mlx_lm.models.qwen3_5", build_spec, GUARDS, config_levels,
                         OVERRIDES, MARKERS, host_files, SUPPORT, trace, embedding=EMBEDDING))

__all__ = ["FAMILY", "SUPPORT", "build_spec", "host_files"]
