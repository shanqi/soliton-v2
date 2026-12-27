"""The gemma4 model package: mlx-lm's Gemma 4 text model with per-layer token embeddings and shared KV caches (the
layout of E2B), the text component: sliding-window and full attention, the last blocks reading the KV caches of
earlier ones."""
from soliton.authoring import Family, register

from . import trace
from .guards import GUARDS, config_levels
from .host import EMBEDDING, host_files
from .limits import prepare
from .overrides import MARKERS, OVERRIDES
from .spec import build_spec

# The support matrix: checkpoint, entry points, fidelity modes, status.
SUPPORT = [
    ("tiny random config (12 layers, 256 hidden)", "decode, prefill, verify, head", "exact, fp16",
     "authoring tests, with limits on its projections and without; its bundle compared with MLX on the prototype "
     "runtime, and the Swift runtime with the prototype"),
    ("Gemma 4 E2B 4-bit (mlx-community/gemma-4-e2b-it-4bit)", "decode, prefill, verify, head",
     "exact, int8-pc, lut4-g32, lut4-g16-pc",
     "converted, every function planned on the Neural Engine at L1 (ne_planned); not traced there, and not evaluated "
     "on a macOS its bundle supports"),
    ("Gemma 4 E2B trained for mobile (google/gemma-4-E2B-it-qat-mobile-ct), its text model written as an MLX "
     "checkpoint with its projections' limits", "decode, prefill, verify, head", "lut4-g16-pc",
     "as the 4-bit checkpoint, each weight in the 2, 4 or 8 bits it was trained with; `soliton` has no converter to "
     "that MLX checkpoint yet"),
]

FAMILY = register(Family("gemma4", ("gemma4",), "mlx_lm.models.gemma4", build_spec, GUARDS, config_levels, OVERRIDES,
                         MARKERS, host_files, SUPPORT, trace, embedding=EMBEDDING, prepare=prepare))

__all__ = ["FAMILY", "SUPPORT", "build_spec", "host_files"]
