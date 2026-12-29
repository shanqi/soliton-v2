"""The gemma4 model package: mlx-lm's Gemma 4 text model with per-layer token embeddings and shared KV caches (the
layout of E2B), the text component: sliding-window and full attention, the last blocks reading the KV caches of
earlier ones; the `vision` component, the model's picture encoder, authored from a checkpoint that holds its
tensors, which may be the same one; and the `assistant` component, its drafter, authored from the drafter's own."""
from soliton.authoring import ExtraComponent, Family, register

from . import assistant, trace, vision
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
     "converted, every function planned on the Neural Engine at L1 (ne_planned); time profiles on macOS 27.3.1 show "
     "Neural Engine requests while it reads and writes; not evaluated on a macOS its bundle supports"),
    ("Gemma 4 E2B trained for mobile (google/gemma-4-E2B-it-qat-mobile-ct), its text model written as an MLX "
     "checkpoint with its projections' limits", "decode, prefill, verify, head", "lut4-g16-pc",
     "as the 4-bit checkpoint, each weight in the 2, 4 or 8 bits it was trained with; "
     "`python -m soliton.models.gemma4.mobile text` writes that MLX checkpoint"),
    ("the picture encoder of the mobile checkpoint, written as an MLX checkpoint, the vision component", "encode",
     "lut4-g16-pc, with 8 or 4 bits a weight", "converted, its function planned on the GPU, the component's compute "
     "policy, at L1, and run there in time profiles on macOS 27.3.1; not evaluated on a macOS its bundle supports; "
     "`python -m soliton.models.gemma4.mobile vision` writes that MLX checkpoint"),
    ("the drafter in Google's Core AI file of Gemma 4 E2B (litert-community/gemma-4-E2B-it-litert-lm), written as an "
     "MLX checkpoint with its projections' limits, the assistant component", "extend, draft", "lut4-g16-pc",
     "converted, each weight in the 4 or 8 bits it is stored in, every function planned on the Neural Engine at L1; "
     "`python -m soliton.models.gemma4.mobile assistant` writes that MLX checkpoint; not evaluated on a macOS its "
     "bundle supports"),
    ("tiny random drafter (4 layers, 128 hidden), the assistant component", "extend, draft",
     "exact, fp16, lut4-g16-pc", "authoring, parity with mlx-vlm and pass tests; its bundle compared with MLX on the "
     "prototype runtime, and run by the Swift runtime"),
    ("tiny random picture encoder (2 layers, 72 patches), the vision component", "encode", "exact, fp16, int8-pc, "
     "lut4-g16-pc", "authoring, parity with mlx-vlm and pass tests; its function run by Core ML on the CPU"),
]

VISION = ExtraComponent(vision.NAME, vision.build, vision.guards, vision.config_levels, vision.quantization,
                        tracing=vision, reference="mlx-vlm")

ASSISTANT = ExtraComponent(assistant.NAME, assistant.build, assistant.guards, assistant.config_levels,
                           assistant.quantization, tracing=assistant, reference="mlx-vlm")

FAMILY = register(Family("gemma4", ("gemma4",), "mlx_lm.models.gemma4", build_spec, GUARDS, config_levels, OVERRIDES,
                         MARKERS, host_files, SUPPORT, trace, embedding=EMBEDDING,
                         components={vision.NAME: VISION, assistant.NAME: ASSISTANT}, prepare=prepare))

__all__ = ["ASSISTANT", "FAMILY", "SUPPORT", "VISION", "build_spec", "host_files"]
