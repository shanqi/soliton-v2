"""The qwen3_5 model package: mlx-lm's Qwen3.5 family (Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints; gated attention
and Gated DeltaNet in a three-plus-one layout), the text component; and the `mtp` component, the model's MTP head,
authored from a drafter checkpoint of its own (ADR-045)."""
from soliton.authoring import ExtraComponent, Family, register

from . import mtp, trace
from .guards import GUARDS, config_levels
from .host import EMBEDDING, host_files
from .overrides import MARKERS, OVERRIDES
from .spec import build_spec

# The support matrix: checkpoint, entry points, fidelity modes, status.
SUPPORT = [
    ("tiny random config (4 layers, 256 hidden)", "decode, prefill, verify, head", "exact, fp16", "authoring tests"),
    ("Qwen3.5-0.8B 4-bit", "decode, prefill, verify, head", "exact, fp16",
     "exact: converted; parity, oracles and long context pass on the Neural Engine (EXP-0050, EXP-0061)"),
    ("Qwen3.5-9B 4-bit", "decode, prefill, verify, head", "exact, fp16",
     "exact: converted, its generation's 20 functions placed on the Neural Engine at L1 and L2 (EXP-0055's "
     "method), its 12 verify functions at L1 (EXP-0060); parity, the greedy pins and long context fail at a few "
     "decode positions (EXP-0061)"),
    ("Qwen3.8-27B 4-bit", "decode, prefill, verify, head", "exact, fp16",
     "exact: converted, every function planned on the Neural Engine at L1 (ne_planned); not traced there, and not "
     "run against the M1 contract, which waits for the 9B (the target, step 1.12)"),
    ("its MTP head 4-bit (mlx-community/Qwen3.8-27B-MTP-4bit), the mtp component", "prefill, extend, draft, head",
     "exact, fp16 (its head lut4-g32)",
     "exact: converted beside the text component (step 2.8); the drafter of the Swift runtime's speculative decoding, "
     "resident with the 27B's verify functions on 24 GB (EXP-0056)"),
]

MTP = ExtraComponent("mtp", mtp.build, mtp.guards, mtp.config_levels, mtp.quantization, tracing=mtp,
                     reference="mlx-vlm")

FAMILY = register(Family("qwen3_5", ("qwen3_5",), "mlx_lm.models.qwen3_5", build_spec, GUARDS, config_levels,
                         OVERRIDES, MARKERS, host_files, SUPPORT, trace, embedding=EMBEDDING, components={"mtp": MTP}))

__all__ = ["FAMILY", "MTP", "SUPPORT", "build_spec", "host_files"]
