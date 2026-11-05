"""Fixtures for the pass tests: the tiny qwen3_5 checkpoint traced at decode, prefill, verify and the head (at one row
and at verify's eight), with its weights for the interpreter."""
import mlx.core as mx
import pytest
from mlx_lm.utils import load_model

from soliton import authoring, ir
from soliton.models.qwen3_5 import FAMILY
from soliton.models.qwen3_5.tests.configs import write_tiny
from soliton.trace.stage import Weights, trace_head, trace_stack

T = 32
SHAPES = {"decode": 1, "prefill": 16, "verify": 8}
VERIFY = SHAPES["verify"]


@pytest.fixture(scope="session")
def traced(tmp_path_factory):
    """{entry: (module, weights)} for the tiny fp32 checkpoint: "decode", "prefill", "verify", "head" and the head at
    verify's rows, "head_s8"; the same entry points
    of a head_dim 256 checkpoint as "decode/hd256", "prefill/hd256" (its prefill attention is decomposed), of a
    bfloat16 one, as the real checkpoints are stored, as "decode/bf16", "prefill/bf16", "head/bf16", of one whose
    DeltaNet has one value head per key head and value heads narrower than key heads (dk 32, dv 16) as "…/gdn", of
    one with two schedule periods (8 blocks) as "…/deep", of one whose LM head is 8-bit in groups of 32 and down
    projections 8-bit in groups of 128 as "…/mixed", and of one whose LM head is not quantized as "…/densehead". Each
    module's store is out["store" + suffix]."""
    out = {}
    def mixed(path, m):
        if path.endswith("lm_head"):
            return {"group_size": 32, "bits": 8}
        return {"group_size": 128, "bits": 8} if path.endswith("down_proj") else hasattr(m, "to_quantized")
    variants = ((mx.float32, "", {}, None), (mx.float32, "/hd256", {"head_dim": 256}, None),
                (mx.bfloat16, "/bf16", {}, None),
                (mx.float32, "/gdn", {"linear_num_key_heads": 4, "linear_num_value_heads": 4,
                                      "linear_value_head_dim": 16}, None),
                (mx.float32, "/deep", {"num_hidden_layers": 8,
                                       "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2}, None),
                (mx.float32, "/mixed", {}, mixed),
                (mx.float32, "/densehead", {}, lambda path, m: not path.endswith("lm_head") and
                 hasattr(m, "to_quantized")))
    for dtype, suffix, text, predicate in variants:
        d = write_tiny(tmp_path_factory.mktemp(f"tiny{suffix.strip('/') or 'base'}"), dtype, predicate=predicate,
                       **text)
        model = load_model(d, lazy=True)[0]
        spec = authoring.author(d)
        store = ir.WeightStore(d, spec.quantization or {})
        out["store" + suffix] = store
        with FAMILY.patched():
            types = FAMILY.tracing.types(model)
            for entry, S in SHAPES.items():
                module, _ = trace_stack(model, FAMILY, spec, S, T, Weights(store), types, entry=entry)
                out[entry + suffix] = (module, store.bind(module))
            for name, S in (("head", 1), ("head_s8", VERIFY)):
                module, _ = trace_head(model, FAMILY, spec, S, Weights(store), types)
                out[name + suffix] = (module, store.bind(module))
    return out
