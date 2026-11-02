"""Fixtures for the pass tests: the tiny qwen3_5 checkpoint traced at decode, prefill and the head, with its weights
for the interpreter."""
import mlx.core as mx
import pytest
from mlx_lm.utils import load_model

from soliton import authoring, ir
from soliton.models.qwen3_5 import FAMILY
from soliton.models.qwen3_5.tests.configs import write_tiny
from soliton.trace.stage import Weights, trace_head, trace_stack

T = 32
SHAPES = {"decode": 1, "prefill": 16}


@pytest.fixture(scope="session")
def traced(tmp_path_factory):
    """{entry: (module, weights)} for the tiny fp32 checkpoint: "decode", "prefill" and "head"; the same entry points
    of a head_dim 256 checkpoint as "decode/hd256", "prefill/hd256" (its prefill attention is decomposed), of a
    bfloat16 one, as the real checkpoints are stored, as "decode/bf16", "prefill/bf16", "head/bf16", of one whose
    DeltaNet has one value head per key head and value heads narrower than key heads (dk 32, dv 16) as "…/gdn", and of
    one with two schedule periods (8 blocks) as "…/deep". Each module's store is out["store" + suffix]."""
    out = {}
    variants = ((mx.float32, "", {}), (mx.float32, "/hd256", {"head_dim": 256}), (mx.bfloat16, "/bf16", {}),
                (mx.float32, "/gdn", {"linear_num_key_heads": 4, "linear_num_value_heads": 4,
                                      "linear_value_head_dim": 16}),
                (mx.float32, "/deep", {"num_hidden_layers": 8,
                                       "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2}))
    for dtype, suffix, text in variants:
        d = write_tiny(tmp_path_factory.mktemp(f"tiny{suffix.strip('/') or 'base'}"), dtype, **text)
        model = load_model(d, lazy=True)[0]
        spec, store = authoring.author(d), ir.WeightStore(d)
        out["store" + suffix] = store
        with FAMILY.patched():
            types = FAMILY.tracing.types(model)
            for entry, S in SHAPES.items():
                module, _ = trace_stack(model, FAMILY, spec, S, T, Weights(store), types)
                out[entry + suffix] = (module, store.bind(module))
            module, _ = trace_head(model, FAMILY, spec, 1, Weights(store), types)
            out["head" + suffix] = (module, store.bind(module))
    return out
