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
    """{entry: (module, weights)} for the tiny fp32 checkpoint: "decode", "prefill" and "head", and the same entry
    points of a head_dim 256 checkpoint as "decode/hd256", "prefill/hd256" (its prefill attention is decomposed)."""
    out = {}
    for head_dim, suffix in ((64, ""), (256, "/hd256")):
        d = write_tiny(tmp_path_factory.mktemp(f"tiny{head_dim}"), mx.float32, head_dim=head_dim)
        model = load_model(d, lazy=True)[0]
        spec, store = authoring.author(d), ir.WeightStore(d)
        with FAMILY.patched():
            types = FAMILY.tracing.types(model)
            for entry, S in SHAPES.items():
                module, _ = trace_stack(model, FAMILY, spec, S, T, Weights(store), types)
                out[entry + suffix] = (module, store.bind(module))
            module, _ = trace_head(model, FAMILY, spec, 1, Weights(store), types)
            out["head" + suffix] = (module, store.bind(module))
    return out
