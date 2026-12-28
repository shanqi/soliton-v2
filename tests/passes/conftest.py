"""Fixtures for the pass tests: the tiny qwen3_5 checkpoint traced at decode, prefill, verify and the head (at one row
and at verify's eight), and its MTP drafter (ADR-045) at prefill, extend, draft and its bare head, with their weights
for the interpreter."""
import mlx.core as mx
import pytest
from mlx_lm.utils import load_model

from soliton import authoring
from soliton.models import gemma4
from soliton.models.gemma4 import assistant, vision
from soliton.models.gemma4.tests.configs import write_assistant, write_pictures
from soliton.models.gemma4.tests.configs import write_tiny as write_tiny_gemma4
from soliton.models.qwen3_5 import FAMILY, mtp
from soliton.models.qwen3_5.tests.configs import tiny_drafter, write_tiny, write_tiny_drafter
from soliton.trace.stage import Weights, loaded, trace_head, trace_stack, weight_store

T = 32
SHAPES = {"decode": 1, "prefill": 16, "verify": 8}
VERIFY = SHAPES["verify"]
DRAFTS = {"mtp.prefill": ("prefill", 16), "mtp.extend": ("extend", VERIFY), "mtp.draft": ("draft", 1)}
DRAFTED = ("", "/bf16")            # the variants traced with a drafter


@pytest.fixture(scope="session")
def traced(tmp_path_factory):
    """{entry: (module, weights)} for the tiny fp32 checkpoint: "decode", "prefill", "verify", "head" and the head at
    verify's rows, "head_s8"; the same entry points
    of a head_dim 256 checkpoint as "decode/hd256", "prefill/hd256" (its prefill attention is decomposed), of a
    bfloat16 one, as the real checkpoints are stored, as "decode/bf16", "prefill/bf16", "head/bf16", of one whose
    DeltaNet has one value head per key head and value heads narrower than key heads (dk 32, dv 16) as "…/gdn", of
    one with two schedule periods (8 blocks) as "…/deep", of one with eight (32 blocks, Qwen3.5-9B's superblocks) as
    "…/eight", of one whose DeltaNet has two value heads per key head (Qwen3.5-9B's 2:1) as "…/ratio2", of one whose
    LM head is 8-bit in groups of 32, down projections 8-bit in groups of 128 and up projections 2-bit as "…/mixed",
    and of one whose LM head is not quantized as "…/densehead". The
    base and bfloat16 variants have a drafter checkpoint of their MTP head too, traced as "mtp.prefill", "mtp.extend",
    "mtp.draft", "mtp.head" and "mtp.head_s8" (with the suffix), its MLX model as out["drafter" + suffix]. Each
    module's store is out["store" + suffix]. "decode/gemma4", "prefill/gemma4", "verify/gemma4" and "head/gemma4", and
    those of a bfloat16 checkpoint as "…/gemma4-bf16", are the tiny gemma4 checkpoint's, whose blocks attend over a
    sliding window of 12 positions or over all, own their KV cache or share an earlier block's, and take rows of their
    own; "…/gemma4-limits" those of one with limits on its projections, one of them not quantized. "encode/pictures"
    and "encode/pictures-bf16" are the tiny gemma4 picture encoder, over 72 patches. "drafter.extend/gemma4" and
    "drafter.draft/gemma4", and those of the bfloat16 checkpoint, whose drafter is stored in fp16 and has limits, are
    the tiny gemma4 drafter's, their store out["drafted" + suffix] and its MLX model out["drafter" + suffix]."""
    out = {}
    def mixed(path, m):
        if path.endswith("lm_head"):
            return {"group_size": 32, "bits": 8}
        if path.endswith("up_proj"):
            return {"group_size": 64, "bits": 2}
        return {"group_size": 128, "bits": 8} if path.endswith("down_proj") else hasattr(m, "to_quantized")
    variants = ((mx.float32, "", {}, None), (mx.float32, "/hd256", {"head_dim": 256}, None),
                (mx.bfloat16, "/bf16", {}, None),
                (mx.float32, "/gdn", {"linear_num_key_heads": 4, "linear_num_value_heads": 4,
                                      "linear_value_head_dim": 16}, None),
                (mx.float32, "/deep", {"num_hidden_layers": 8,
                                       "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2}, None),
                (mx.float32, "/eight", {"num_hidden_layers": 32,
                                        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8}, None),
                (mx.float32, "/ratio2", {"linear_num_key_heads": 2, "linear_num_value_heads": 4}, None),
                (mx.float32, "/mixed", {}, mixed),
                (mx.float32, "/densehead", {}, lambda path, m: not path.endswith("lm_head") and
                 hasattr(m, "to_quantized")))
    for dtype, suffix, text, predicate in variants:
        name = suffix.strip('/') or 'base'
        d = write_tiny(tmp_path_factory.mktemp(f"tiny{name}"), dtype, predicate=predicate, **text)
        components = {"mtp": write_tiny_drafter(tmp_path_factory.mktemp(f"drafter{name}"), tiny_drafter(**text),
                                                dtype=dtype)} if suffix in DRAFTED else {}
        model = load_model(d, lazy=True)[0]
        spec = authoring.author(d, components=components)
        store = weight_store(d, spec, components)
        out["store" + suffix] = store
        with FAMILY.patched():
            types = FAMILY.tracing.types(model)
            for entry, S in SHAPES.items():
                module, _ = trace_stack(model, FAMILY, spec, S, T, Weights(store), types, entry=entry)
                out[entry + suffix] = (module, store.bind(module))
            for head, S in (("head", 1), ("head_s8", VERIFY)):
                module, _ = trace_head(model, FAMILY, spec, S, Weights(store), types)
                out[head + suffix] = (module, store.bind(module))
            if components:
                drafter = mtp.load_model(components["mtp"], model)
                out["drafter" + suffix] = drafter
                drafted = mtp.types(drafter)
                for key, (entry, S) in DRAFTS.items():
                    module, _ = trace_stack(drafter, FAMILY, spec, S, T, Weights(store), drafted, entry=entry,
                                            component="mtp")
                    out[key + suffix] = (module, store.bind(module))
                for head, S in (("mtp.head", 1), ("mtp.head_s8", VERIFY)):
                    module, _ = trace_head(drafter, FAMILY, spec, S, Weights(store), drafted, component="mtp")
                    out[head + suffix] = (module, store.bind(module))
    def all_but_one(path, m):
        return hasattr(m, "to_quantized") and not path.endswith("per_layer_model_projection")
    for dtype, suffix, options in ((mx.float32, "/gemma4", {}), (mx.bfloat16, "/gemma4-bf16", {}),
                                   (mx.float32, "/gemma4-limits", {"limits": True, "predicate": all_but_one})):
        d = write_tiny_gemma4(tmp_path_factory.mktemp(suffix.strip("/")), dtype, **options)
        model, spec = loaded(d, gemma4.FAMILY), authoring.author(d)
        store = out["store" + suffix] = weight_store(d, spec, {})
        types = gemma4.FAMILY.tracing.types(model)
        for entry in ("decode", "prefill", "verify"):
            module, _ = trace_stack(model, gemma4.FAMILY, spec, SHAPES[entry], T, Weights(store), types, entry=entry)
            out[entry + suffix] = (module, store.bind(module))
        module, _ = trace_head(model, gemma4.FAMILY, spec, 1, Weights(store), types)
        out["head" + suffix] = (module, store.bind(module))
        if options:
            continue
        half = dtype != mx.float32
        d2 = tmp_path_factory.mktemp("drafter-" + suffix.strip("/"))
        write_assistant(d2, mx.float16 if half else dtype, half)
        spec = authoring.author(d, components={assistant.NAME: d2})
        store = out["drafted" + suffix] = weight_store(d, spec, {assistant.NAME: d2})
        drafter = out["drafter" + suffix] = assistant.load_model(d2, model)
        for entry in ("extend", "draft"):
            module, _ = trace_stack(drafter, gemma4.FAMILY, spec, 1, T, Weights(store), assistant.types(drafter),
                                    entry=entry, component=assistant.NAME)
            out[f"drafter.{entry}{suffix}"] = (module, store.bind(module))
    for dtype, suffix in ((mx.float32, "/pictures"), (mx.bfloat16, "/pictures-bf16")):
        d = write_pictures(tmp_path_factory.mktemp(suffix.strip("/")), dtype)
        spec = authoring.author(d, components={vision.NAME: d})
        store, encoder = weight_store(d, spec, {vision.NAME: d}), vision.load_model(d, None)
        out["store" + suffix], out["encoder" + suffix] = store, encoder
        S = spec.component(vision.NAME).entry_points[0].seq_len
        module, _ = trace_stack(encoder, gemma4.FAMILY, spec, S, None, Weights(store), vision.types(encoder),
                                entry="encode", component=vision.NAME)
        out["encode" + suffix] = (module, store.bind(module))
    return out
