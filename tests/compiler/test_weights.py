"""soliton.ir.WeightStore: a small checkpoint written by MLX (sharded, bf16, MLX affine with a per-module override)
reads back as MLX wrote it, with source formats, stable content hashes and data the interpreter runs on."""
import hashlib
import json

import blocks
import mlx.core as mx
import numpy as np
import pytest

from soliton import interp, ir

rng = np.random.default_rng(0)


@pytest.fixture
def checkpoint(tmp_path):
    def affine(name, o, i, bits):
        wq, s, b = mx.quantize(mx.array(rng.standard_normal((o, i)).astype(np.float32)), group_size=64, bits=bits)
        return {f"{name}.weight": wq, f"{name}.scales": s.astype(mx.bfloat16), f"{name}.biases": b.astype(mx.bfloat16)}

    first = {"model.layers.0.input_layernorm.weight": mx.array(rng.uniform(0.5, 1.5, 64)).astype(mx.bfloat16),
             **affine("model.layers.0.linear_attn.in_proj", 104, 64, 4)}
    second = {"model.layers.0.linear_attn.conv1d.weight": mx.array(rng.standard_normal((96, 4, 1))).astype(mx.bfloat16),
              "model.layers.0.linear_attn.A_log": mx.array(rng.uniform(-1, 1, 4)).astype(mx.bfloat16),
              "model.layers.0.linear_attn.dt_bias": mx.array(rng.uniform(0, 1, 4)).astype(mx.bfloat16),
              "model.norm.weight": mx.array(rng.standard_normal(64).astype(np.float32)),
              **affine("lm_head", 32, 64, 8)}
    mx.save_safetensors(str(tmp_path / "model-00001-of-00002.safetensors"), first)
    mx.save_safetensors(str(tmp_path / "model-00002-of-00002.safetensors"), second)
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"group_size": 64, "bits": 4, "mode": "affine",
                                                                       "lm_head": {"group_size": 64, "bits": 8}}}))
    return tmp_path, {**first, **second}


def test_parameters_and_their_formats(checkpoint):
    store = ir.WeightStore(checkpoint[0])
    assert store.paths() == ["lm_head.weight", "model.layers.0.input_layernorm.weight",
                             "model.layers.0.linear_attn.A_log", "model.layers.0.linear_attn.conv1d.weight",
                             "model.layers.0.linear_attn.dt_bias", "model.layers.0.linear_attn.in_proj.weight",
                             "model.norm.weight"]
    assert store.source_format("model.layers.0.linear_attn.in_proj.weight") == {"kind": "affine", "bits": 4,
                                                                                 "group_size": 64}
    assert store.source_format("lm_head.weight") == {"kind": "affine", "bits": 8, "group_size": 64}
    assert store.source_format("model.layers.0.input_layernorm.weight") == {"kind": "bf16"}
    assert store.source_format("model.norm.weight") == {"kind": "fp32"}
    with pytest.raises(ir.WeightError, match="no parameter"):
        store.load("model.layers.1.input_layernorm.weight")


def test_a_range_of_a_parameter_s_rows_is_a_weight_of_its_own(checkpoint):
    """`<path>[lo:hi]` holds those rows alone: of a dense tensor, and of an affine weight's codes, scales and biases."""
    directory, tensors = checkpoint
    store = ir.WeightStore(directory)
    dense, affine = "model.layers.0.linear_attn.conv1d.weight", "model.layers.0.linear_attn.in_proj.weight"
    ref = store.ref(f"{affine}[8:24]", "part")
    assert ref.shape == (16, 8) and ref.source_format == store.source_format(affine)
    whole, part = store.load(affine), store.load(ref.path)
    assert all(np.array_equal(p, w[8:24]) for p, w in zip(part, whole, strict=True)) and len(part) == 3
    np.testing.assert_array_equal(store.load(f"{dense}[3:5]"), np.array(tensors[dense].astype(mx.float32))[3:5])
    hashes = {store.content_hash(p) for p in (affine, f"{affine}[8:24]", f"{affine}[24:40]")}
    assert len(hashes) == 3 and store.content_hash(f"{affine}[0:104]") == store.content_hash(affine)
    for rows in ("[8:200]", "[8:8]"):
        with pytest.raises(ir.WeightError, match="which has shape"):
            store.ref(affine + rows, "part")


def test_the_author_stage_s_settings_override_config_json(checkpoint):
    """The spec's quantization (mlx-lm's per-layer settings, inferred from the tensors) names the layers config.json
    leaves to its defaults."""
    spec_form = {"mode": "affine", "bits": 8, "group_size": 64,
                 "overrides": {"model.layers.0.linear_attn.in_proj": {"bits": 4, "group_size": 64}}}
    store = ir.WeightStore(checkpoint[0], spec_form)
    assert store.source_format("lm_head.weight") == {"kind": "affine", "bits": 8, "group_size": 64}
    assert store.source_format("model.layers.0.linear_attn.in_proj.weight")["bits"] == 4
    unquantized = ir.WeightStore(checkpoint[0], {"bits": 4, "group_size": 64, "overrides": {"lm_head": False}})
    with pytest.raises(ir.WeightError, match="not quantized"):
        unquantized.source_format("lm_head.weight")


def test_data_reads_back_as_mlx_wrote_it(checkpoint):
    directory, arrays = checkpoint
    store = ir.WeightStore(directory)
    np.testing.assert_array_equal(store.load("model.layers.0.input_layernorm.weight"),
                                  np.array(arrays["model.layers.0.input_layernorm.weight"].astype(mx.float32)))
    for path, bits in (("model.layers.0.linear_attn.in_proj", 4), ("lm_head", 8)):     # in float32, as reference mode
        wq, s, b = store.load(f"{path}.weight")
        expected = mx.dequantize(arrays[f"{path}.weight"], arrays[f"{path}.scales"].astype(mx.float32),
                                 arrays[f"{path}.biases"].astype(mx.float32), group_size=64, bits=bits)
        np.testing.assert_array_equal(interp.dequantize_affine(wq, s, b, bits, 64), np.array(expected))


def test_refs_carry_the_stored_shape_and_a_hash_of_the_bytes(checkpoint):
    directory, arrays = checkpoint
    store = ir.WeightStore(directory)
    ref = store.ref("model.layers.0.linear_attn.in_proj.weight", "w1")
    assert (ref.id, ref.shape, ref.target_encoding) == ("w1", (104, 8), None)
    stored = b"".join(np.array(arrays[f"model.layers.0.linear_attn.in_proj.{k}"]).tobytes() if k == "weight" else
                      np.array(arrays[f"model.layers.0.linear_attn.in_proj.{k}"].view(mx.uint16)).tobytes()
                      for k in ("weight", "scales", "biases"))
    assert ref.content_hash == "sha256:" + hashlib.sha256(stored).hexdigest()
    again = ir.WeightStore(directory).ref("model.norm.weight", "w")
    assert again.content_hash == store.content_hash("model.norm.weight")


def test_the_interpreter_runs_on_the_stores_weights(checkpoint):
    store = ir.WeightStore(checkpoint[0])
    module = blocks.linear_block()
    module.weights = [store.ref(w.path, w.id) for w in module.weights]
    assert ir.verify(module) == []
    x, window, state = (rng.standard_normal(s).astype(np.float32) for s in ((1, 1, 64), (1, 3, 96), (1, 4, 16, 16)))
    out = interp.run(module, "block_linear", {"v0": x, "v1": window, "v2": state}, store.bind(module))
    assert all(np.isfinite(a).all() for a in out.values())


def test_loaded_weights_hold_no_file_open(checkpoint):
    """A memory-mapped array keeps its file descriptor: loading every weight, as bind() does, must leave none open,
    or a process that binds many modules runs out of descriptors (EMFILE; Core ML then crashed loading a model)."""
    import os

    store = ir.WeightStore(checkpoint[0])
    before = len(os.listdir("/dev/fd"))
    held = [store.load(p) for p in sorted(store.tensors) if p.endswith(".weight")]
    assert held and len(os.listdir("/dev/fd")) <= before


def drafter_checkpoint(directory, bits=8, group=32):
    """A component's own checkpoint: one affine projection and a norm, quantized unlike the main one."""
    directory.mkdir()
    wq, sc, b = mx.quantize(mx.array(rng.standard_normal((32, 64)).astype(np.float32)), group_size=group, bits=bits)
    tensors = {"fc.weight": wq, "fc.scales": sc.astype(mx.bfloat16), "fc.biases": b.astype(mx.bfloat16),
               "norm.weight": mx.array(rng.uniform(0.5, 1.5, 64)).astype(mx.bfloat16)}
    mx.save_safetensors(str(directory / "model.safetensors"), tensors)
    (directory / "config.json").write_text(json.dumps({"quantization": {"group_size": group, "bits": bits,
                                                                        "mode": "affine"}}))
    return directory, tensors


def test_a_components_checkpoint_is_held_under_its_prefix_in_its_own_settings(checkpoint, tmp_path):
    """The mtp drafter's tensors (ADR-045) under `mtp.`: each parameter takes its own checkpoint's quantization
    (8-bit, group 32, beside the main 4-bit, group 64), hash and data; the main checkpoint's are as before."""
    main, written = checkpoint
    directory, tensors = drafter_checkpoint(tmp_path / "drafter")
    own = ir.WeightStore(directory)
    store = ir.WeightStore(main, components={"mtp.": own})
    assert store.paths() == sorted([*ir.WeightStore(main).paths(), "mtp.fc.weight", "mtp.norm.weight"])
    assert store.component("mtp.fc.weight") == "mtp." and store.component("lm_head.weight") is None
    assert store.source_format("mtp.fc.weight") == {"kind": "affine", "bits": 8, "group_size": 32}
    assert store.source_format("model.layers.0.linear_attn.in_proj.weight") == {"kind": "affine", "bits": 4,
                                                                              "group_size": 64}
    assert store.content_hash("mtp.fc.weight") == own.content_hash("fc.weight")
    ref = store.ref("mtp.fc.weight", "w")
    assert (ref.path, ref.shape, ref.source_format["bits"]) == ("mtp.fc.weight", (32, 16), 8)
    codes, scales, biases = store.load("mtp.fc.weight")
    np.testing.assert_array_equal(codes, np.array(tensors["fc.weight"]))
    np.testing.assert_array_equal(scales, np.array(tensors["fc.scales"].astype(mx.float32)))
    np.testing.assert_array_equal(store.load("lm_head.weight")[0], np.array(written["lm_head.weight"]))


def test_a_main_checkpoint_holding_a_name_under_a_component_prefix_is_refused(checkpoint, tmp_path):
    main, _ = checkpoint
    directory, _ = drafter_checkpoint(tmp_path / "drafter")
    with pytest.raises(ValueError, match="holds model.layers.0.input_layernorm.weight, a name under component "
                                         "prefix model."):
        ir.WeightStore(main, components={"model.": ir.WeightStore(directory)})
