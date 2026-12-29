"""The MLX checkpoints made of Google's mobile checkpoint (mobile/checkpoint.py), on made-up ones: the tiny model and
the tiny picture encoder with random codes of 2, 4 and 8 bits, stored as the compressed-tensors format stores them.
Every code and value must come out as it went in, the limits must be those of the activations' scales, and the package
must author what is written; a source that is wrong or not whole must be refused with the reason."""
import json
import re
import shutil

import mlx.core as mx
import numpy as np
import pytest

from soliton import authoring
from soliton.models.gemma4 import FAMILY, vision
from soliton.models.gemma4.limits import LIMITS
from soliton.models.gemma4.mobile import MobileError, __main__, affine, checkpoint
from soliton.trace.stage import loaded

from .configs import tiny_pictures, vision_tensors, write_tiny

TEXT, PICTURES = "language_model.model.", ("vision_tower.", "embed_vision.")
CLIPPED = ("_proj", "_gate", "per_layer_projection", ".linear")


def packed(codes, bits):
    """The words of compressed-tensors: each code plus 2^(b−1), the first in the lowest bits."""
    digits = (codes + 2 ** (bits - 1)).astype(np.uint32).reshape(len(codes), -1, 32 // bits)
    return (digits << (np.arange(32 // bits, dtype=np.uint32) * bits)).sum(-1, dtype=np.uint32)


def unpacked(words, bits):
    """The codes of MLX's words, without their offset."""
    digits = np.array(words)[..., None] >> (np.arange(32 // bits, dtype=np.uint32) * bits) & (2 ** bits - 1)
    return digits.reshape(len(words), -1).astype(np.int64) - 2 ** (bits - 1)


def bits_of(path):
    """The bits of a layer of the made-up checkpoint: 8 where the real one has 8, the others mixed."""
    if path.startswith(PICTURES) or "per_layer_input_gate" in path or "per_layer_projection" in path:
        return 8
    return 2 if path.endswith("embed_tokens") or ".mlp." in path and ".layers.0." not in path else 4


class Mobile:
    """A made-up mobile checkpoint in `directory`: `codes` and `scales` by module, `clips` ({module: (input scale,
    output scale)}), the other tensors `plain`, all by the names the MLX checkpoints give them."""

    def __init__(self, directory, source):
        rng = np.random.default_rng(0)
        self.directory, self.codes, self.scales, self.clips, self.plain = directory, {}, {}, {}, {}
        config = tiny_pictures()
        tensors = {**mx.load(str(write_tiny(source, mx.bfloat16, predicate=lambda path, m: hasattr(
            m, "to_quantized") and "per_layer_model" not in path) / "model.safetensors")),
            **vision_tensors(config, mx.bfloat16)}
        for name, a in tensors.items():
            path, _, own = name.rpartition(".")
            if own == "scales":
                shape, bits = (a.shape[0], a.shape[1] * 64), bits_of(path)
                self.codes[path] = rng.integers(-2 ** (bits - 1), 2 ** (bits - 1), shape)
                parts = a.shape[1] // 2 if path.endswith("embed_tokens_per_layer") else 1
                self.scales[path] = mx.array(rng.uniform(0.001, 0.1, (shape[0], parts))).astype(mx.bfloat16)
                if path.endswith(CLIPPED):
                    self.clips[path] = tuple(float(np.float32(x)) for x in rng.uniform(0.01, 0.5, 2))
            elif own != "biases" and own not in LIMITS and f"{path}.scales" not in tensors:
                self.plain[name] = a
        self.tensors = {self.named(name): a for name, a in self.plain.items()}
        groups = {}
        for path, codes in self.codes.items():
            module, bits = self.named(path), bits_of(path)
            groups.setdefault((bits, path in self.clips), []).append(module)
            self.tensors[f"{module}.weight_scale"] = self.scales[path]
            if bits == 8:
                self.tensors[f"{module}.weight"] = mx.array(codes.astype(np.int8))
            else:
                self.tensors[f"{module}.weight_packed"] = mx.array(packed(codes, bits)).view(mx.int32)
                self.tensors[f"{module}.weight_shape"] = mx.array(np.array(codes.shape))
            for own, scale in zip(("input_scale", "output_scale"), self.clips.get(path, ()), strict=False):
                self.tensors[f"{module}.{own}"] = mx.array(scale)
        table = self.named(f"{TEXT}embed_tokens")
        self.tensors |= {k.replace(table, "lm_head"): a for k, a in self.tensors.items() if k.startswith(f"{table}.")}
        self.tensors["model.audio_tower.output_proj.weight"] = mx.zeros((4, 4))

        def scheme(bits):
            return {"num_bits": bits, "type": "int", "symmetric": True, "dynamic": False}
        self.config = {**config, "tie_word_embeddings": False, "quantization_config": {
            "quant_method": "compressed-tensors", "config_groups": {f"group_{i}": {
                "weights": scheme(bits), "targets": sorted(modules) + ["re:.*lm_head$"] * (bits == 2),
                "input_activations": scheme(8) if clipped else None,
                "output_activations": scheme(8) if clipped else None}
                for i, ((bits, clipped), modules) in enumerate(sorted(groups.items()))}}}
        del self.config["quantization"]
        self.config["vision_config"].pop("use_clipped_linears")
        for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            (directory / name).write_text("{}")
        (directory / "chat_template.jinja").write_text("{{ messages }}")
        self.save()

    @staticmethod
    def named(name):
        """The mobile checkpoint's name of an MLX name."""
        return name.replace(TEXT, "model.language_model.") if name.startswith(TEXT) else f"model.{name}"

    def save(self):
        mx.save_safetensors(str(self.directory / "model.safetensors"), self.tensors)
        (self.directory / "config.json").write_text(json.dumps(self.config))


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """(the made-up checkpoint, {part: (its MLX checkpoint's directory, config, tensors)})."""
    root = tmp_path_factory.mktemp("mobile")
    for name in ("tiny", "source"):
        (root / name).mkdir()
    mobile, parts = Mobile(root / "source", root / "tiny"), {}
    for part in ("text", "vision"):
        getattr(checkpoint, part)(mobile.directory, root / part)
        parts[part] = (root / part, json.loads((root / part / "config.json").read_text()),
                       mx.load(str(root / part / "model.safetensors")))
    return mobile, parts


@pytest.fixture
def source(tmp_path):
    """A made-up checkpoint a test may damage."""
    for name in ("tiny", "source"):
        (tmp_path / name).mkdir()
    return Mobile(tmp_path / "source", tmp_path / "tiny")


def settings(config, path):
    q = config["quantization"]
    return q.get(path, {k: q[k] for k in ("group_size", "bits")})


@pytest.mark.parametrize("part, bits", [("text", 2), ("text", 4), ("text", 8), ("vision", 8)])
def test_every_code_and_value_survives(written, part, bits):
    mobile, (_, config, tensors) = written[0], written[1][part]
    paths = [p for p in mobile.codes if p.startswith(PICTURES) == (part == "vision") and bits_of(p) == bits]
    assert paths
    for path in paths:
        weight, scales, biases = (tensors[f"{path}.{own}"] for own in ("weight", "scales", "biases"))
        codes, scale = mobile.codes[path], np.array(mobile.scales[path].astype(mx.float32))
        assert settings(config, path) == {"group_size": 64, "bits": bits}
        assert np.array_equal(unpacked(weight, bits), codes)
        assert scales.dtype == biases.dtype == mx.bfloat16
        # In fp32 the products are exact, so MLX's own reading of the matrix must give them to the last bit.
        values = mx.dequantize(weight, scales.astype(mx.float32), biases.astype(mx.float32), group_size=64, bits=bits)
        assert np.array_equal(np.array(values), codes * np.repeat(scale, codes.shape[1] // scale.shape[1], axis=1))


def test_the_limits_are_the_range_of_8_bit_activations(written):
    mobile, parts = written
    seen = set()
    for path, scales in mobile.clips.items():
        part = "vision" if path.startswith(PICTURES) else "text"
        owner = path.removesuffix(".linear")
        for side, scale in zip(("input", "output"), scales, strict=True):
            for end, code in (("min", -128), ("max", 127)):
                found = parts[part][2][f"{owner}.{side}_{end}"]
                assert found.shape == (() if part == "vision" else (1,)) and found.dtype == mx.bfloat16
                assert found.item() == mx.array(code * scale, mx.float32).astype(mx.bfloat16).item()
        seen.add(part)
    assert seen == {"text", "vision"}


@pytest.mark.parametrize("part", ["text", "vision"])
def test_nothing_else_is_written_and_nothing_is_lost(written, part):
    mobile, (_, _, tensors) = written[0], written[1][part]

    def own(names):
        return {n for n in names if n.startswith(PICTURES) == (part == "vision")}
    plain, codes, clips = own(mobile.plain), own(mobile.codes), own(mobile.clips)
    assert set(tensors) == (plain | {f"{p}.{t}" for p in codes for t in ("weight", "scales", "biases")}
                            | {f"{p.removesuffix('.linear')}.{limit}" for p in clips for limit in LIMITS})
    for name in plain:
        assert tensors[name].dtype == mx.bfloat16 and mx.array_equal(tensors[name], mobile.plain[name]).item()


def test_the_config_is_the_source_s_in_mlx_s_terms(written):
    mobile, parts = written
    (text, config, _), (_, pictures, _) = parts["text"], parts["vision"]
    kept = {k: v for k, v in mobile.config.items() if k not in ("quantization_config", "tie_word_embeddings")}
    assert {k: v for k, v in config.items() if k not in ("quantization", "tie_word_embeddings")} == kept
    assert config["tie_word_embeddings"] and config["text_config"]["tie_word_embeddings"]
    assert {k: v for k, v in config["quantization"].items() if not isinstance(v, dict)} == {
        "group_size": 64, "bits": 4, "mode": "affine"}
    assert {k for k, v in config["quantization"].items() if isinstance(v, dict)} == {
        p for p in mobile.codes if not p.startswith(PICTURES) and bits_of(p) != 4}
    assert pictures["quantization"] == {"group_size": 64, "bits": 8, "mode": "affine"}
    assert pictures["vision_config"] == {**kept["vision_config"], "use_clipped_linears": True}
    assert sorted(p.name for p in text.iterdir()) == ["chat_template.jinja", "config.json", "generation_config.json",
                                                      "model.safetensors", "tokenizer.json", "tokenizer_config.json"]


def test_the_package_authors_and_loads_what_is_written(written):
    mobile, parts = written
    text = parts["text"][0]
    spec = authoring.author(text, components={vision.NAME: parts["vision"][0]})
    assert spec.component(vision.NAME).quantization["bits"] == 8
    logits = loaded(text, FAMILY)(mx.array([[1, 2, 3]]))
    assert logits.shape == (1, 3, 1024) and mx.isfinite(logits).all().item()


LAYER = "model.language_model.layers.1.mlp.down_proj"
GATE = "model.language_model.layers.1.per_layer_input_gate"


def drop(name):
    return lambda m: m.tensors.pop(name)


def put(name, value):
    return lambda m: m.tensors.update({name: value})


def group(m, bits):
    return next(g for g in m.config["quantization_config"]["config_groups"].values()
                if g["weights"]["num_bits"] == bits and g["input_activations"])


@pytest.mark.parametrize("damage, message", [
    (drop(f"{LAYER}.weight_scale"), f"{LAYER} has codes and no weight_scale"),
    (drop(f"{GATE}.weight_scale"), f"{GATE} has codes and no weight_scale"),
    (drop(f"{LAYER}.weight_shape"), f"{LAYER} has packed codes and no weight_shape"),
    (drop(f"{LAYER}.weight_packed"), f"{LAYER} has a weight_scale and no codes"),
    (drop(f"{LAYER}.output_scale"), f"{LAYER} has the scale of its input or of its output, not both"),
    (put(f"{LAYER}.weight_zero_point", mx.zeros((256, 1))), f"{LAYER} has weight_zero_point: only symmetric"),
    (put(f"{LAYER}.weight_shape", mx.array([256, 768])), "768 codes in 256 rows of 32 words, which is not 2, 4 or 8"),
    (put(f"{LAYER}.weight_shape", mx.array([256, 256])), f"{LAYER} has 4 bits by its tensors and 2 by the config"),
    (put(f"{LAYER}.weight_scale", mx.ones((256, 3), mx.bfloat16)), "512 columns with 3 scales a row do not split"),
    (lambda m: [m.tensors.pop(k) for k in list(m.tensors) if k.startswith(f"{LAYER}.")],
     f"lacks 1 modules its config names, {LAYER} the first"),
    (put("lm_head.weight_scale", mx.ones((1024, 1), mx.bfloat16)), "the LM head is not a copy of the token embeddings"),
    (lambda m: group(m, 2)["weights"].update(symmetric=False), "weights that are not symmetric integers"),
    (lambda m: group(m, 2)["output_activations"].update(num_bits=16), "output_activations of 16 bits, not 8"),
    (lambda m: m.config["quantization_config"].update(quant_method="gptq"), "method 'gptq', not 'compressed-tensors'"),
    (lambda m: m.config.pop("quantization_config"), "method None, not 'compressed-tensors'"),
], ids=["no-scale", "no-8-bit-scale", "no-shape", "no-codes", "one-limit", "zero-point", "odd-width", "other-bits",
        "uneven-scales", "no-layer", "own-head", "asymmetric", "wide-activations", "other-method", "not-quantized"])
def test_a_wrong_source_is_refused(source, damage, message):
    damage(source)
    source.save()
    with pytest.raises(MobileError, match=re.escape(message)):
        checkpoint.text(source.directory, source.directory.parent / "out")
    assert not (source.directory.parent / "out").exists()


def test_a_download_that_is_not_whole_is_refused(source, capsys):
    out, weights = source.directory.parent / "out", source.directory / "model.safetensors"
    index = source.directory / "model.safetensors.index.json"

    def refused(command="text"):
        assert __main__.main([command, str(source.directory), "-o", str(out)]) == 1
        assert not out.exists()
        return capsys.readouterr().err
    index.write_text(json.dumps({"weight_map": {"a": "model.safetensors", "b": "model-2.safetensors"}}))
    assert "lacks model-2.safetensors: the download is not complete" in refused()
    index.unlink()
    (source.directory / "tokenizer.json").rename(source.directory / "kept")
    assert "no tokenizer.json" in refused()
    whole = weights.read_bytes()
    weights.write_bytes(whole[:len(whole) // 2])
    assert "is shorter than its header states: the download is not complete" in refused()
    weights.write_bytes(whole[:20])
    assert "is shorter than its header states: the download is not complete" in refused()
    shutil.rmtree(source.directory)
    assert "holds no config.json" in refused("vision")


def test_a_checkpoint_without_pictures_gives_no_encoder(source):
    source.tensors = {k: v for k, v in source.tensors.items() if "vision" not in k}
    for g in source.config["quantization_config"]["config_groups"].values():
        g["targets"] = [t for t in g["targets"] if "vision" not in t]
    source.save()
    with pytest.raises(MobileError, match="holds no tensors under model.vision_tower. or model.embed_vision."):
        checkpoint.vision(source.directory, source.directory.parent / "out")


def test_a_directory_in_use_is_left_alone(source, tmp_path, capsys):
    out = tmp_path / "out"
    assert __main__.main(["text", str(source.directory), "-o", str(out)]) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert __main__.main(["vision", str(source.directory), "-o", str(out)]) == 1
    assert "exists already" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_a_row_must_split_into_groups():
    with pytest.raises(MobileError, match="96 columns with 1 scales a row do not split into groups of 64"):
        affine(mx.zeros((2, 12), mx.uint32), mx.ones((2, 1)), 4)
