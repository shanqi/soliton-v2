"""The drafter's MLX checkpoint made of a LiteRT-LM file (mobile/drafter.py and mobile/litert.py), on a made-up one: the
tiny drafter with random codes of 4 and 8 bits, as the text of a Core AI program written the way Core AI's package
writes one, in the containers the real file has. Core AI's package itself is not needed: what it gives, the program's
text, is what the made-up program's file holds."""
import hashlib
import json
import re
import struct
import sys
import types

import mlx.core as mx
import numpy as np
import pytest

from soliton import authoring
from soliton.models.gemma4 import assistant
from soliton.models.gemma4.limits import LIMITS
from soliton.models.gemma4.mobile import MobileError, __main__, drafter, litert

from .configs import tiny_assistant, write_tiny
from .test_mobile import settings, unpacked

WIDTH, INNER, WIDE, MAIN, TOKENS, CLUSTERS = 128, 256, 64, 256, 1024, 32


def flatbuffer(root, identifier=b""):
    """The bytes of a FlatBuffer. A table is {field number: value}; a value a number as (struct's letter, number), a
    list of numbers as (letter, list), a table, a list of tables, a string or bytes."""
    out = bytearray(4) + identifier

    def begin(data=b"", to=8):
        out.extend(bytes(-len(out) % to))
        out.extend(data)
        return len(out) - len(data)

    def link(at, value):
        struct.pack_into("<I", out, at, add(value) - at)

    def add(value):
        if isinstance(value, dict):
            count = max(value, default=-1) + 1
            fields = begin(struct.pack(f"<{2 + count}H", 4 + 2 * count, 8 + 8 * count,
                                       *(8 + 8 * i if i in value else 0 for i in range(count))))
            at = begin(bytes(8 + 8 * count))
            struct.pack_into("<i", out, at, at - fields)
            for i, v in value.items():
                if isinstance(v, tuple) and not isinstance(v[1], list):
                    struct.pack_into(f"<{v[0]}", out, at + 8 + 8 * i, v[1])
                else:
                    link(at + 8 + 8 * i, v)
            return at
        if isinstance(value, list):
            at = begin(struct.pack("<I", len(value)) + bytes(4 * len(value)))
            for i, v in enumerate(value):
                link(at + 4 + 4 * i, v)
            return at
        if isinstance(value, tuple):
            return begin(struct.pack(f"<I{len(value[1])}{value[0]}", len(value[1]), *value[1]))
        data = value.encode() if isinstance(value, str) else value
        return begin(struct.pack("<I", len(data)) + data)
    link(0, root)
    return bytes(out)


def coreai(files, version=1):
    """The container of a .aimodel folder's `files`, behind its size: the manifest, then their bytes."""
    def manifest(start):
        at, listed = 0, []
        for name, data in files.items():
            listed.append({0: name, **({1: ("Q", at)} if at else {}), 2: ("Q", len(data))})
            at += len(data)
        return flatbuffer({0: ("I", version), 1: ("Q", start), 2: listed}, b"LCAI")
    start = 4 + len(manifest(0))
    return struct.pack("<I", start - 4) + manifest(start) + b"".join(files.values())


def tflite(constants, behind=()):
    """A TensorFlow Lite model of `constants` ([(type's number, array)]); those numbered in `behind` lie behind it."""
    def model(starts):
        buffers = [{}] + [{1: ("Q", starts[i]), 2: ("Q", a.nbytes)} if i in behind else {0: a.tobytes()}
                          for i, (_, a) in enumerate(constants)]
        found = [{0: ("i", list(a.shape)), 1: ("b", kind), 2: ("I", i + 1), 3: f"constant{i}"}
                 for i, (kind, a) in enumerate(constants)]
        return flatbuffer({0: ("I", 3), 2: [{0: [{0: ("i", [1]), 1: ("b", 2)}]}, {0: found}], 4: buffers})
    starts, at = {i: 0 for i in behind}, len(model({i: 0 for i in behind}))
    for i in behind:
        starts[i], at = at, at + constants[i][1].nbytes
    return model(starts) + b"".join(constants[i][1].tobytes() for i in behind)


def litertlm(path, sections, digest=lambda data: hashlib.sha256(data).hexdigest()):
    """A LiteRT-LM file of `sections` ({model_type: bytes})."""
    at, listed, body = 4096, [], b""
    for kind, data in sections.items():
        items = {"model_type": kind, "sha256": digest(data)}
        listed.append({0: [{0: "speed", 1: ("B", 4), 2: {0: ("i", 1)}}, *(
            {0: k, 1: ("B", litert.STRING), 2: {0: v}} for k, v in items.items())],
            1: ("Q", at + len(body)), 2: ("Q", at + len(body) + len(data)), 3: ("b", 3)})
        body += data + bytes(-len(data) % 64)
    header = flatbuffer({1: {0: listed}})
    start = b"LITERTLM" + struct.pack("<3IIQ", 1, 5, 0, 0, 32 + len(header)) + header
    assert len(start) <= at
    path.write_bytes(start + bytes(at - len(start)) + body)
    return path


class Drafter:
    """A made-up drafter: `codes`, `scales` and `clips` by layer, the other tensors `plain`, the text of its program,
    and the constants its token embeddings are stored in."""

    def __init__(self):
        self.rng, self.count, self.lines, self.data = np.random.default_rng(3), 0, [], {}
        self.codes, self.scales, self.clips, self.plain = {}, {}, {}, {}
        self.order = self.rng.permutation(TOKENS).astype(np.int32)
        self.rows = self.rng.integers(-8, 8, (TOKENS, WIDTH)).astype(np.int8)
        self.row_scales = self.rng.uniform(0.01, 0.1, TOKENS).astype(np.float16).astype(np.float32)
        self.layers()

    def give(self, kind, *operands, more="", types=" : (tensor<1xf16>) -> tensor<1xf16>"):
        self.count += 1
        given = f"({', '.join(operands)}) " if kind.startswith("invoke") else " " + ", ".join(operands)
        self.lines.append(f"    %{self.count} = coreai.{kind}{given}{more}{types}")
        return f"%{self.count}"

    def constant(self, value, shape=(), kind="f16"):
        """A constant: one number for every place, or the bytes of an array."""
        if isinstance(value, bytes):
            name = f"resource_{len(self.data)}"
            self.data[name], value = value, f"_resource<{name}>"
        else:
            value = f"<{value:e}>" if kind == "f16" else f"<{value}>"
        shape = "".join(f"{n}x" for n in shape)
        return self.give(f"constant dense{value}", types=f": tensor<{shape}{kind}>")

    def norm(self, name, x, width):
        self.plain[f"{name}.weight"] = scale = self.rng.uniform(0.5, 1.5, width).astype("<f2")
        return self.give(f"invoke @rms_norm_{width % 3}", x, self.constant(scale.tobytes(), (width,)))

    def clip(self, x, scale):
        limits = [float(np.float16(code * scale)) for code in (-128, 127)]
        low = self.give("decomposable.broadcasting_maximum", x, self.constant(limits[0]))
        return self.give("decomposable.broadcasting_minimum", low, self.constant(limits[1])), limits

    def matmul(self, x, weight):
        turned = self.give("transpose", weight, self.constant("[1, 0]", (2,), "ui32"))
        return self.give("decomposable.broadcasting_batch_matmul", x, turned)

    def projection(self, name, x, rows, columns, bits):
        codes = self.rng.integers(-2 ** (bits - 1), 2 ** (bits - 1), (rows, columns)).astype(np.int8)
        scale = self.rng.uniform(0.001, 0.1, (rows, 1)).astype("<f2")
        data = codes.tobytes() if bits == 8 else ((codes[:, ::2] & 15) | (codes[:, 1::2] & 15) << 4).astype(
            np.uint8).tobytes()
        zeros = bytes(rows // 2) if bits == 4 else None
        weight = self.give("blockwise_shift_scale", self.constant(data, codes.shape, f"si{bits}"),
                           self.constant(scale.tobytes(), scale.shape),
                           self.constant(zeros if zeros else 0, scale.shape, f"si{bits}"),
                           self.constant(0.0, scale.shape))
        x, before = self.clip(x, self.rng.uniform(0.01, 0.5))
        if name.endswith("o_proj"):
            x = self.give("reshape", x, self.constant("[1, 256]", (2,), "ui32"))
        y, after = self.clip(self.matmul(x, weight), self.rng.uniform(0.01, 0.5))
        self.codes[name], self.scales[name], self.clips[name] = codes, scale, (*before, *after)
        return y

    def layers(self):
        x = self.projection("pre_projection", "%arg0", WIDTH, 2 * MAIN, 8)
        for i in range(4):
            layer, head = f"model.layers.{i}", 128 if i == 3 else WIDE
            y = self.norm(f"{layer}.input_layernorm", x, WIDTH)
            y = self.projection(f"{layer}.self_attn.q_proj", y, 4 * head, WIDTH, 8)
            y = self.norm(f"{layer}.self_attn.q_norm", y, head)
            # The queries by the keys the main model lent: a product of two values, neither of them a weight.
            y = self.give("decomposable.broadcasting_mul", y, "%arg2")
            y = self.matmul(y, self.give("slice", "%arg1", self.constant("[0, 0]", (2,), "si32")))
            y = self.projection(f"{layer}.self_attn.o_proj", y, WIDTH, 4 * head, 8)
            y = self.norm(f"{layer}.post_attention_layernorm", y, WIDTH)
            x = self.give("decomposable.broadcasting_add", x, y)
            y = self.norm(f"{layer}.pre_feedforward_layernorm", x, WIDTH)
            gate = self.projection(f"{layer}.mlp.gate_proj", y, INNER, WIDTH, 4)
            up = self.projection(f"{layer}.mlp.up_proj", y, INNER, WIDTH, 4)
            y = self.give("decomposable.broadcasting_mul", self.give("gelu", gate, more=" approximate = <tanh>"), up)
            y = self.projection(f"{layer}.mlp.down_proj", y, WIDTH, INNER, 4)
            y = self.norm(f"{layer}.post_feedforward_layernorm", y, WIDTH)
            x = self.give("decomposable.broadcasting_add", x, y)
            scalar = np.float16(self.rng.uniform(0.5, 1.5))
            self.plain[f"{layer}.layer_scalar"] = np.array([scalar])
            x = self.give("decomposable.broadcasting_mul", x, self.constant(float(scalar)))
        x = self.norm("model.norm", x, WIDTH)
        centroids = self.rng.standard_normal((CLUSTERS, WIDTH)).astype("<f2")
        self.plain["masked_embedding.centroids.weight"] = centroids
        self.matmul(x, self.constant(centroids.tobytes(), centroids.shape))
        self.projection("post_projection", x, MAIN, WIDTH, 8)

    def text(self):
        helper = "  coreai.graph private noinline @rms_norm_0(%arg0: tensor<1xf16>) -> tensor<1xf16> {\n" \
                 "    %0 = coreai.constant dense<9.99999997E-7> : tensor<f32>\n  }\n"
        data = ",\n".join(f'      {name}: "0x10000000{value.hex().upper()}"' for name, value in self.data.items())
        return ("module {\n" + helper + "  coreai.graph @mtp_drafter(%arg0: tensor<1xf32>, %arg1: tensor<1xf16>) {\n"
                + "\n".join(self.lines) + "\n    coreai.output %1 : tensor<1xf16>\n  }\n}\n\n{-#\n  dialect_resources: "
                "{\n    builtin: {\n" + data + "\n    }\n  }\n#-}\n")

    def constants(self):
        shape = (CLUSTERS, TOKENS // CLUSTERS)
        return [(2, self.order.reshape(shape)), (0, self.row_scales[self.order].reshape(shape)),
                (9, self.rows[self.order].reshape(*shape, WIDTH))]

    def sections(self):
        # The program's model is only what its container follows, up to a multiple of 8.
        model = tflite([(2, np.arange(3, dtype=np.int32))])
        folder = {"metadata.json": b"{}", "main.mlirb": self.text().encode()}
        return {drafter.PROGRAM: model + bytes(-len(model) % 8) + coreai(folder),
                drafter.EMBEDDINGS: tflite(self.constants(), behind=(2,))}


@pytest.fixture
def program(monkeypatch):
    """Core AI's package as far as the drafter needs it: the text of the made-up program."""
    monkeypatch.setattr(drafter, "program_text", lambda files: files["main.mlirb"].decode())


@pytest.fixture
def published(tmp_path):
    """The published drafter's config.json, which has no quantization."""
    path = tmp_path / "published.json"
    path.write_text(json.dumps(tiny_assistant(bits=None)))
    return path


@pytest.fixture
def made():
    return Drafter()


def test_the_drafter_comes_out_as_it_went_in(made, program, published, tmp_path):
    out = tmp_path / "drafter"
    file = litertlm(tmp_path / "model.litertlm", {"tf_lite_embedder": b"other", **made.sections()})
    assert __main__.main(["assistant", str(file), "--config", str(published), "-o", str(out)]) == 0
    config, tensors = json.loads((out / "config.json").read_text()), mx.load(str(out / "model.safetensors"))
    codes = {**made.codes, "model.embed_tokens": made.rows}
    scales = {**made.scales, "model.embed_tokens": made.row_scales[:, None]}
    for path, own in codes.items():
        bits = 8 if path.endswith(("pre_projection", "post_projection", "q_proj", "o_proj")) else 4
        assert settings(config, path) == {"group_size": 64, "bits": bits}
        weight, scale, bias = (tensors[f"{path}.{t}"] for t in ("weight", "scales", "biases"))
        assert np.array_equal(unpacked(weight, bits), own)
        assert scale.dtype == bias.dtype == mx.float16
        values = mx.dequantize(weight, scale.astype(mx.float32), bias.astype(mx.float32), group_size=64, bits=bits)
        assert np.array_equal(np.array(values), own * scales[path].astype(np.float32))
    for path, clips in made.clips.items():
        found = [tensors[f"{path}.{limit}"] for limit in LIMITS]
        assert [a.item() for a in found] == list(clips)
        assert {(a.shape, a.dtype) for a in found} == {((), mx.float16)}
    for name, own in made.plain.items():
        assert tensors[name].dtype == mx.float16 and np.array_equal(np.array(tensors[name]), own)
    assert np.array_equal(np.array(tensors[assistant.ORDERING]), made.order)
    assert set(tensors) == (set(made.plain) | {assistant.ORDERING} | {f"{p}.{limit}" for p in made.clips
                            for limit in LIMITS} | {f"{p}.{t}" for p in codes for t in ("weight", "scales", "biases")})
    assert {k: v for k, v in config.items() if k != "quantization"} == json.loads(published.read_text())
    assert config["quantization"] == tiny_assistant()["quantization"]
    main = tmp_path / "main"
    main.mkdir()
    spec = authoring.author(write_tiny(main), components={assistant.NAME: out})
    assert spec.component(assistant.NAME).quantization["overrides"]["masked_embedding.centroids"] is False


def swapped(text):
    """The program with its GELU after the other matrix of a layer's MLP."""
    gate, up = re.search(r"coreai\.gelu (%\d+) .*\n.*broadcasting_mul %\d+, (%\d+)", text).groups()
    return text.replace(f"coreai.gelu {gate} ", f"coreai.gelu {up} ", 1)


@pytest.mark.parametrize("change, message", [
    (lambda t: t.replace("@mtp_drafter(", "@other("), "the program has no graph mtp_drafter"),
    (lambda t: re.sub(r".*invoke @rms_norm.*\n", "", t, count=1), "the program's 47 weights are not the 48 of a "
     "drafter of 4 layers"),
    (swapped, "model.layers.0.mlp.gate_proj is not where a drafter has it"),
    (lambda t: t.replace("dense<0> : tensor<128x1xsi8>", "dense<3> : tensor<128x1xsi8>", 1),
     "pre_projection has a zero point or an offset"),
    (lambda t: t.replace("broadcasting_maximum %arg0", "broadcasting_add %arg0", 1),
     "pre_projection is not clipped before and after"),
    (lambda t: re.sub(r'(resource_0: "0x\w{40})\w+', r"\1", t), "has 16 of its 65536 values: the program is not whole"),
    (lambda t: t.replace("resource_0: ", "resource_: "), "is resource_0, whose values the program does not hold"),
], ids=["no-graph", "a-weight-less", "gate-and-up-swapped", "zero-point", "no-limits", "cut-data", "no-data"])
def test_another_program_is_refused(made, change, message):
    text = made.text()
    assert change(text) != text
    with pytest.raises(MobileError, match=re.escape(message)):
        drafter.layers(change(text), 4)


def test_embeddings_that_are_not_a_drafter_s_are_refused(made):
    config = tiny_assistant(bits=None)

    def refused(message, constants):
        with pytest.raises(MobileError, match=re.escape(message)):
            drafter.embeddings(litert.tensors(tflite(constants)), config)
    ordering, scales, codes = made.constants()
    refused("0 constants of the drafter's embeddings are float32 of the shape (32, 32)", [ordering, codes])
    refused("2 constants of the drafter's embeddings are int32", [ordering, ordering, scales, codes])
    refused("do not hold every token once", [(2, np.zeros_like(ordering[1])), scales, codes])
    refused("codes beyond 4 bits", [ordering, scales, (9, codes[1] + np.int8(1))])


def test_a_file_that_is_wrong_or_not_whole_is_refused(made, program, published, tmp_path, capsys):
    out, file, sections = tmp_path / "drafter", tmp_path / "model.litertlm", made.sections()

    def refused(config=published):
        assert __main__.main(["assistant", str(file), "--config", str(config), "-o", str(out)]) == 1
        assert not out.exists()
        return capsys.readouterr().err
    assert "No such file" in refused()
    file.write_bytes(b"something else entirely")
    assert "is not a LiteRT-LM file" in refused()
    litertlm(file, sections)
    whole = file.read_bytes()
    file.write_bytes(whole[:len(whole) // 2])
    assert "the file is not whole" in refused()
    file.write_bytes(whole[:40])
    assert "the file is not whole" in refused()
    litertlm(file, sections, digest=lambda data: "0" * 64)
    assert "the section tf_lite_mtp_drafter does not match its sha256" in refused()
    litertlm(file, {drafter.PROGRAM: sections[drafter.PROGRAM]})
    assert "has no section tf_lite_mtp_aux" in refused()
    litertlm(file, {**sections, drafter.PROGRAM: tflite([(2, np.arange(3))])})
    assert "holds no Core AI program" in refused()
    litertlm(file, {**sections, drafter.PROGRAM: bytes(8) + coreai({"main.mlirb": b""}, version=2)})
    assert "the Core AI container has version 2, not 1" in refused()
    litertlm(file, sections)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"model_type": "gemma4"}))
    assert "the config is of a 'gemma4' model, not of the published drafter" in refused(other)


def test_core_ai_s_package_reads_the_program(monkeypatch):
    """The folder it is given holds the container's files; without it, or with a file that would leave the folder, the
    reason is named."""
    monkeypatch.setitem(sys.modules, "coreai", None)
    with pytest.raises(MobileError, match="pip install coreai-core==1.0.0"):
        drafter.program_text({})

    class AIModelAsset:
        @staticmethod
        def is_valid(folder):
            return folder.suffix == ".aimodel" and (folder / "main.mlirb").is_file()

        @staticmethod
        def load(folder):
            return types.SimpleNamespace(program=(folder / "main.mlirb").read_text())
    authoring_module = types.ModuleType("coreai.authoring")
    authoring_module.AIModelAsset = AIModelAsset
    monkeypatch.setitem(sys.modules, "coreai", types.ModuleType("coreai"))
    monkeypatch.setitem(sys.modules, "coreai.authoring", authoring_module)
    assert drafter.program_text({"main.mlirb": b"module {}", "parts/a": b""}) == "module {}"
    with pytest.raises(MobileError, match="no valid Core AI program"):
        drafter.program_text({"metadata.json": b"{}"})
    with pytest.raises(MobileError, match="names a file outside its folder: ../main.mlirb"):
        drafter.program_text({"../main.mlirb": b""})
