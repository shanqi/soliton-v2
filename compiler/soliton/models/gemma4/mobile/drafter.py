"""The drafter trained with Google's mobile checkpoint, from the LiteRT-LM file that holds it
(litert-community/gemma-4-E2B-it-litert-lm, gemma-4-E2B-it_coreai_4k.litertlm). Its layers are a Core AI program, and
its token embeddings, stored by cluster, three constants of a TensorFlow Lite model beside it. The published drafter
(google/gemma-4-E2B-it-assistant) has the same shape and other weights: its config.json describes this one too.

Core AI's Python package (coreai-core, Apple, BSD-3-Clause) reads the program and gives its text. The program names none
of its weights, so each gets its name from its place: the operations that hold one come in the order the drafter runs
them, and their kinds, their count and the gate that a GELU follows must be those of the drafter."""
import json
import pathlib
import re
import tempfile
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from ..assistant import ORDERING
from . import MobileError, affine, limits, litert, quantization, write

PROGRAM, EMBEDDINGS = "tf_lite_mtp_drafter", "tf_lite_mtp_aux"           # the sections' model_type
GRAPH, PACKAGE = "mtp_drafter", "coreai-core==1.0.0"
TABLE, CENTROIDS = "model.embed_tokens", "masked_embedding.centroids"
NORM, MATRIX, SCALAR = "norm", "matrix", "scalar"
LAYER = (("input_layernorm", NORM), ("self_attn.q_proj", MATRIX), ("self_attn.q_norm", NORM),
         ("self_attn.o_proj", MATRIX), ("post_attention_layernorm", NORM), ("pre_feedforward_layernorm", NORM),
         ("mlp.gate_proj", MATRIX), ("mlp.up_proj", MATRIX), ("mlp.down_proj", MATRIX),
         ("post_feedforward_layernorm", NORM), ("layer_scalar", SCALAR))
DTYPES = {"f16": "<f2", "f32": "<f4", "si8": "i1", "ui8": "u1", "si32": "<i4"}
SIGN = {4: 0x88, 8: 0x80}                              # flips the sign bit of each code of a byte: q to q + 2^(b−1)

OPERATION = re.compile(r"%(\w+) = coreai\.(?:decomposable\.)?(\w+)(?: @(\w+))?(.*)")
CONSTANT = re.compile(r"dense(?:_resource)?<(.*)> : tensor<(?:([\dx]+)x)?(\w+)>")


def order(layers):
    """[(name, kind)] of the drafter's weights, in the order it runs them."""
    return [("pre_projection", MATRIX),
            *((f"model.layers.{i}.{name}", kind) for i in range(layers) for name, kind in LAYER),
            ("model.norm", NORM), (CENTROIDS, MATRIX), ("post_projection", MATRIX)]


class Operation(NamedTuple):
    kind: str
    function: str
    operands: list
    text: str


class Graph:
    """The operations of the graph `name` in a program's text, by the value each gives, in order."""

    def __init__(self, text, name):
        start = text.find(f"@{name}(")
        if start < 0:
            raise MobileError(f"the program has no graph {name}")
        body, _, rest = text[start:].partition("\n  }")
        self.operations, self.users = {}, {}
        for line in body.splitlines():
            if m := OPERATION.search(line):
                result, kind, function, detail = m.groups()
                operands = re.findall(r"%(\w+)", detail) if kind != "constant" else []
                self.operations[result] = Operation(kind, function or "", operands, detail)
                for value in operands:
                    self.users.setdefault(value, []).append(result)
        # The data of the large constants follows the graphs, a line each: `name: "0x<4 bytes of alignment><data>"`.
        self.data = {}
        for line in rest.splitlines():
            key, found, digits = line.partition(': "0x')
            if found:
                self.data[key.strip()] = digits.partition('"')[0]

    def kind(self, value):
        """The kind of the operation that gives `value`; "" for an input of the graph."""
        return self.operations[value].kind if value in self.operations else ""

    def constant(self, value):
        """(element type, shape, array) of a constant. Codes of 4 bits stay packed, two a byte, the first one low."""
        m = CONSTANT.search(self.operations[value].text) if self.kind(value) == "constant" else None
        if m is None:
            raise MobileError(f"%{value} is not a constant the program states")
        stored, shape, kind = m[1], tuple(int(n) for n in m[2].split("x")) if m[2] else (), m[3]
        if kind != "si4" and kind not in DTYPES:
            raise MobileError(f"%{value} has the element type {kind}, which no weight of a drafter has")
        packed = kind == "si4"
        dtype, count = np.dtype("u1" if packed else DTYPES[kind]), int(np.prod(shape))
        count = (count + 1) // 2 if packed else count
        if stored not in self.data:
            try:
                number = float(stored)
            except ValueError as e:
                raise MobileError(f"%{value} is {stored}, whose values the program does not hold") from e
            if packed and number:
                raise MobileError(f"%{value} is 4-bit codes, all {stored}, which this reader does not expand")
            return kind, shape, np.full((count,) if packed else shape, number, dtype)
        found = np.frombuffer(bytes.fromhex(self.data[stored])[4:], dtype)
        if len(found) < count:
            raise MobileError(f"%{value} has {len(found)} of its {count} values: the program is not whole")
        return kind, shape, found[:count] if packed else found[:count].reshape(shape)

    def limit(self, value):
        return float(self.constant(value)[2])

    def before(self, value):
        """The (least, greatest) a value is clipped to: min(max(x, least), greatest), then only reshaped."""
        while self.kind(value) == "reshape":
            value = self.operations[value].operands[0]
        if self.kind(value) != "broadcasting_minimum":
            return None
        inner, greatest = self.operations[value].operands
        if self.kind(inner) != "broadcasting_maximum":
            return None
        return self.limit(self.operations[inner].operands[1]), self.limit(greatest)

    def after(self, value):
        """(the value after the clip that follows `value`, its (least, greatest)), or (value, None) without one."""
        for low in self.users.get(value, ()):
            for high in self.users.get(low, ()) if self.kind(low) == "broadcasting_maximum" else ():
                if self.kind(high) == "broadcasting_minimum":
                    return high, self.before(high)
        return value, None

    def matrix(self, operation):
        """The value a matmul multiplies by, transposed, when it is a weight: a constant, or codes with scales."""
        by = operation.operands[1]
        weight = self.operations[by].operands[0] if self.kind(by) == "transpose" else None
        return weight if self.kind(weight) in ("constant", "blockwise_shift_scale") else None

    def weights(self):
        """[(kind, the value its operation gives, the value that holds it)] of the graph's weights, in order."""
        found = []
        for value, operation in self.operations.items():
            if operation.kind == "invoke" and operation.function.startswith("rms_norm"):
                found.append((NORM, value, operation.operands[1]))
            elif operation.kind == "broadcasting_batch_matmul" and (weight := self.matrix(operation)):
                found.append((MATRIX, value, weight))
            elif operation.kind == "broadcasting_mul" and self.kind(operation.operands[1]) == "constant":
                found.append((SCALAR, value, operation.operands[1]))
        return found


def floats(array, shape=None):
    return mx.array(array if shape is None else array.reshape(shape)).astype(mx.float16)


def quantized(graph, name, value):
    """(bits, tensors) of a matrix the program holds as codes and scales."""
    codes, scale, *shifts = graph.operations[value].operands
    if any(graph.constant(shift)[2].any() for shift in shifts):
        raise MobileError(f"{name} has a zero point or an offset; only symmetric codes are supported")
    kind, (rows, _), packed = graph.constant(codes)
    if kind not in ("si4", "si8"):
        raise MobileError(f"{name} has codes of the type {kind}, not si4 or si8")
    bits = int(kind.removeprefix("si"))
    words = np.frombuffer(packed.tobytes(), "u1") ^ SIGN[bits]
    return bits, affine(mx.array(words.reshape(rows, -1)).view(mx.uint32), floats(graph.constant(scale)[2]), bits)


def layers(text, count):
    """({path: bits}, tensors) of the drafter's `count` layers, its projections and its clusters' centroids, from the
    text of its program."""
    graph, names, bits, out = Graph(text, GRAPH), order(count), {}, {}
    weights = graph.weights()
    if [kind for kind, *_ in weights] != [kind for _, kind in names]:
        raise MobileError(f"the program's {len(weights)} weights are not the {len(names)} of a drafter of {count} "
                          "layers, in its order")
    for (name, kind), (_, value, weight) in zip(names, weights, strict=True):
        if kind == SCALAR:
            out[name] = floats(graph.constant(weight)[2], (1,))
        elif graph.kind(weight) == "constant":
            out[f"{name}.weight"] = floats(graph.constant(weight)[2])
        else:
            bits[name], tensors = quantized(graph, name, weight)
            inputs = graph.before(graph.operations[value].operands[0])
            clipped, outputs = graph.after(value)
            if inputs is None or outputs is None:
                raise MobileError(f"{name} is not clipped before and after, as every projection of the drafter is")
            if ("gelu" in map(graph.kind, graph.users.get(clipped, ()))) != name.endswith("gate_proj"):
                raise MobileError(f"{name} is not where a drafter has it: a GELU follows the gate, and only the gate")
            out |= {f"{name}.{own}": a for own, a in (tensors | limits(inputs, outputs, mx.float16)).items()}
    return bits, out


def embeddings(constants, config):
    """The token embeddings and the order of the tokens in their clusters, from the constants of the model that looks
    them up: one row a token, cluster by cluster, codes within 4 bits in 8."""
    text, clusters = config["text_config"], config["num_centroids"]
    tokens, width = text["vocab_size"], text["hidden_size"]
    by_cluster = (clusters, tokens // clusters)

    def one(kind, shape):
        found = [data for k, s, data in constants if (k, s) == (kind, shape)]
        if len(found) != 1:
            raise MobileError(f"{len(found)} constants of the drafter's embeddings are {kind} of the shape {shape}, "
                              "not one")
        return found[0]
    ordering = np.frombuffer(one("int32", by_cluster), "<i4")
    scales = np.frombuffer(one("float32", by_cluster), "<f4")
    codes = np.frombuffer(one("int8", (*by_cluster, width)), "i1").reshape(tokens, width)
    if not np.array_equal(np.sort(ordering), np.arange(tokens)):
        raise MobileError("the drafter's clusters do not hold every token once")
    if codes.min() < -8 or codes.max() > 7:
        raise MobileError("the drafter's embeddings have codes beyond 4 bits")
    place = np.argsort(ordering)
    rows = (codes[place] + 8).astype("u1")
    words = mx.array(rows[:, ::2] | rows[:, 1::2] << 4).view(mx.uint32)
    table = affine(words, floats(scales[place], (tokens, 1)), 4)
    return {**{f"{TABLE}.{own}": a for own, a in table.items()}, ORDERING: mx.array(ordering.astype(np.int32))}


def program_text(files):
    """The text of a Core AI program, from the files of its .aimodel folder."""
    try:
        from coreai.authoring import AIModelAsset
    except ImportError as e:
        raise MobileError(f"the drafter is a Core AI program, which Apple's package reads: pip install {PACKAGE} "
                          f"({e})") from e
    with tempfile.TemporaryDirectory() as directory:
        folder = pathlib.Path(directory).resolve() / "drafter.aimodel"
        for name, data in files.items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder):
                raise MobileError(f"the Core AI program names a file outside its folder: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not AIModelAsset.is_valid(folder):
            raise MobileError("the drafter's section holds no valid Core AI program")
        return str(AIModelAsset.load(folder).program)


def assistant(source, config, directory):
    """Write the drafter in the LiteRT-LM file `source`, described by the published drafter's config.json `config`."""
    config = json.loads(pathlib.Path(config).read_text())
    if (kind := config.get("model_type")) != "gemma4_assistant":
        raise MobileError(f"the config is of a {kind!r} model, not of the published drafter (gemma4_assistant)")
    program, table = litert.sections(source, (PROGRAM, EMBEDDINGS))
    bits, out = layers(program_text(litert.program(program)), config["text_config"]["num_hidden_layers"])
    out |= embeddings(litert.tensors(table), config)
    write(directory, out, {**config, "quantization": {**quantization(bits, 4), CENTROIDS: False}})
