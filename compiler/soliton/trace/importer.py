"""The importer (04-tracing.md): a capture's events as an IR function. Positional inputs become arguments with roles
(and states), keyword inputs become weight constants named by their parameter paths, constants become inline data,
each primitive becomes an `mlx.<Name>` op with its arguments decoded through the MLX version's argument schema, and a
composite marker becomes its composite op, whose reference function the caller supplies. An MLX affine weight is one
operand: a QuantizedMatmul's scales and biases fold into its weight constant."""
import json
from collections import Counter
from dataclasses import dataclass, field

import mlx.core as mx

from soliton import ir

from .argschemas import DTYPES, SchemaError, decode
from .markers import SOURCE

AFFINE = (".scales", ".biases")
MAX_INLINE = 4096           # elements: a larger constant is a parameter that was not passed as an input


class TraceError(ValueError):
    """Events the importer cannot turn into IR: an unknown primitive or marker, or a graph outside its rules."""


@dataclass
class Imported:
    """An imported function, the parameter path of each weight it reads ({weight id: path}) and its primitive
    histogram (a composite marker counted under its composite's name)."""
    function: ir.Function
    weights: dict
    histogram: Counter = field(default_factory=Counter)


def affine_part(path):
    """Whether a parameter path (or a range of its rows) names an MLX affine weight's scales or biases."""
    return ir.row_range(path)[0].endswith(AFFINE)


def affine_parts(path):
    """The paths of the scales and biases beside affine weight `path`, at its range of rows; None for a path that names
    no weight."""
    base, _ = ir.row_range(path)
    if not base.endswith(".weight"):
        return None
    return [base.removesuffix(".weight") + part + path[len(base):] for part in AFFINE]


def dtype_of(dtype, where):
    if dtype not in DTYPES:
        raise TraceError(f"{where}: dtype {dtype} has no IR form")
    return DTYPES[dtype]


def inline(array, where):
    """A constant's data as JSON-ready numbers, booleans or nested lists."""
    if array.size > MAX_INLINE:
        raise TraceError(f"{where}: a constant of {array.size} elements; parameters must be keyword inputs")
    return (array.astype(mx.float32) if array.dtype == mx.bfloat16 else array).tolist()


def marker_of(arguments, markers, where):
    """The declared marker a CustomKernel records, and its payload; TraceError for any other kernel."""
    name, source = arguments[0], arguments[1]
    at = source.find(SOURCE)
    if at < 0:
        raise TraceError(f"{where}: CustomKernel {name} is not a composite marker; the model package needs an "
                         "override or a composite declaration")
    try:
        payload = json.loads(source[at + len(SOURCE):].split("\n", 1)[0])
    except ValueError as e:
        raise TraceError(f"{where}: CustomKernel {name} has an unreadable marker payload ({e})") from None
    for marker in markers:
        if (payload.get("composite"), payload.get("version")) == (marker.composite, marker.version):
            if not name.startswith(f"custom_kernel_{marker.kernel_name}"):
                raise TraceError(f"{where}: CustomKernel {name} carries the payload of {marker.kernel_name}")
            return marker, payload
    raise TraceError(f"{where}: CustomKernel {name} marks {payload.get('composite')} v{payload.get('version')}, which "
                     "the model package does not declare")


class _Importer:
    def __init__(self, capture, where, weight_id, markers, reference):
        self.version, self.where = capture.mlx, where
        self.weight_id, self.markers, self.reference = weight_id, markers, reference
        self.values, self.ops, self.histogram, self.module = {}, [], Counter(), None
        self.keywords = {n: k for e in capture.events if e["type"] == "keyword_inputs" for k, n in e["keywords"]}

    def declare(self, n, shape, dtype, const=None):
        if n not in self.values:
            self.values[n] = ir.Value(n, tuple(shape), dtype_of(dtype, f"{self.where} value {n}"), const=const)
        return n

    def input(self, n, shape, dtype):
        path = self.keywords.get(n)
        const = {"weight": self.weight_id(path)} if path is not None and not affine_part(path) else None
        self.declare(n, shape, dtype, const)
        return path is None

    def primitive(self, e):
        name, index = e["name"], len(self.ops)
        where = f"{self.where} op{index} ({name})"
        results = [self.declare(n, shape, dtype) for n, shape, dtype in e["outputs"]]
        operands = [n for n, _, _ in e["inputs"]]
        params = [self.keywords[o] for o in operands if o in self.keywords]
        try:
            kind, attrs = decode(self.version, name, list(e["arguments"]),
                                 [(n, shape, self.values[n].dtype) for n, shape, _ in e["outputs"]])
        except SchemaError as err:
            near = f" (after module {self.module})" if self.module else ""
            raise TraceError(f"{where}{near}: {err}") from None
        if params:
            self.module = params[0].rsplit(".", 1)[0]
        provenance = {"primitive": name, "params": params, "passes": []}
        composite = None
        if name == "CustomKernel":
            marker, payload = marker_of(e["arguments"], self.markers, where)
            if len(operands) != len(payload["inputs"]):
                raise TraceError(f"{where}: marker {marker.kernel_name} has {len(operands)} inputs; its payload "
                                 f"declares {len(payload['inputs'])}")
            if self.reference is None:
                raise TraceError(f"{where}: marker {marker.kernel_name} needs a reference function")
            kind, attrs = marker.composite, {k: v for k, v in payload.items() if k not in ("composite", "version",
                                                                                             "inputs")}
            composite = {"reference": self.reference(marker, [self.values[o] for o in operands]),
                         "version": marker.version}
        elif name == "QuantizedMatmul":
            x, w, scales, biases = operands
            parts = affine_parts(self.keywords.get(w) or "")
            if parts is None or [self.keywords.get(scales), self.keywords.get(biases)] != parts:
                raise TraceError(f"{where}: its weight, scales and biases are not one parameter's")
            operands = [x, w]
        self.histogram[kind if composite else name] += 1
        self.ops.append(ir.Op(f"op{index}", kind, operands, results, attrs, provenance, composite))

    def run(self, events, name, entry, args, results):
        inputs, outputs = [], []
        for e in events:
            if e["type"] == "inputs":
                inputs = [n for n, shape, dtype in e["inputs"] if self.input(n, shape, dtype)]
            elif e["type"] == "outputs":
                outputs = [self.declare(n, shape, dtype) for n, shape, dtype in e["outputs"]]
            elif e["type"] == "constants":
                for n, array in e["constants"]:
                    data = {"inline": inline(array, f"{self.where} constant {n}")}
                    self.declare(n, array.shape, array.dtype, data)
                    self.values[n].const = data            # an output may be a constant, declared before it
            elif e["type"] == "primitive":
                self.primitive(e)
        if len(inputs) != len(args) or len(outputs) != len(results):
            raise TraceError(f"{self.where}: {len(inputs)} inputs and {len(outputs)} outputs, for {len(args)} "
                             f"argument and {len(results)} result ports")
        read = {o for op in self.ops for o in op.operands} | set(outputs)
        stray = sorted(p for n, p in self.keywords.items() if affine_part(p) and n in read)
        if stray:
            raise TraceError(f"{self.where}: {', '.join(stray)} feed something besides their QuantizedMatmul")
        produced = [r for op in self.ops for r in op.results]
        kept = [*inputs, *(n for n, v in self.values.items() if v.const is not None and n in read), *produced]
        function = ir.Function(name, entry, [ir.Port(n, r, s) for n, (r, s) in zip(inputs, args, strict=True)],
                               [ir.Port(n, r, s) for n, (r, s) in zip(outputs, results, strict=True)],
                               sorted({s for _, s in (*args, *results) if s is not None}),
                               [self.values[n] for n in dict.fromkeys(kept)], self.ops)
        weights = {self.values[n].weight: p for n, p in self.keywords.items() if n in read and not affine_part(p)}
        return Imported(function, weights, self.histogram)


def import_capture(capture, name, entry, args, results, weight_id=lambda path: path, markers=(), reference=None,
                   where=None):
    """The IR function of `capture` (soliton.trace.capture.Capture). `args` and `results` give each positional input's
    and output's (role, state); `weight_id(path)` names the weight of a keyword input; `reference(marker, operands)`
    names the reference function of a marked call, given its operands (ir.Value)."""
    return _Importer(capture, where or name, weight_id, markers, reference).run(capture.events, name, entry, args,
                                                                                results)
