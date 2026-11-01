"""Argument schemas (04-tracing.md): what each primitive's `arguments` in MLX's export callback mean, per MLX version,
so the importer turns them into the IR's named attributes. An entry lists the arguments in order with their Python
types (a `dtype` argument is an MLX dtype, decoded to the IR's name for it); `codes` maps an argument's integer codes
to names, `require` names arguments that must hold one value (and are then dropped), `kind` names the IR op by one
argument's value (also dropped), `fixed` adds attributes the primitive implies, and `outputs` takes attributes from
its first output (`dtype` or `shape`). A primitive the schema lacks, or arguments of another layout, is refused: an
MLX upgrade regenerates the schema and the goldens deliberately. `CustomKernel` carries a kernel's name and source,
which the importer reads for composite markers."""
import mlx.core as mx

DTYPES = {mx.float32: "fp32", mx.float16: "fp16", mx.bfloat16: "bf16", mx.int8: "int8", mx.int16: "int16",
          mx.int32: "int32", mx.uint8: "uint8", mx.uint32: "uint32", mx.bool_: "bool"}
NONE = {"arguments": []}
REDUCE = {0: "and", 1: "or", 2: "sum", 3: "prod", 4: "min", 5: "max"}
ELEMENTWISE = ("Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum", "LogAddExp", "Power", "NotEqual",
               "Greater", "GreaterEqual", "Less", "LessEqual", "Select", "Negative", "Abs", "Square", "Exp", "Sigmoid",
               "Sin", "Cos", "Tanh", "Matmul")

MLX_0_32_4 = {
    **{name: NONE for name in ELEMENTWISE},
    "Sqrt": {"arguments": [("recip", "bool")], "kind": ("recip", {False: "Sqrt", True: "Rsqrt"})},
    "Log": {"arguments": [("base", "int")], "codes": {"base": {0: "two", 1: "ten", 2: "e"}}, "require": {"base": "e"}},
    "Equal": {"arguments": [("equal_nan", "bool")], "require": {"equal_nan": False}},
    "AsType": {"arguments": [("dtype", "dtype")]},
    "Full": {"arguments": [], "outputs": {"shape": "shape"}},
    "Arange": {"arguments": [("start", "float"), ("stop", "float"), ("step", "float")], "outputs": {"dtype": "dtype"}},
    "Broadcast": {"arguments": [("shape", "list")]},
    "Reshape": {"arguments": [("shape", "list")]},
    "Transpose": {"arguments": [("axes", "list")]},
    "Squeeze": {"arguments": [("axes", "list")]},
    "ExpandDims": {"arguments": [("axes", "list")]},
    "Flatten": {"arguments": [("start_axis", "int"), ("end_axis", "int")]},
    "Unflatten": {"arguments": [("axis", "int"), ("shape", "list")]},
    "Concatenate": {"arguments": [("axis", "int")]},
    "Split": {"arguments": [("indices", "list"), ("axis", "int")]},
    "Slice": {"arguments": [("start", "list"), ("stop", "list"), ("strides", "list")]},
    "DynamicSlice": {"arguments": [("axes", "list"), ("slice_size", "list")]},
    "DynamicSliceUpdate": {"arguments": [("axes", "list")]},
    "GatherAxis": {"arguments": [("axis", "int")]},
    "Reduce": {"arguments": [("reduce_type", "int"), ("axes", "list")], "codes": {"reduce_type": REDUCE},
               "fixed": {"keepdims": True}},
    "Softmax": {"arguments": [("precise", "bool")], "fixed": {"axes": [-1]}},
    "RMSNorm": {"arguments": [("eps", "float")]},
    "RoPE": {"arguments": [("dims", "int"), ("traditional", "bool"), ("base", "float"), ("scale", "float"),
                           ("forward", "bool")]},
    "ScaledDotProductAttention": {"arguments": [("scale", "float"), ("do_causal", "bool"), ("has_sinks", "bool"),
                                                ("output_logsumexp", "bool"), ("force_fused", "bool")],
                                  "require": {"has_sinks": False, "output_logsumexp": False}},
    "QuantizedMatmul": {"arguments": [("group_size", "int"), ("bits", "int"), ("mode", "int"), ("transpose", "bool")],
                        "codes": {"mode": {0: "affine"}}, "require": {"mode": "affine"}},
    "Convolution": {"arguments": [("strides", "list"), ("padding_lo", "list"), ("padding_hi", "list"),
                                  ("kernel_dilation", "list"), ("input_dilation", "list"), ("groups", "int"),
                                  ("flip", "bool")]},
    "CustomKernel": {"arguments": [("name", "str"), ("source", "str"), *[(f"launch{i}", "int") for i in range(6)],
                                   *[(f"options{i}", "any") for i in range(6)]]},
}
SCHEMAS = {"0.32.4": MLX_0_32_4}
KINDS = {"int": int, "float": (int, float), "str": str, "list": (list, tuple), "bool": bool, "dtype": mx.Dtype}


class SchemaError(ValueError):
    """A primitive the version's schema lacks, or arguments of another layout."""


def schema(version):
    if version not in SCHEMAS:
        raise SchemaError(f"no argument schema for MLX {version} (Soliton has {', '.join(SCHEMAS)}); an MLX upgrade "
                          "regenerates the schema and the goldens deliberately")
    return SCHEMAS[version]


def _fits(value, kind):
    if kind == "any":
        return True
    if isinstance(value, bool):
        return kind == "bool"
    return isinstance(value, KINDS[kind])


def decode(version, name, arguments, outputs):
    """(IR op kind, attrs) of primitive `name` from its export `arguments`; `outputs` are its [(name, shape, IR
    dtype)]."""
    entry = schema(version).get(name)
    if entry is None:
        raise SchemaError(f"primitive {name} is not in the MLX {version} argument schema")
    spec = entry["arguments"]
    if len(arguments) != len(spec) or not all(_fits(a, kind) for a, (_, kind) in zip(arguments, spec, strict=False)):
        raise SchemaError(f"{name}: arguments {arguments!r} do not have the MLX {version} layout "
                          f"({', '.join(f'{attr}: {kind}' for attr, kind in spec) or 'none'})")
    attrs = {}
    for value, (attr, kind) in zip(arguments, spec, strict=True):
        if kind == "dtype":
            if value not in DTYPES:
                raise SchemaError(f"{name}: dtype {value} has no IR form")
            value = DTYPES[value]
        elif kind == "list":
            value = list(value)
        codes = entry.get("codes", {}).get(attr)
        if codes is not None:
            if value not in codes:
                raise SchemaError(f"{name}: {attr} code {value} is not one of {sorted(codes)}")
            value = codes[value]
        attrs[attr] = value
    for attr, expected in entry.get("require", {}).items():
        if attrs.pop(attr) != expected:
            raise SchemaError(f"{name}: {attr} is not {expected!r}, the only form Soliton imports")
    kind = f"mlx.{name}"
    if "kind" in entry:
        attr, names = entry["kind"]
        kind = f"mlx.{names[attrs.pop(attr)]}"
    attrs.update(entry.get("fixed", {}))
    for attr, source in entry.get("outputs", {}).items():
        _, shape, dtype = outputs[0]
        attrs[attr] = dtype if source == "dtype" else list(shape)
    return kind, attrs
