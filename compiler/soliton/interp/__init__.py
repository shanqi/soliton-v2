"""The reference interpreter (05-ir-and-passes.md): executes a function of the IR on the host with NumPy reference
implementations (reference.py for `mlx.*`, semantic.py for `soliton.*`, lowered.py for `ne.*` and `host.*`,
pictures.py for `host.image_patches`), so that every pass can be checked for equivalence. Composite ops run through
their reference function or through their own reference implementation.

Dtype policy: floating-point values are computed in float32; a cast to fp16 or bf16 (or an op's fp16 or bf16 output
dtype attr) rounds to that precision and the value stays float32, so the rounding is visible but the arithmetic does
not change. Integer and boolean values keep their dtype. Every argument and constant is checked against its declared
shape as it enters, and every result as it is produced. With rounding="declared", every float argument, constant and
result is also rounded to its declared dtype, fp16 with its subnormals flushed to zero as the Neural Engine flushes
them, and an fp16 matmul's or 1×1 conv's result to the 2^-16 the Neural Engine's matrix unit resolves (EXP-0038; the
device's own accumulation errs further): an emulation of a device that stores every value in its declared precision
(05-ir-and-passes.md, the chosen-dtype mode)."""
import numpy as np

from soliton.ir import views

from . import lowered, pictures, semantic  # noqa: F401  (they register their ops)
from .reference import NUMPY_DTYPES, OPS, cast, dequantize_affine

COMPRESSED = frozenset({"int4", "uint2", "uint4", "int8", "uint8"})  # a compressed kernel decodes to fp16 on the device

__all__ = ["OPS", "InterpError", "cast", "dequantize_affine", "declared", "instance_weights", "resolved", "run"]

FP16_MIN_NORMAL = 2.0 ** -14
MATRIX_UNIT = frozenset({"ne.matmul", "ne.conv1x1", "ne.grouped_conv1x1"})
MATRIX_RESOLUTION = 2.0 ** -16


def declared(array, dtype):
    """array in its declared float dtype: fp16 with subnormals flushed to zero, bf16 rounded; others unchanged."""
    array = np.asarray(array)
    if dtype == "fp16":
        array = cast(array, "fp16")
        return np.where(np.abs(array) < FP16_MIN_NORMAL, np.float32(0), array).astype(np.float32)
    if dtype == "bf16":
        return cast(array, "bf16")
    return array


def resolved(array):
    """An fp16 matmul's or 1×1 conv's result on the Neural Engine's matrix grid: every value the nearest multiple of
    2^-16 (EXP-0038). Of fp16 values this moves only those below 2^-6, where fp16 resolves finer; the device's own
    error is larger still."""
    array = np.asarray(array, np.float32)
    return (np.round(array / MATRIX_RESOLUTION) * MATRIX_RESOLUTION).astype(np.float32)


class InterpError(RuntimeError):
    """A function that cannot be executed as declared."""


def _check_shape(value, array, symbols, where):
    if len(value.shape) != array.ndim:
        raise InterpError(f"{where}: {value.id} has rank {array.ndim}, declared {list(value.shape)}")
    for dim, n in zip(value.shape, array.shape, strict=True):
        if isinstance(dim, str):
            if symbols.setdefault(dim, n) != n:
                raise InterpError(f"{where}: {value.id} binds {dim} to {n}, already {symbols[dim]}")
        elif dim != n:
            raise InterpError(f"{where}: {value.id} has shape {list(array.shape)}, declared {list(value.shape)}")


def _constant(value, weights, symbols, where, formats=None, rounding=None):
    """A constant's data: inline data in its declared dtype, or the weight it is bound to, in its declared views
    (soliton.ir.views: `rows`, then the whole MLX affine weight as (codes, scales, biases) for a uint32 constant, an
    `exact` or `palette` part, a palettized weight's table entries for a uint4 or uint2 constant, a scaled
    weight's codes times their rows' scales for an int8 constant, or a dense array transposed by `perm` with unit axes
    added or removed).
    With rounding="declared", an `exact` kernel's scales are fp16 before they multiply its codes, as on the device (a
    scaled weight's scales are fp16 values already); `formats` gives each weight's source format."""
    if value.weight is None:
        array = cast(value.const["inline"], value.dtype if value.dtype in NUMPY_DTYPES or value.dtype == "bf16"
                     else "fp32")
        _check_shape(value, array, symbols, where)
        return array
    if weights is None or value.weight not in weights:
        raise InterpError(f"no data for weight {value.weight} (constant {value.id})")
    data, fmt = weights[value.weight], (formats or {}).get(value.weight)
    try:
        if value.const.get("exact") == "codes" and rounding == "declared":
            kernel, scale = views.exact_codes(value, data, fmt)
            array = kernel.astype(np.float32) * declared(scale, "fp16")
        elif "exact" in value.const or "palette" in value.const:
            array = views.dense(value, data, fmt)
        elif isinstance(data, views.Palettized) != (value.dtype in ("uint2", "uint4")):
            kind = "palettized" if isinstance(data, views.Palettized) else "not palettized"
            raise InterpError(f"{where}: weight {value.weight} is {kind}, but constant {value.id} is {value.dtype}")
        elif isinstance(data, views.Scaled) != (value.dtype == "int8"):
            kind = "scaled per row" if isinstance(data, views.Scaled) else "not scaled per row"
            raise InterpError(f"{where}: weight {value.weight} is {kind}, but constant {value.id} is {value.dtype}")
        elif isinstance(data, tuple) != (value.dtype == "uint32"):
            kind = "affine codes, scales and biases" if isinstance(data, tuple) else "a dense array"
            raise InterpError(f"{where}: weight {value.weight} is {kind}, but constant {value.id} is {value.dtype}")
        elif isinstance(data, tuple):
            array = views.stored(value, data)
            _check_shape(value, np.asarray(array[0]), symbols, where)
            return array
        else:
            array = views.dense(value, data, fmt)
    except views.ViewError as e:
        raise InterpError(f"{where}: {e}") from None
    _check_shape(value, array, symbols, where)
    return array


def instance_weights(module, name, instance, weights):
    """The weights as seen by instance `instance` of the template whose function is `name`: each constant's weight is
    a slot of the template's first instance, rebound to the weight `instance` binds to that slot."""
    try:
        rebinding = module.rebinding(name, instance)
    except KeyError as e:
        raise InterpError(e.args[0]) from None
    return {**weights, **{w: weights[bound] for w, bound in rebinding.items()}}


def run(module, name, inputs, weights=None, composites="reference", symbols=None, instance=None, rounding=None):
    """Execute function `name` of `module`; returns {result value id: array}.

    inputs maps argument value ids to arrays; weights maps weight ids to arrays, or to (codes, scales, biases) for MLX
    affine weights. Composite ops run their reference function (`composites="reference"`) or their own reference
    implementation (`"op"`). With `instance`, a template function runs with that instance's weights. A step
    program's `host.predict` runs the function it names, for its instance. `rounding="declared"` rounds every float
    value to its declared dtype (the module docstring)."""
    f = module.function(name)
    values = f.value_map()
    symbols = {} if symbols is None else symbols
    if instance is not None:
        weights = instance_weights(module, name, instance, weights or {})
    formats = {w.id: w.source_format for w in module.weights}
    env = {v.id: _constant(v, weights, symbols, f"{name} constant", formats, rounding) for v in f.values
           if v.const is not None}
    for port in f.args:
        array = np.asarray(inputs[port.value])
        _check_shape(values[port.value], array, symbols, f"{name} argument")
        env[port.value] = array.astype(np.float32) if np.issubdtype(array.dtype, np.floating) else array
    if rounding == "declared":
        for vid in env:
            if not isinstance(env[vid], tuple) and np.issubdtype(np.asarray(env[vid]).dtype, np.floating):
                env[vid] = declared(env[vid], values[vid].dtype if values[vid].dtype not in COMPRESSED else "fp16")
    for op in f.ops:
        args = [env[v] for v in op.operands]
        if op.composite is not None and composites == "reference":
            ref = module.function(op.composite["reference"])
            out = run(module, ref.name, {p.value: a for p, a in zip(ref.args, args, strict=True)}, weights,
                      composites, dict(symbols), rounding=rounding)
            results = [out[p.value] for p in ref.results]
        elif op.kind == "host.predict":                 # a step program's call (ADR-033)
            callee = module.function(op.attrs["function"])
            out = run(module, callee.name, {p.value: a for p, a in zip(callee.args, args, strict=True)}, weights,
                      composites, {}, op.attrs.get("instance"), rounding)
            results = [out[p.value] for p in callee.results]
        elif op.kind in OPS:
            results = OPS[op.kind](args, op.attrs)
        else:
            raise InterpError(f"{name}: op {op.id} ({op.kind}) has no reference implementation")
        if len(results) != len(op.results):
            raise InterpError(f"{name}: op {op.id} gave {len(results)} results, declared {len(op.results)}")
        for vid, array in zip(op.results, results, strict=True):
            array = np.asarray(array)
            _check_shape(values[vid], array, symbols, f"{name} op {op.id}")
            if rounding == "declared" and np.issubdtype(array.dtype, np.floating):
                array = declared(array, values[vid].dtype)
                if op.kind in MATRIX_UNIT and values[vid].dtype == "fp16":
                    array = resolved(array)
            env[vid] = array
    return {port.value: env[port.value] for port in f.results}
