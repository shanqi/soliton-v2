"""The reference interpreter (05-ir-and-passes.md): executes a function of the IR on the host with NumPy reference
implementations (reference.py for `mlx.*`, semantic.py for `soliton.*`, lowered.py for `ne.*` and `host.*`), so that
every pass can be checked for equivalence. Composite ops run through their reference function or through their own
reference implementation.

Dtype policy: floating-point values are computed in float32; a cast to fp16 or bf16 (or an op's fp16 or bf16 output
dtype attr) rounds to that precision and the value stays float32, so the rounding is visible but the arithmetic does
not change. Integer and boolean values keep their dtype. Every argument and constant is checked against its declared
shape as it enters, and every result as it is produced. With rounding="declared", every float argument, constant and
result is also rounded to its declared dtype, fp16 with its subnormals flushed to zero as the Neural Engine flushes
them: an emulation of a device that stores every value in its declared precision (05-ir-and-passes.md, the chosen-dtype
mode)."""
import numpy as np

from . import lowered, semantic  # noqa: F401  (they register their ops)
from .reference import NUMPY_DTYPES, OPS, cast, dequantize_affine

COMPRESSED = frozenset({"int4", "uint4", "int8", "uint8"})      # a compressed kernel decodes to fp16 on the device

__all__ = ["OPS", "InterpError", "cast", "dequantize_affine", "declared", "instance_weights", "run"]

FP16_MIN_NORMAL = 2.0 ** -14


def declared(array, dtype):
    """array in its declared float dtype: fp16 with subnormals flushed to zero, bf16 rounded; others unchanged."""
    array = np.asarray(array)
    if dtype == "fp16":
        array = cast(array, "fp16")
        return np.where(np.abs(array) < FP16_MIN_NORMAL, np.float32(0), array).astype(np.float32)
    if dtype == "bf16":
        return cast(array, "bf16")
    return array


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


def _exact(value, data, fmt, where, rounding=None):
    """One part of an MLX affine weight's `exact` decomposition (08-weights.md), in float32: with signed codes
    q' = q − 2^(bits − 1), `codes` is the grouped conv's kernel (I/G · O, G, 1, 1), row g·O + r holding the codes of
    row r's group g times their scale s[r, g]; `bias` is the (O, I/G, 1, 1) kernel b[r, g] + 2^(bits − 1)·s[r, g] that
    multiplies the group sums."""
    if not isinstance(data, tuple) or fmt is None or fmt.get("kind") != "affine":
        raise InterpError(f"{where}: constant {value.id} is an exact {value.const['exact']} view of {value.weight}, "
                          "which is not an MLX affine weight")
    codes, scales, biases = data
    bits, g = fmt["bits"], fmt["group_size"]
    half = float(2 ** (bits - 1))
    scales, biases = np.asarray(scales, np.float32), np.asarray(biases, np.float32)
    o, ng = scales.shape
    if value.const["exact"] == "bias":
        return (biases + half * scales).reshape(o, ng, 1, 1)
    if rounding == "declared":                          # the device's scales are fp16, its kernel their product
        scales = declared(scales, "fp16")
    signed = dequantize_affine(codes, np.ones_like(scales), np.full_like(scales, -half), bits, g)    # q − 2^(bits−1)
    return (signed.reshape(o, ng, g).transpose(1, 0, 2) * scales.T[:, :, None]).reshape(ng * o, g, 1, 1)


def _constant(value, weights, symbols, where, formats=None, rounding=None):
    """A constant's data: inline data in its declared dtype, or the weight it is bound to (an MLX affine weight is
    (codes, scales, biases), its codes declared as uint32). A dense weight may be declared in its consumer's layout
    of the stored array: transposed by the constant's `perm`, if it has one, then with unit axes added or removed,
    as (O, I, 1, 1) for a conv's (O, I) matrix. An affine weight may be declared as a part of its `exact`
    decomposition (the constant's `exact`, read with the weight's source format from `formats`). A constant's `rows`
    [lo, hi] takes those rows of the stored array (of an affine weight's codes, scales and biases) before the rest."""
    if value.weight is None:
        array = cast(value.const["inline"], value.dtype if value.dtype in NUMPY_DTYPES or value.dtype == "bf16"
                     else "fp32")
        _check_shape(value, array, symbols, where)
        return array
    if weights is None or value.weight not in weights:
        raise InterpError(f"no data for weight {value.weight} (constant {value.id})")
    data = weights[value.weight]
    if "rows" in value.const:
        lo, hi = value.const["rows"]
        data = tuple(np.asarray(d)[lo:hi] for d in data) if isinstance(data, tuple) else np.asarray(data)[lo:hi]
    if "exact" in value.const:
        array = _exact(value, data, (formats or {}).get(value.weight), where, rounding)
        _check_shape(value, array, symbols, where)
        return array
    if not isinstance(data, tuple) and value.dtype != "uint32":
        array = np.asarray(data)
        if "perm" in value.const:
            if sorted(value.const["perm"]) != list(range(array.ndim)):
                raise InterpError(f"{where}: constant {value.id}'s perm {value.const['perm']} does not permute the "
                                  f"stored array's {array.ndim} axes")
            array = np.transpose(array, value.const["perm"])
        shape = tuple(value.shape)
        if array.shape != shape and [d for d in array.shape if d != 1] == [d for d in shape if d != 1]:
            data = array.reshape(shape)       # its consumer's layout: the stored array with unit axes added or removed
        else:
            data = array
    if isinstance(data, tuple) != (value.dtype == "uint32"):
        kind = "affine codes, scales and biases" if isinstance(data, tuple) else "a dense array"
        raise InterpError(f"{where}: weight {value.weight} is {kind}, but constant {value.id} is {value.dtype}")
    _check_shape(value, np.asarray(data[0] if isinstance(data, tuple) else data), symbols, where)
    return data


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
            env[vid] = array
    return {port.value: env[port.value] for port in f.results}
