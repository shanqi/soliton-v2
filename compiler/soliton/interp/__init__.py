"""The reference interpreter (05-ir-and-passes.md): executes a function of the IR on the host in float32 with NumPy
reference implementations (reference.py for `mlx.*`, semantic.py for `soliton.*`, lowered.py for `ne.*` and `host.*`),
so that every pass can be checked for equivalence. Composite ops run through their reference function or through their
own reference implementation."""
import numpy as np

from . import lowered, semantic  # noqa: F401  (they register their ops)
from .reference import OPS, dequantize_affine

__all__ = ["OPS", "InterpError", "dequantize_affine", "run"]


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


def _constant(module, value, weights):
    if value.weight is None:
        return np.asarray(value.const["inline"], dtype=np.float32)
    if weights is None or value.weight not in weights:
        raise InterpError(f"no data for weight {value.weight} (constant {value.id})")
    return weights[value.weight]


def run(module, name, inputs, weights=None, composites="reference", symbols=None):
    """Execute function `name` of `module`; returns {result value id: array}.

    inputs maps argument value ids to arrays; weights maps weight ids to arrays, or to (codes, scales, biases) for MLX
    affine weights. Composite ops run their reference function (`composites="reference"`) or their own reference
    implementation (`"op"`)."""
    f = module.function(name)
    values = f.value_map()
    symbols = {} if symbols is None else symbols
    env = {v.id: _constant(module, v, weights) for v in f.values if v.const is not None}
    for port in f.args:
        array = np.asarray(inputs[port.value])
        _check_shape(values[port.value], array, symbols, f"{name} argument")
        env[port.value] = array.astype(np.float32) if np.issubdtype(array.dtype, np.floating) else array
    for op in f.ops:
        args = [env[v] for v in op.operands]
        if op.composite is not None and composites == "reference":
            ref = module.function(op.composite["reference"])
            out = run(module, ref.name, {p.value: a for p, a in zip(ref.args, args, strict=True)}, weights,
                      composites, dict(symbols))
            results = [out[p.value] for p in ref.results]
        elif op.kind in OPS:
            results = OPS[op.kind](args, op.attrs)
        else:
            raise InterpError(f"{name}: op {op.id} ({op.kind}) has no reference implementation")
        if len(results) != len(op.results):
            raise InterpError(f"{name}: op {op.id} gave {len(results)} results, declared {len(op.results)}")
        for vid, array in zip(op.results, results, strict=True):
            array = np.asarray(array)
            _check_shape(values[vid], array, symbols, f"{name} op {op.id}")
            env[vid] = array
    return {port.value: env[port.value] for port in f.results}
