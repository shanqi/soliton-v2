"""A weight constant's data in its declared views (05-ir-and-passes.md, `Value`): packaging builds each constant so from
the stored array, and the interpreter and the back ends read it so. `rows` [lo, hi] first takes those rows of the
stored array (of an MLX affine weight's codes, scales and biases); a dense array is then transposed by `perm` and given
the declared shape by adding or removing unit axes; an affine weight is read whole (its codes as stored, uint32) or as
one part of its `exact` decomposition (08-weights.md): with signed codes q' = q − 2^(bits − 1), `codes` is a grouped
conv's kernel (I/G · O, G, 1, 1) whose row g·O + r holds row r's group-g codes, scaled per output channel by s[r, g],
and `bias` the (O, I/G, 1, 1) kernel b[r, g] + 2^(bits − 1)·s[r, g] for the group sums."""
import numpy as np


class ViewError(ValueError):
    """A constant whose views do not fit the data it is bound to."""


def unpack(codes, bits):
    """MLX's packed codes (O, W) uint32, least significant bits first, as (O, W · 32 / bits) integers."""
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    q = (np.asarray(codes, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    return q.reshape(*codes.shape[:-1], codes.shape[-1] * per_word)


def stored(value, data):
    """The bound data with the constant's `rows` taken."""
    if "rows" not in value.const:
        return data
    lo, hi = value.const["rows"]
    return tuple(np.asarray(d)[lo:hi] for d in data) if isinstance(data, tuple) else np.asarray(data)[lo:hi]


def exact_codes(value, data, fmt):
    """An `exact` codes view as (signed codes (I/G · O, G, 1, 1) int8, scales (I/G · O, 1, 1, 1) float32)."""
    return _codes(value, stored(value, data), fmt)


def _codes(value, data, fmt):
    codes, scales, _ = _affine(value, data, fmt)
    bits, g = fmt["bits"], fmt["group_size"]
    o, ng = scales.shape
    signed = unpack(codes, bits).astype(np.int16) - 2 ** (bits - 1)
    kernel = signed.reshape(o, ng, g).transpose(1, 0, 2).reshape(ng * o, g, 1, 1).astype(np.int8)
    return kernel, scales.T.reshape(ng * o, 1, 1, 1)


def dense(value, data, fmt):
    """The constant's data as a float32 array in its declared shape: a dense weight's views, or an `exact` part
    decoded (the codes times their scales)."""
    data = stored(value, data)
    view = value.const.get("exact")
    if view == "codes":
        kernel, scale = _codes(value, data, fmt)
        return kernel.astype(np.float32) * scale
    if view == "bias":
        _, scales, biases = _affine(value, data, fmt)
        o, ng = scales.shape
        return (biases + float(2 ** (fmt["bits"] - 1)) * scales).reshape(o, ng, 1, 1)
    if isinstance(data, tuple):
        raise ViewError(f"constant {value.id} reads affine weight {value.weight} whole; only its exact views are dense")
    array = np.asarray(data, np.float32)
    if "perm" in value.const:
        if sorted(value.const["perm"]) != list(range(array.ndim)):
            raise ViewError(f"constant {value.id}'s perm {value.const['perm']} does not permute the stored array's "
                            f"{array.ndim} axes")
        array = np.transpose(array, value.const["perm"])
    shape = tuple(value.shape)
    if array.shape != shape and [d for d in array.shape if d != 1] == [d for d in shape if d != 1]:
        array = array.reshape(shape)
    return array


def _affine(value, data, fmt):
    if not isinstance(data, tuple) or fmt is None or fmt.get("kind") != "affine":
        raise ViewError(f"constant {value.id} is an exact view of {value.weight}, which is not an MLX affine weight")
    codes, scales, biases = data
    return codes, np.asarray(scales, np.float32), np.asarray(biases, np.float32)
