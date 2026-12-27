"""A weight constant's data in its declared views (05-ir-and-passes.md, `Value`): packaging builds each constant so from
the stored array, and the interpreter and the back ends read it so. `rows` [lo, hi] first takes those rows of the
stored array (of an MLX affine weight's codes, scales and biases; of a palettized weight's indices, with their
tables; of a scaled weight's codes, with their scales); a dense array is then transposed by `perm` and given the
declared shape by adding or removing unit axes; an affine weight is read whole (its codes as stored, uint32) or as one
part of its `exact` decomposition (08-weights.md):
with signed codes q' = q − 2^(bits − 1), `codes` is a grouped conv's kernel (I/G · O, G, 1, 1) whose row g·O + r holds
row r's group-g codes, scaled per output channel by s[r, g], and `bias` the (O, I/G, 1, 1) kernel
b[r, g] + 2^(bits − 1)·s[r, g] for the group sums. A weight encoded `lut<b>-g<N>` is bound as Palettized data, which a
`uint<b>` constant reads whole, in its declared shape: each index stands for its row's table entry. A weight encoded
`int8-pc` is bound as Scaled data, which an `int8` constant reads whole, in its declared shape: each code stands for
itself times its row's scale. A weight encoded `lut<b>-g<N>-pc` is Palettized data with a scale per row: its `uint<b>`
constant stands for the entries times their rows' scales, and the two `palette` views for its parts: `entries` (the
table entries alone, `uint<b>`) and `scales` (the rows' scales, which multiply what a projection makes of the
entries)."""
import dataclasses
import re

import numpy as np

LUT = re.compile(r"lut(\d)-g(\d+)(-pc)?")
ENTRIES, SCALES = "entries", "scales"       # the `palette` views
SCALED = "int8-pc"          # the target encoding whose constants are int8 codes with one scale per row


class ViewError(ValueError):
    """A constant whose views do not fit the data it is bound to."""


@dataclasses.dataclass(frozen=True, eq=False)
class Palettized:
    """A palettized weight's data (08-weights.md, `lut4-gN`): `indices` (O, I) uint8 into one table per `rows` output
    channels, `tables` (O / rows, 2^bits) float32 holding fp16 values; and, of a `lut<b>-gN-pc` one, `scales` (O,)
    float32 holding fp16 values, which row r's entries are multiplied by."""
    indices: np.ndarray
    tables: np.ndarray
    scales: np.ndarray | None = None

    @property
    def rows(self):
        return self.indices.shape[0] // self.tables.shape[0]

    def entries(self):
        """The float32 (O, I) matrix of its rows' table entries, before their scales."""
        table = np.repeat(np.asarray(self.tables, np.float32), self.rows, 0)
        return np.take_along_axis(table, np.asarray(self.indices, np.int64), 1)

    def dense(self):
        """The float32 (O, I) matrix it stands for."""
        entries = self.entries()
        return entries if self.scales is None else entries * np.asarray(self.scales, np.float32)[:, None]


@dataclasses.dataclass(frozen=True, eq=False)
class Scaled:
    """A weight scaled per output channel (08-weights.md, `int8-pc`): `codes` (O, I) int8 and `scales` (O,) float32
    holding fp16 values; row r stands for codes[r] · scales[r]."""
    codes: np.ndarray
    scales: np.ndarray

    def dense(self):
        """The float32 (O, I) matrix it stands for (exact: an int8 code times an fp16 scale fits float32)."""
        return np.asarray(self.codes, np.float32) * np.asarray(self.scales, np.float32)[:, None]


def lut_encoding(target):
    """(bits, output channels per table) of a palettized target encoding such as `lut4-g32`; None for any other."""
    m = LUT.fullmatch(target or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def lut_scaled(target):
    """Whether a target encoding is a palettized one with a scale per output channel, such as `lut4-g16-pc`."""
    m = LUT.fullmatch(target or "")
    return bool(m and m.group(3))


def unpack(codes, bits):
    """MLX's packed codes (O, W) uint32, least significant bits first, as (O, W · 32 / bits) integers."""
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    q = (np.asarray(codes, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    return q.reshape(*codes.shape[:-1], codes.shape[-1] * per_word)


def stored(value, data):
    """The bound data with the constant's `rows` taken (whole tables of a palettized weight; a scaled weight's rows
    with their scales)."""
    if "rows" not in value.const:
        return data
    lo, hi = value.const["rows"]
    if isinstance(data, Palettized):
        if lo % data.rows or hi % data.rows:
            raise ViewError(f"constant {value.id} takes rows [{lo}, {hi}) of {value.weight}, which has a table per "
                            f"{data.rows} rows")
        return Palettized(data.indices[lo:hi], data.tables[lo // data.rows:hi // data.rows],
                          None if data.scales is None else data.scales[lo:hi])
    if isinstance(data, Scaled):
        return Scaled(data.codes[lo:hi], data.scales[lo:hi])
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


def palettized(value, data):
    """A palettized constant as constexpr_lut_to_dense takes it: (indices uint8 in the declared shape, the tables
    (O / rows, 1, …, 1, 2^bits, 1) float32: one table per `rows` along the first axis, spanning every other). Of a
    weight with a scale per row only the `entries` view is one."""
    data = stored(value, data)
    if isinstance(data, Palettized) and data.scales is not None and value.const.get("palette") != ENTRIES:
        raise ViewError(f"constant {value.id} reads {value.weight}'s entries times their rows' scales, which no lookup "
                        "makes; its entries view alone is one")
    return _palette(value, data)


def _palette(value, data):
    if not isinstance(data, Palettized):
        raise ViewError(f"constant {value.id} is {value.dtype}, which reads palettized data, but {value.weight} is "
                        "not bound palettized")
    if "perm" in value.const:
        raise ViewError(f"constant {value.id} declares a perm; a palettized weight is read in its stored layout")
    shape = tuple(value.shape)
    if not shape or shape[0] != data.indices.shape[0] or \
            [d for d in data.indices.shape if d != 1] != [d for d in shape if d != 1]:
        raise ViewError(f"constant {value.id} is declared {list(shape)}, which no unit axes make of {value.weight}'s "
                        f"{list(data.indices.shape)} indices")
    tables = data.tables.reshape(data.tables.shape[0], *(1,) * (len(shape) - 1), data.tables.shape[1], 1)
    return data.indices.reshape(shape), tables


def scaled(value, data):
    """A scaled constant as constexpr_blockwise_shift_scale takes it: (codes int8 in the declared shape, the scales
    (O, 1, …, 1) float32: one per row along the first axis, spanning every other)."""
    return _scale(value, stored(value, data))


def _scale(value, data):
    if not isinstance(data, Scaled):
        raise ViewError(f"constant {value.id} is {value.dtype}, which reads codes scaled per row, but {value.weight} "
                        "is not bound scaled")
    if "perm" in value.const:
        raise ViewError(f"constant {value.id} declares a perm; a scaled weight is read in its stored layout")
    shape = tuple(value.shape)
    if not shape or shape[0] != data.codes.shape[0] or \
            [d for d in data.codes.shape if d != 1] != [d for d in shape if d != 1]:
        raise ViewError(f"constant {value.id} is declared {list(shape)}, which no unit axes make of {value.weight}'s "
                        f"{list(data.codes.shape)} codes")
    return data.codes.reshape(shape), data.scales.reshape(data.scales.shape[0], *(1,) * (len(shape) - 1))


def dense(value, data, fmt):
    """The constant's data as a float32 array in its declared shape: a dense weight's views, an `exact` part decoded
    (the codes times their scales), a palettized weight's table entries (times their rows' scales when it has them) or
    a `palette` part of it, or a scaled weight's codes times their rows' scales."""
    data = stored(value, data)
    view = value.const.get("exact")
    if view == "codes":
        kernel, scale = _codes(value, data, fmt)
        return kernel.astype(np.float32) * scale
    if view == "bias":
        _, scales, biases = _affine(value, data, fmt)
        o, ng = scales.shape
        return (biases + float(2 ** (fmt["bits"] - 1)) * scales).reshape(o, ng, 1, 1)
    part = value.const.get("palette")
    if part and (not isinstance(data, Palettized) or data.scales is None):
        raise ViewError(f"constant {value.id} reads the {part} of {value.weight}, which is not bound palettized with "
                        "a scale per row")
    if part == SCALES:
        if [d for d in value.shape if d != 1] != [d for d in data.scales.shape if d != 1]:
            raise ViewError(f"constant {value.id} is declared {list(value.shape)}, which no unit axes make of "
                            f"{value.weight}'s {data.scales.shape[0]} scales")
        return np.asarray(data.scales, np.float32).reshape(value.shape)
    if isinstance(data, Palettized):
        return (data.entries() if part == ENTRIES else data.dense()).reshape(_palette(value, data)[0].shape)
    if isinstance(data, Scaled):
        codes, scales = _scale(value, data)
        return codes.astype(np.float32) * np.asarray(scales, np.float32)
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
