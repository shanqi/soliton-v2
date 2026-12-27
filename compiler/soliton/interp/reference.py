"""Reference implementations of IR ops in NumPy: the registry, the numerics the tiers share, and the traced tier
(`mlx.*`, one per captured primitive). Each implementation takes the operand arrays and the op's attrs and returns the
results as a list. Attribute names are the IR's (the importer maps MLX's arguments onto them); an MLX affine weight
arrives as (codes, scales, biases). semantic.py holds `soliton.*` and lowered.py `ne.*` and `host.*`; casts follow the
interpreter's dtype policy (cast(), and the package docstring)."""
import numpy as np

from soliton.ir.typerules import recorded_slice

OPS = {}
NUMPY_DTYPES = {"fp32": np.float32, "fp16": np.float16, "int8": np.int8, "int16": np.int16, "int32": np.int32,
                "uint8": np.uint8, "uint32": np.uint32, "bool": np.bool_}


def round_bf16(x):
    """float32 to the nearest bfloat16 (ties to even), as float32."""
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)


def cast(x, dtype):
    """The interpreter's casts: to a float dtype, float32 rounded to that precision; to an integer or bool dtype,
    that dtype. None keeps x as it is."""
    x = np.asarray(x)
    if dtype is None:
        return x
    if dtype == "fp16":
        return x.astype(np.float16).astype(np.float32)
    if dtype == "bf16":
        return round_bf16(x.astype(np.float32))
    return x.astype(NUMPY_DTYPES.get(dtype, np.float32))


def reference(*kinds):
    def register(fn):
        for kind in kinds:
            OPS[kind] = fn
        return fn
    return register


# ---------------------------------------------------------------------------------------------- shared numerics
def dequantize_affine(wq, scales, biases, bits, group_size):
    """MLX's affine format to float32 (O, I): codes packed LSB-first in uint32 words, w = code * scale + bias per
    group of `group_size` inputs. 3-, 5- and 6-bit codes cross word boundaries, which this decoder does not read."""
    if 32 % bits:
        raise ValueError(f"{bits}-bit MLX affine codes cross uint32 words; the reference decodes 2, 4 and 8 bits")
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    codes = (np.asarray(wq, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    codes = codes.reshape(*wq.shape[:-1], wq.shape[-1] * per_word).astype(np.float32)
    return (codes * np.repeat(np.asarray(scales, np.float32), group_size, -1)
            + np.repeat(np.asarray(biases, np.float32), group_size, -1))


def weight_matrix(w, attrs):
    """A projection's weight as float32 (O, I): dense, or MLX affine as (codes, scales, biases)."""
    if isinstance(w, tuple):
        return dequantize_affine(*w, attrs["bits"], attrs["group_size"])
    return np.asarray(w, np.float32)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(x, 0)


def softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def rope_angles(positions, dims, base, scale=1.0, inverse=None):
    """position · scale · base^(-2i / dims) for i < dims / 2, in float64: (len(positions), dims / 2); with `inverse`,
    its numbers in place of the powers of the base."""
    powers = base ** (-np.arange(0, dims, 2) / dims) if inverse is None else np.asarray(inverse, np.float64)
    return (np.asarray(positions, np.float64)[:, None] * scale) * powers


def rotate(x, positions, dims, base, scale=1.0, traditional=False, forward=True, inverse=None):
    """MLX's RoPE: the first `dims` features of x's last axis rotate by their position's angles; x's second-to-last
    axis runs over `positions`. Rotate-half pairs (i, i + dims / 2), or adjacent pairs if `traditional`."""
    theta = rope_angles(positions, dims, base, scale, inverse)
    cos, sin = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32) * (1 if forward else -1)
    rot, rest = x[..., :dims], x[..., dims:]
    if traditional:
        x1, x2 = rot[..., 0::2], rot[..., 1::2]
        out = np.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).reshape(rot.shape)
    else:
        x1, x2 = rot[..., :dims // 2], rot[..., dims // 2:]
        out = np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return np.concatenate([out, rest], -1)


def attend(q, k, v, scale, mask=None, causal=False):
    """softmax(q kᵀ · scale + mask) v for q (B, H, L, D) and k, v (B, Hk, S, ·); query head h reads KV head
    h // (H / Hk). A boolean mask keeps True; a float mask is added; `causal` aligns the queries with the last keys."""
    rep = q.shape[1] // k.shape[1]
    k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    length, keys = q.shape[-2], k.shape[-2]
    if causal:
        mask = np.arange(keys - length, keys)[:, None] >= np.arange(keys)[None]
    if mask is not None:
        mask = np.asarray(mask)
        scores = np.where(mask, scores, np.finfo(np.float32).min) if mask.dtype == np.bool_ else scores + mask
    return np.matmul(softmax(scores, -1), v)


# ---------------------------------------------------------------------------------------------- mlx.* (traced)
def _unary(fn):
    return lambda args, attrs: [fn(args[0])]


def _binary(fn):
    return lambda args, attrs: [fn(args[0], args[1])]


for kind, fn in {"Add": np.add, "Subtract": np.subtract, "Multiply": np.multiply, "Divide": np.divide,
                 "Maximum": np.maximum, "Minimum": np.minimum, "LogAddExp": np.logaddexp, "Power": np.power,
                 "Equal": np.equal, "NotEqual": np.not_equal, "Greater": np.greater, "GreaterEqual": np.greater_equal,
                 "Less": np.less, "LessEqual": np.less_equal}.items():
    reference(f"mlx.{kind}")(_binary(fn))
for kind, fn in {"Negative": np.negative, "Abs": np.abs, "Square": np.square, "Exp": np.exp, "Log": np.log,
                 "Sqrt": np.sqrt, "Rsqrt": lambda x: 1 / np.sqrt(x), "Sigmoid": sigmoid, "Sin": np.sin, "Cos": np.cos,
                 "Tanh": np.tanh}.items():
    reference(f"mlx.{kind}")(_unary(fn))


@reference("mlx.Select")
def select(args, attrs):
    return [np.where(np.asarray(args[0], bool), args[1], args[2])]


@reference("mlx.Reshape")
def reshape(args, attrs):
    return [np.reshape(args[0], attrs["shape"])]


@reference("mlx.Transpose")
def transpose(args, attrs):
    return [np.transpose(args[0], attrs["axes"])]


@reference("mlx.Squeeze")
def squeeze(args, attrs):
    return [np.squeeze(args[0], tuple(attrs["axes"]))]


@reference("mlx.ExpandDims")
def expand_dims(args, attrs):
    return [np.expand_dims(args[0], tuple(attrs["axes"]))]


@reference("mlx.Broadcast")
def broadcast(args, attrs):
    return [np.broadcast_to(args[0], attrs["shape"])]


@reference("mlx.Full")
def full(args, attrs):
    return [cast(np.broadcast_to(args[0], attrs["shape"]).copy(), attrs.get("dtype"))]


@reference("mlx.Arange")
def arange(args, attrs):
    return [cast(np.arange(attrs["start"], attrs["stop"], attrs.get("step", 1)), attrs["dtype"])]


@reference("mlx.Flatten")
def flatten(args, attrs):
    x = args[0]
    a, b = attrs["start_axis"] % x.ndim, attrs["end_axis"] % x.ndim
    return [x.reshape(*x.shape[:a], -1, *x.shape[b + 1:])]


@reference("mlx.Unflatten")
def unflatten(args, attrs):
    x = args[0]
    a = attrs["axis"] % x.ndim
    return [x.reshape(*x.shape[:a], *attrs["shape"], *x.shape[a + 1:])]


@reference("mlx.Concatenate")
def concatenate(args, attrs):
    return [np.concatenate(args, axis=attrs["axis"])]


def _slices(start, stop, strides):
    return tuple(recorded_slice(a, b, s) for a, b, s in zip(start, stop, strides, strict=True))


@reference("mlx.Slice")
def slice_(args, attrs):
    return [args[0][_slices(attrs["start"], attrs["stop"], attrs["strides"])]]


@reference("mlx.Split")
def split(args, attrs):
    return list(np.split(args[0], attrs["indices"], axis=attrs["axis"]))


@reference("mlx.SliceUpdate")
def slice_update(args, attrs):
    out = np.array(args[0])
    out[_slices(attrs["start"], attrs["stop"], attrs["strides"])] = args[1]
    return [out]


def _starts(start, axes):
    return dict(zip(axes, np.asarray(start).reshape(-1).tolist(), strict=True))


@reference("mlx.DynamicSlice")
def dynamic_slice(args, attrs):
    src = args[0]
    starts = _starts(args[1], [a % src.ndim for a in attrs["axes"]])
    return [src[tuple(slice(starts.get(i, 0), starts.get(i, 0) + n) for i, n in enumerate(attrs["slice_size"]))]]


@reference("mlx.DynamicSliceUpdate")
def dynamic_slice_update(args, attrs):
    src, upd = args[0], args[1]
    starts = _starts(args[2], [a % src.ndim for a in attrs["axes"]])
    out = np.array(src)
    out[tuple(slice(starts.get(i, 0), starts.get(i, 0) + n) for i, n in enumerate(upd.shape))] = upd
    return [out]


@reference("mlx.GatherAxis")
def gather_axis(args, attrs):
    return [np.take_along_axis(args[0], np.asarray(args[1], np.intp), attrs["axis"])]


@reference("mlx.AsType")
def as_type(args, attrs):
    return [cast(args[0], attrs["dtype"])]


@reference("mlx.Matmul")
def matmul(args, attrs):
    return [np.matmul(args[0], args[1])]


@reference("mlx.QuantizedMatmul")
def quantized_matmul(args, attrs):
    w = weight_matrix(args[1], attrs)
    return [np.matmul(args[0], w.T if attrs.get("transpose", True) else w)]


@reference("mlx.Softmax")
def softmax_(args, attrs):
    return [softmax(args[0], tuple(attrs.get("axes", [-1])))]


@reference("mlx.Reduce")
def reduce(args, attrs):
    fn = {"sum": np.sum, "max": np.max, "min": np.min, "prod": np.prod}[attrs["reduce_type"]]
    return [fn(args[0], axis=tuple(attrs["axes"]), keepdims=attrs.get("keepdims", True))]


@reference("mlx.RMSNorm")
def rms_norm(args, attrs):
    x, w = args[0], (args[1] if len(args) > 1 else 1.0)
    return [x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + attrs["eps"]) * w]


@reference("mlx.RoPE")
def rope(args, attrs):
    x, offset, *freqs = args
    positions = int(np.asarray(offset).reshape(-1)[0]) + np.arange(x.shape[-2])
    return [rotate(x, positions, attrs["dims"], attrs["base"], attrs.get("scale", 1.0), attrs.get("traditional", False),
                   attrs.get("forward", True), 1 / np.asarray(freqs[0], np.float64) if freqs else None)]


@reference("mlx.ScaledDotProductAttention")
def scaled_dot_product_attention(args, attrs):
    q, k, v = args[:3]
    return [attend(q, k, v, attrs["scale"], args[3] if len(args) > 3 else None, attrs.get("do_causal", False))]


@reference("mlx.Convolution")
def convolution(args, attrs):
    """MLX's (unflipped) convolution of 1-D inputs (N, L, C_in) with weights (C_out, K, C_in / groups), channels
    last."""
    x, w = args
    if x.ndim != 3 or list(attrs.get("input_dilation", [1])) != [1]:
        raise NotImplementedError("the reference convolution is 1-D without input dilation")
    (stride,), (dil,), groups = attrs["strides"], attrs["kernel_dilation"], attrs.get("groups", 1)
    x = np.pad(x, ((0, 0), (attrs["padding_lo"][0], attrs["padding_hi"][0]), (0, 0)))
    w = np.asarray(w, np.float32)[:, ::-1] if attrs.get("flip") else np.asarray(w, np.float32)
    (n, length, _), (out, taps, per_group) = x.shape, w.shape
    rows = (length - dil * (taps - 1) - 1) // stride + 1
    windows = x[:, np.arange(rows)[:, None] * stride + np.arange(taps)[None] * dil]          # (N, rows, K, C_in)
    windows = windows.reshape(n, rows, taps, groups, per_group)
    y = np.einsum("nlkgc,gokc->nlgo", windows, w.reshape(groups, out // groups, taps, per_group))
    return [y.reshape(n, rows, out)]
