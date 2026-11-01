"""Reference implementations of IR ops in NumPy. Each takes the operand arrays and the op's attrs and returns the
results as a list. Attribute names are the IR's (the importer maps MLX's arguments onto them)."""
import numpy as np

OPS = {}
NUMPY_DTYPES = {"fp32": np.float32, "fp16": np.float16, "int8": np.int8, "int16": np.int16, "int32": np.int32,
                "uint8": np.uint8, "uint32": np.uint32, "bool": np.bool_}


def reference(*kinds):
    def register(fn):
        for kind in kinds:
            OPS[kind] = fn
        return fn
    return register


def dequantize_affine(wq, scales, biases, bits, group_size):
    """MLX's affine format to float32 (O, I): codes packed LSB-first in uint32 words, w = code * scale + bias per
    group of `group_size` inputs."""
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    codes = (np.asarray(wq, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    codes = codes.reshape(*wq.shape[:-1], wq.shape[-1] * per_word).astype(np.float32)
    return (codes * np.repeat(np.asarray(scales, np.float32), group_size, -1)
            + np.repeat(np.asarray(biases, np.float32), group_size, -1))


def _unary(fn):
    return lambda args, attrs: [fn(args[0])]


def _binary(fn):
    return lambda args, attrs: [fn(args[0], args[1])]


for kind, fn in {"Add": np.add, "Subtract": np.subtract, "Multiply": np.multiply, "Divide": np.divide,
                 "Maximum": np.maximum, "Minimum": np.minimum, "LogAddExp": np.logaddexp}.items():
    reference(f"mlx.{kind}")(_binary(fn))
reference("soliton.residual_add")(_binary(np.add))
for kind, fn in {"Negative": np.negative, "Exp": np.exp, "Abs": np.abs, "Square": np.square, "Sqrt": np.sqrt,
                 "Rsqrt": lambda x: 1 / np.sqrt(x), "Sigmoid": lambda x: 1 / (1 + np.exp(-x))}.items():
    reference(f"mlx.{kind}")(_unary(fn))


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


@reference("mlx.Concatenate")
def concatenate(args, attrs):
    return [np.concatenate(args, axis=attrs["axis"])]


@reference("mlx.Slice")
def slice_(args, attrs):
    return [args[0][tuple(slice(a, b, s) for a, b, s in zip(attrs["start"], attrs["stop"], attrs["strides"],
                                                             strict=True))]]


@reference("mlx.Split")
def split(args, attrs):
    return list(np.split(args[0], attrs["indices"], axis=attrs["axis"]))


@reference("mlx.AsType", "soliton.cast")
def as_type(args, attrs):
    return [args[0].astype(NUMPY_DTYPES.get(attrs["dtype"], np.float32))]


@reference("mlx.Matmul")
def matmul(args, attrs):
    return [np.matmul(args[0], args[1])]


@reference("mlx.Softmax")
def softmax(args, attrs):
    x = args[0]
    axes = tuple(attrs.get("axes", [-1]))
    e = np.exp(x - x.max(axis=axes, keepdims=True))
    return [e / e.sum(axis=axes, keepdims=True)]


@reference("mlx.Reduce")
def reduce(args, attrs):
    fn = {"sum": np.sum, "max": np.max, "min": np.min, "prod": np.prod}[attrs["reduce_type"]]
    return [fn(args[0], axis=tuple(attrs["axes"]), keepdims=attrs.get("keepdims", True))]


@reference("mlx.RMSNorm", "soliton.rms_norm")
def rms_norm(args, attrs):
    x, w = args[0], (args[1] if len(args) > 1 else 1.0)
    return [x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + attrs["eps"]) * w]


@reference("soliton.l2_norm")
def l2_norm(args, attrs):
    x = args[0]
    return [x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + attrs["eps"]) * attrs.get("scale", 1.0)]


@reference("soliton.gated_rms_norm")
def gated_rms_norm(args, attrs):
    x, z, w = args
    return [rms_norm([x, w], attrs)[0] * (z / (1 + np.exp(-z)))]


def _weight(w, attrs):
    """A projection's weight as float32 (O, I): dense, or MLX affine as (codes, scales, biases)."""
    if isinstance(w, tuple):
        return dequantize_affine(*w, attrs["bits"], attrs["group_size"])
    return np.asarray(w, np.float32)


@reference("mlx.QuantizedMatmul")
def quantized_matmul(args, attrs):
    w = _weight(args[1], attrs)
    return [np.matmul(args[0], w.T if attrs.get("transpose", True) else w)]


@reference("soliton.linear")
def linear(args, attrs):
    y = np.matmul(args[0], _weight(args[1], attrs).T)
    return [y + args[2] if len(args) > 2 else y]


@reference("soliton.glu_mlp")
def glu_mlp(args, attrs):
    x, gate, up, down = args
    g = np.matmul(x, _weight(gate, attrs).T)
    return [np.matmul(g / (1 + np.exp(-g)) * np.matmul(x, _weight(up, attrs).T), _weight(down, attrs).T)]
