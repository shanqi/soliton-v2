"""MLX replay (04-tracing.md, verification 1): a traced function run op by op with the MLX call that makes each
primitive, on the device it was captured on. Same primitives, same arguments, same inputs: its results equal the
captured callable's bit for bit, which checks the importer and the argument schema exactly, where the reference
interpreter (a different implementation) can only agree within tolerance. Composites run their reference function."""
import mlx.core as mx

from soliton.ir.typerules import recorded_slice

from .capture import default_device

DTYPES = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16, "int8": mx.int8, "int16": mx.int16,
          "int32": mx.int32, "uint8": mx.uint8, "uint32": mx.uint32, "bool": mx.bool_}
REDUCE = {"sum": mx.sum, "prod": mx.prod, "min": mx.min, "max": mx.max, "and": mx.all, "or": mx.any}
ELEMENTWISE = {"Add": mx.add, "Subtract": mx.subtract, "Multiply": mx.multiply, "Divide": mx.divide,
               "Maximum": mx.maximum, "Minimum": mx.minimum, "LogAddExp": mx.logaddexp, "Power": mx.power,
               "Equal": mx.equal, "NotEqual": mx.not_equal, "Greater": mx.greater, "GreaterEqual": mx.greater_equal,
               "Less": mx.less, "LessEqual": mx.less_equal, "Select": mx.where, "Negative": mx.negative, "Abs": mx.abs,
               "Square": mx.square, "Exp": mx.exp, "Log": mx.log, "Sqrt": mx.sqrt, "Rsqrt": mx.rsqrt,
               "Sigmoid": mx.sigmoid, "Sin": mx.sin, "Cos": mx.cos, "Tanh": mx.tanh, "Matmul": mx.matmul}


class ReplayError(RuntimeError):
    pass


def _slice(x, a):
    """MLX's recorded slice arguments (normalized once by MLX) as Python slices, as the type rules read them."""
    return [x[tuple(recorded_slice(b, e, s) for b, e, s in zip(a["start"], a["stop"], a["strides"], strict=True))]]


def _rms_norm(xs, a):
    x, w = xs
    return [mx.fast.rms_norm(x, None if w.ndim == 0 and w.item() == 1.0 else w, a["eps"])]


def _rope(xs, a):
    if not a["forward"]:
        raise ReplayError("RoPE with forward = False (its inverse) has no MLX call")
    x, offset, *freqs = xs
    return [mx.fast.rope(x, a["dims"], traditional=a["traditional"], base=None if freqs else a["base"],
                         scale=a["scale"], offset=offset, freqs=freqs[0] if freqs else None)]


def _attention(xs, a):
    q, k, v, *mask = xs
    return [mx.fast.scaled_dot_product_attention(q, k, v, scale=a["scale"],
                                                 mask=mask[0] if mask else "causal" if a["do_causal"] else None)]


def _quantized_matmul(xs, a):
    x, (w, scales, biases) = xs
    return [mx.quantized_matmul(x, w, scales, biases, transpose=a["transpose"], group_size=a["group_size"],
                                bits=a["bits"], mode="affine")]


def _conv(xs, a):
    x, w = xs
    return [mx.conv_general(x, w, stride=a["strides"], padding=(a["padding_lo"], a["padding_hi"]),
                            kernel_dilation=a["kernel_dilation"], input_dilation=a["input_dilation"],
                            groups=a["groups"], flip=a["flip"])]


def _elementwise(f):
    return lambda xs, a: [f(*xs)]


OPS = {
    **{f"mlx.{name}": _elementwise(f) for name, f in ELEMENTWISE.items()},
    "mlx.AsType": lambda xs, a: [xs[0].astype(DTYPES[a["dtype"]])],
    "mlx.Full": lambda xs, a: [mx.full(a["shape"], xs[0])],
    "mlx.Arange": lambda xs, a: [mx.arange(a["start"], a["stop"], a["step"], dtype=DTYPES[a["dtype"]])],
    "mlx.Broadcast": lambda xs, a: [mx.broadcast_to(xs[0], a["shape"])],
    "mlx.Reshape": lambda xs, a: [mx.reshape(xs[0], a["shape"])],
    "mlx.Transpose": lambda xs, a: [mx.transpose(xs[0], a["axes"])],
    "mlx.Squeeze": lambda xs, a: [mx.squeeze(xs[0], a["axes"])],
    "mlx.ExpandDims": lambda xs, a: [mx.expand_dims(xs[0], a["axes"])],
    "mlx.Flatten": lambda xs, a: [mx.flatten(xs[0], a["start_axis"], a["end_axis"])],
    "mlx.Unflatten": lambda xs, a: [mx.unflatten(xs[0], a["axis"], a["shape"])],
    "mlx.Concatenate": lambda xs, a: [mx.concatenate(xs, a["axis"])],
    "mlx.Split": lambda xs, a: mx.split(xs[0], a["indices"], a["axis"]),
    "mlx.Slice": lambda xs, a: _slice(xs[0], a),
    "mlx.DynamicSlice": lambda xs, a: [mx.slice(xs[0], xs[1], a["axes"], a["slice_size"])],
    "mlx.DynamicSliceUpdate": lambda xs, a: [mx.slice_update(xs[0], xs[1], xs[2], a["axes"])],
    "mlx.GatherAxis": lambda xs, a: [mx.take_along_axis(xs[0], xs[1], a["axis"])],
    "mlx.Reduce": lambda xs, a: [REDUCE[a["reduce_type"]](xs[0], a["axes"], keepdims=a["keepdims"])],
    "mlx.Softmax": lambda xs, a: [mx.softmax(xs[0], a["axes"], precise=a["precise"])],
    "mlx.RMSNorm": _rms_norm,
    "mlx.RoPE": _rope,
    "mlx.ScaledDotProductAttention": _attention,
    "mlx.QuantizedMatmul": _quantized_matmul,
    "mlx.Convolution": _conv,
}


def constant(value, weights):
    if value.weight is not None:
        if value.weight not in weights:
            raise ReplayError(f"no data for weight {value.weight} (constant {value.id})")
        return weights[value.weight]
    return mx.array(value.const["inline"], dtype=DTYPES[value.dtype])


def run(module, name, inputs, weights, device="gpu", instance=None):
    """Run function `name` of `module` with MLX on `device`: inputs map argument value ids to arrays, weights map
    weight ids to arrays, or to (codes, scales, biases) for MLX affine weights. With `instance`, a template function
    runs with that instance's weights. Returns {result value id: array}, evaluated."""
    if instance is not None:
        weights = {**weights, **{w: weights[bound] for w, bound in module.rebinding(name, instance).items()}}
    with default_device(device):
        out = _run(module, module.function(name), inputs, weights)
        mx.eval(list(out.values()))
    return out


def _run(module, f, inputs, weights):
    env = {v.id: constant(v, weights) for v in f.values if v.const is not None}
    env.update({p.value: mx.array(inputs[p.value]) for p in f.args})
    for op in f.ops:
        args = [env[v] for v in op.operands]
        if op.composite is not None:
            ref = module.function(op.composite["reference"])
            out = _run(module, ref, {p.value: a for p, a in zip(ref.args, args, strict=True)}, weights)
            results = [out[p.value] for p in ref.results]
        elif op.kind in OPS:
            results = OPS[op.kind](args, op.attrs)
        else:
            raise ReplayError(f"{f.name}: op {op.id} ({op.kind}) has no MLX replay")
        for vid, array in zip(op.results, results, strict=True):
            env[vid] = array
    return {p.value: env[p.value] for p in f.results}
