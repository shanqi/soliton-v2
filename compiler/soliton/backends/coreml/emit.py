"""P11 `emit` for Core ML (10-backends.md): a lowered function, one `ne` region as P10 and P4 leave each function a
step program calls, as a MIL program whose one function is `main`.

- Arguments are inputs and results outputs, named by their state (`conv_0` for `conv[0]`; a next state's output
  `conv_0_next`) or role, numbered when a name repeats (names()); every op is named (`v<i>`), so no name MIL makes up
  shadows an input. A conv or recurrent state is a Core ML state: `StateTensorSpec`, read at the start and
  updated with its next value at the end; Core ML holds states in fp16 only, so with states="io" (the float32 check)
  it is an input and its next value an output. A KV cache the host writes (`readonly_io`) is an input.
- An inline constant keeps its declared precision in the float32 check too, as the interpreter's does.
- Each `ne.*` op is one MIL op, with three exceptions for Core ML's CPU runtime (coremltools 9.0, macOS 27.2): an op
  over constants only is computed here, a matmul's constant operand is transposed here rather than by the matmul
  (`matmul` of a constant y with transpose_y crashed or computed wrong), and a slice of a whole value is that value
  (one crashed). Constants are fp16 (fp32 in the check); an `exact` codes view is a
  `constexpr_blockwise_shift_scale` over its signed int4 or int8 codes with one scale per output channel, read only
  by its conv (EXP-0005).

The check (step 1.5): the float32 program run on the CPU equals the interpreter."""
import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Function, Program, types

from soliton.ir import views

OPSET = ct.target.iOS18
CORE_ML_STATES = frozenset({"conv", "recurrent"})
BINARY = {"ne.add": "add", "ne.sub": "sub", "ne.mul": "mul", "ne.real_div": "real_div", "ne.maximum": "maximum",
          "ne.minimum": "minimum"}
UNARY = {"ne.exp": "exp", "ne.log": "log", "ne.sqrt": "sqrt", "ne.sigmoid": "sigmoid", "ne.silu": "silu",
         "ne.tanh": "tanh"}
REDUCE = {"ne.reduce_sum": "reduce_sum", "ne.reduce_mean": "reduce_mean", "ne.reduce_max": "reduce_max"}


class EmitError(ValueError):
    """A function the emitter cannot write as a MIL program."""


def names(ports, next_states=False):
    """Each port's input or output name: its state (`conv[0]` → `conv_0`, and `conv_0_next` for a result that is a
    state's next value when `next_states`) or its role, numbered when it repeats."""
    out, seen = [], {}
    for p in ports:
        base = (p.state.replace("[", "_").replace("]", "") + ("_next" if next_states else "")) if p.state else p.role
        seen[base] = seen.get(base, -1) + 1
        out.append(base if not seen[base] else f"{base}_{seen[base]}")
    return out


def emit(module, name, weights, instance=None, precision="fp16", states="mlstate"):
    """Function `name` of the module (for `instance`, if it is a template's) as a MIL Program; `weights` maps weight ids
    to their data in the module's encodings (P5.bind)."""
    f = module.function(name)
    values = f.value_map()
    kinds = {s.name: s.kind for s in module.states}
    float_type, float_np = (types.fp16, np.float16) if precision == "fp16" else (types.fp32, np.float32)
    rebind = module.rebinding(name, instance) if instance is not None else {}
    formats = {w.id: w.source_format for w in module.weights}
    held = {p.value for p in f.args if p.state is not None and kinds.get(p.state) in CORE_ML_STATES and
            states == "mlstate"}
    specs = {}
    for p, n in zip(f.args, names(f.args), strict=True):
        v = values[p.value]
        if v.dtype not in ("fp16", "fp32", "bf16"):
            raise EmitError(f"{name}: argument {p.value} is {v.dtype}; the Neural Engine takes float inputs")
        spec = mb.StateTensorSpec if p.value in held else mb.TensorSpec
        specs[n] = spec(tuple(v.shape), dtype=float_type)

    def constant(vid):
        v = values[vid]
        if v.weight is None:                    # held in its declared precision, as the interpreter holds it
            return np.asarray(v.const["inline"], np.float16 if v.dtype == "fp16" else np.float32).astype(float_np)
        bound = rebind.get(v.weight, v.weight)
        if bound not in weights:
            raise EmitError(f"{name}: no data for weight {bound} (constant {vid})")
        data, fmt = weights[bound], formats.get(v.weight)
        if v.const.get("exact") == "codes":
            kernel, scale = views.exact_codes(v, data, fmt)
            storage = types.np_int4_dtype if v.dtype == "int4" else np.int8
            return mb.constexpr_blockwise_shift_scale(data=kernel.astype(storage), scale=scale.astype(float_np),
                                                      name=f"w_{len(env)}")
        return views.dense(v, data, fmt).astype(float_np)

    with Function(specs, OPSET) as func:
        env = {}
        for p, n in zip(f.args, names(f.args), strict=True):
            env[p.value] = mb.read_state(input=func.inputs[n], name=f"read_{n}") if p.value in held else \
                func.inputs[n]

        def get(vid):
            if vid not in env:
                if values[vid].const is None:
                    raise EmitError(f"{name}: {vid} is read before it is defined")
                env[vid] = constant(vid)
            return env[vid]
        for i, op in enumerate(f.ops):              # every op named, so no name MIL makes up can shadow an input
            env[op.results[0]] = _op(op, [get(o) for o in op.operands], name, f"v{i}")
        outputs = []
        for p, n in zip(f.results, names(f.results, next_states=True), strict=True):
            arg = next((q for q in f.args if q.state is not None and q.state == p.state and q.value in held), None)
            if arg is not None:
                mb.coreml_update_state(state=func.inputs[names(f.args)[f.args.index(arg)]], value=get(p.value))
            else:
                outputs.append(mb.identity(x=get(p.value), name=n))
        func.set_outputs(outputs)
    program = Program()
    program.add_function("main", func)
    return program


FOLD = {"ne.add": np.add, "ne.sub": np.subtract, "ne.mul": np.multiply, "ne.real_div": np.divide,
        "ne.maximum": np.maximum, "ne.minimum": np.minimum, "ne.exp": np.exp}


def _fold(op, args):
    """The op's value when every operand is a constant (a NumPy array), else None."""
    if not all(isinstance(x, np.ndarray) for x in args):
        return None
    k, a = op.kind, op.attrs
    dtype = args[0].dtype
    if k in FOLD:
        return np.asarray(FOLD[k](*(x.astype(np.float32) for x in args))).astype(dtype)
    if k == "ne.reshape":
        return args[0].reshape(a["shape"])
    if k == "ne.transpose":
        return np.ascontiguousarray(np.transpose(args[0], a["perm"]))
    if k == "ne.concat":
        return np.concatenate(args, axis=a["axis"])
    if k == "ne.slice":
        stride = a.get("stride") or [1] * args[0].ndim
        return np.ascontiguousarray(args[0][tuple(slice(b, e, st) for b, e, st in zip(a["begin"], a["end"], stride,
                                                                                       strict=True))])
    return None


def _op(op, args, where, name):
    k, a = op.kind, op.attrs
    folded = _fold(op, args)
    if folded is not None:
        return folded
    if k == "ne.matmul":                            # a constant operand comes transposed already
        (x, y), tx, ty = args, bool(a.get("transpose_x")), bool(a.get("transpose_y"))
        if isinstance(x, np.ndarray) and tx:
            x, tx = np.ascontiguousarray(np.swapaxes(x, -1, -2)), False
        if isinstance(y, np.ndarray) and ty:
            y, ty = np.ascontiguousarray(np.swapaxes(y, -1, -2)), False
        return mb.matmul(x=x, y=y, transpose_x=tx, transpose_y=ty, name=name)
    if k in BINARY:
        return getattr(mb, BINARY[k])(x=args[0], y=args[1], name=name)
    if k in UNARY:
        return getattr(mb, UNARY[k])(x=args[0], name=name)
    if k == "ne.rsqrt":
        zero = np.float32(0.0) if args[0].dtype == types.fp32 else np.float16(0.0)
        return mb.rsqrt(x=args[0], epsilon=zero, name=name)
    if k in REDUCE:
        return getattr(mb, REDUCE[k])(x=args[0], axes=list(a["axes"]), keep_dims=a.get("keep_dims", True), name=name)
    if k in ("ne.conv1x1", "ne.grouped_conv1x1"):
        return mb.conv(x=args[0], weight=args[1], groups=a.get("groups", 1), name=name,
                       **({"bias": args[2]} if len(args) > 2 else {}))
    if k == "ne.softmax":
        return mb.softmax(x=args[0], axis=a["axis"], name=name)
    if k == "ne.reshape":
        return mb.reshape(x=args[0], shape=list(a["shape"]), name=name)
    if k == "ne.transpose":
        return mb.transpose(x=args[0], perm=list(a["perm"]), name=name)
    if k == "ne.concat":
        return mb.concat(values=args, axis=a["axis"], name=name)
    if k == "ne.slice":
        stride = a.get("stride")
        if not any(a["begin"]) and list(a["end"]) == list(args[0].shape) and all(s == 1 for s in stride or []):
            return args[0]                  # the whole input: Core ML's CPU runtime crashes on such a slice
        return mb.slice_by_index(x=args[0], begin=list(a["begin"]), end=list(a["end"]), name=name,
                                 **({"stride": list(stride)} if stride else {}))
    raise EmitError(f"{where}: no Core ML emitter for {k} (op {op.id})")


def convert(program, precision="fp16", units="cpu_only", load=True):
    """The program as an ML Program model: fp16 or fp32 compute, on the given compute units; `load=False` only builds
    it (to save or package it)."""
    compute = {"fp16": ct.precision.FLOAT16, "fp32": ct.precision.FLOAT32}[precision]
    unit = {"cpu_only": ct.ComputeUnit.CPU_ONLY, "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE}[units]
    return ct.convert(program, convert_to="mlprogram", minimum_deployment_target=OPSET, compute_precision=compute,
                      compute_units=unit, skip_model_load=not load)
