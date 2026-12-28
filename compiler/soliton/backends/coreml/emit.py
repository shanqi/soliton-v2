"""P11 `emit` for Core ML (10-backends.md): a lowered function, one `ne` region as P10 and P4 leave each function a
step program calls, as a MIL program whose one function is `main`.

- Arguments are inputs and results outputs, named by their state (`conv_0` for `conv[0]`; a next state's output
  `conv_0_next`) or role, numbered when a name repeats (names()); every op is named (`v<i>`), so no name MIL makes up
  shadows an input. A conv or recurrent state is an input and its next value an output (states="io"), which the
  runtime carries from call to call; a KV cache the host writes (`readonly_io`) is an input. With states="mlstate"
  (fp16 only) a conv or recurrent state is a Core ML state instead: `StateTensorSpec`, read at the start and updated
  with its next value at the end. That is no longer what a bundle is built with: on macOS 27.3.1 Core ML's CPU loads
  no function that reads more than one state ("E5MinimalCpu only allows a single matched pattern"), whatever reads
  them, so neither a CPU-only run nor a function small enough to be planned on the CPU could load.
- An inline constant keeps its declared precision in the float32 check too, as the interpreter's does.
- `ne.attention` is MIL's `scaled_dot_product_attention`, which takes rows of values where the IR has columns and
  divides the scores by √D itself: transposes about it, and the queries times √D · scale. Its mask is written out for
  every query, as Core ML's operation wants it.
- In a module whose compute policy is the GPU's (a picture encoder's), a function is written over rows of channels, as
  the GPU computes it in about 0.6 of the time (ByRows): a 1x1 conv is the matrix product it is (`linear`), and what
  lies between products and attention follows their layout. The IR's (1, C, 1, S) and convs are the Neural Engine's.
- Each other `ne.*` op is one MIL op, with three exceptions for Core ML's CPU runtime (coremltools 9.0, macOS 27.2,
  EXP-0031): simple ops over constants are computed here, a matmul's operand that derives from constants alone is
  transposed before the matmul rather than by it (`matmul` of a constant y with transpose_y crashed or computed wrong),
  and a slice of a whole value is that value (one crashed). A function with no output but its states, with two
  results for one state, with Core ML states in a build that is not fp16, or that writes a state Core ML does not
  hold as one (state_blend's KV caches, ADR-029), is refused. Constants are fp16 (fp32 in the check); an `exact`
  codes view is a `constexpr_blockwise_shift_scale` over its signed int4 or int8 codes with one scale per output
  channel, a scaled constant (int8, `int8-pc`) one over its codes with its rows' scales, and a palettized constant
  (uint4, uint2) a `constexpr_lut_to_dense` over its indices with one table per group of output channels, each read
  only by its conv (EXP-0005, EXP-0028). A uint2 constant that is zero in at least ZEROS of its places is written as
  the places that are not and their indices (`constexpr_lut_to_sparse`, then `constexpr_sparse_to_dense`): the same
  weights, which the Neural Engine then reads faster. Core ML's CPU computes an fp16 conv over tables of
  32 rows wrong when S > 1, while 8, 16 and 64 rows are right and the Neural Engine computes 32 and 16 rows alike, bit
  for bit and as fast (EXP-0040), so a table of 32 rows is written twice, as two of 16.

The check (step 1.5): the float32 program run on the CPU equals the interpreter."""
from dataclasses import replace

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Function, Program, types

from soliton.ir import views

OPSET = ct.target.iOS18
CPU_FAULTY_LUT_ROWS = 32    # Core ML's CPU computes an fp16 conv over tables of 32 rows wrong when S > 1 (EXP-0040)
INDICES = {"uint2": types.np_uint2_dtype, "uint4": types.np_uint4_dtype}     # a palettized constant's storage
ZEROS = 1 / 3               # the share of zeros from which a 2-bit constant is written without them
CORE_ML_STATES = frozenset({"conv", "recurrent"})
BINARY = {"ne.add": "add", "ne.sub": "sub", "ne.mul": "mul", "ne.real_div": "real_div", "ne.maximum": "maximum",
          "ne.minimum": "minimum"}
UNARY = {"ne.exp": "exp", "ne.log": "log", "ne.sqrt": "sqrt", "ne.sigmoid": "sigmoid", "ne.silu": "silu",
         "ne.tanh": "tanh"}
REDUCE = {"ne.reduce_sum": "reduce_sum", "ne.reduce_mean": "reduce_mean", "ne.reduce_max": "reduce_max"}


class EmitError(ValueError):
    """A function the emitter cannot write as a MIL program."""


def names(ports, next_states=False, taken=()):
    """Each port's input or output name: its state (`conv[0]` → `conv_0`, and `conv_0_next` for a result that is a
    state's next value when `next_states`) or its role, numbered until it is unique and not `taken`."""
    out, used = [], set(taken)
    for p in ports:
        base = (p.state.replace("[", "_").replace("]", "") + ("_next" if next_states else "")) if p.state else p.role
        n, k = base, 0
        while n in used:
            k += 1
            n = f"{base}_{k}"
        used.add(n)
        out.append(n)
    return out


def _lookup(indices, tables, dtype, name):
    """A palettized constant: `indices` (O, …) into `tables` (O / rows, 1, …, 2^bits, 1), whole or, for 2-bit indices
    many of which stand for zero, as the places of the others."""
    if dtype is INDICES["uint2"]:
        table = np.repeat(tables.reshape(tables.shape[0], -1), indices.shape[0] // tables.shape[0], axis=0)
        there = np.take_along_axis(table, indices.reshape(indices.shape[0], -1), 1).reshape(indices.shape) != 0
        if there.any() and 1 - there.mean() >= ZEROS:
            mask, values = mb.constexpr_lut_to_sparse(indices_mask=there.astype(types.np_uint1_dtype),
                                                      indices_nonzero_data=indices[there].astype(dtype), lut=tables,
                                                      name=f"{name}_nonzero")
            return mb.constexpr_sparse_to_dense(nonzero_data=values, mask=mask, name=name)
    return mb.constexpr_lut_to_dense(indices=indices.astype(dtype), lut=tables, name=name)


def output_names(f):
    """The outputs' names for function f: its results' names, none an input's."""
    return names(f.results, next_states=True, taken=names(f.args))


def ports(module, name, states="io"):
    """The emitted model's ports for function `name`: {"inputs", "outputs", "states"}, each a list of names; a Core ML
    state is neither an input nor an output (its next value updates it)."""
    f = module.function(name)
    kinds = {s.name: s.kind for s in module.states}
    held = {p.state for p in f.args if p.state is not None and kinds.get(p.state) in CORE_ML_STATES} \
        if states == "mlstate" else set()
    args = list(zip(f.args, names(f.args), strict=True))
    return {"inputs": [n for p, n in args if p.state not in held or p.state is None],
            "outputs": [n for p, n in zip(f.results, output_names(f), strict=True) if p.state not in held or
                        p.state is None],
            "states": [n for p, n in args if p.state is not None and p.state in held]}


def _bf16(x):
    """float32 rounded to bfloat16 (to nearest, ties to even), held in float32."""
    bits = np.asarray(x, np.float32).view(np.uint32)
    bits = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return bits.view(np.float32)


def emit(module, name, weights, instance=None, precision="fp16", states="io"):
    """Function `name` of the module (for `instance`, if it is a template's) as a MIL Program; `weights` maps weight ids
    to their data in the module's encodings (P5.bind)."""
    f = module.function(name)
    values = f.value_map()
    kinds = {s.name: s.kind for s in module.states}
    float_type, float_np = (types.fp16, np.float16) if precision == "fp16" else (types.fp32, np.float32)
    rebind = module.rebinding(name, instance) if instance is not None else {}
    formats = {w.id: w.source_format for w in module.weights}
    rows = ByRows(module, f, values)
    held = {p.value for p in f.args if p.state is not None and kinds.get(p.state) in CORE_ML_STATES and
            states == "mlstate"}
    if held and precision != "fp16":
        raise EmitError(f"{name}: Core ML holds states in fp16 only; a {precision} build takes its states as inputs "
                        "and outputs (states='io')")
    device_written = sorted({p.state for p in f.results if p.state is not None and
                             kinds.get(p.state) not in CORE_ML_STATES} if precision == "fp16" else set())
    if device_written:
        raise EmitError(f"{name}: the device writes {', '.join(device_written)}, which only state_blend does "
                        "(ADR-029); it has no Core ML emitter yet")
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
            data = np.asarray(v.const["inline"], np.float16 if v.dtype == "fp16" else np.float32)
            return (_bf16(data) if v.dtype == "bf16" else data).astype(float_np)
        bound = rebind.get(v.weight, v.weight)
        if bound not in weights:
            raise EmitError(f"{name}: no data for weight {bound} (constant {vid})")
        data, fmt = weights[bound], formats.get(v.weight)
        matrix = (lambda x: x[:, :, 0, 0]) if vid in rows.matrices else (lambda x: x)  # (O, I, 1, 1) as (O, I)
        if v.const.get("exact") == "codes":
            kernel, scale = map(matrix, views.exact_codes(v, data, fmt))
            storage = types.np_int4_dtype if v.dtype == "int4" else np.int8
            return mb.constexpr_blockwise_shift_scale(data=kernel.astype(storage), scale=scale.astype(float_np),
                                                      name=f"w_{len(env)}")
        if v.dtype == "int8" and "exact" not in v.const:
            codes, scale = map(matrix, views.scaled(v, data))
            return mb.constexpr_blockwise_shift_scale(data=codes.astype(np.int8), scale=scale.astype(float_np),
                                                      name=f"w_{len(env)}")
        if v.dtype in INDICES:
            indices, tables = map(matrix, views.palettized(v, data))
            if tables.shape[0] * CPU_FAULTY_LUT_ROWS == indices.shape[0]:
                tables = np.repeat(tables, 2, axis=0)           # each table twice, one per 16 rows (EXP-0040)
            return _lookup(indices, tables.astype(float_np), INDICES[v.dtype], f"w_{len(env)}")
        return matrix(views.dense(v, data, fmt)).astype(float_np)

    written = [p.state for p in f.results if p.state is not None and any(q.state == p.state and q.value in held
                                                                          for q in f.args)]
    if len(written) != len(set(written)):
        raise EmitError(f"{name}: a state is written by more than one result ({sorted(written)})")
    if len(written) == len(f.results):
        raise EmitError(f"{name}: every result is a Core ML state; a Core ML model needs an output")
    with Function(specs, OPSET) as func:
        env, derived = {}, set()                # derived: values computed from constants alone
        for p, n in zip(f.args, names(f.args), strict=True):
            env[p.value] = mb.read_state(input=func.inputs[n], name=f"read_{n}") if p.value in held else \
                func.inputs[n]

        def get(vid):
            if vid not in env and vid in rows.held:
                env[vid] = rows.columns(vid)
            if vid not in env:
                if values[vid].const is None:
                    raise EmitError(f"{name}: {vid} is read before it is defined")
                env[vid] = constant(vid)
                derived.add(vid)
            return env[vid]
        for i, op in enumerate(f.ops):              # every op named, so no name MIL makes up can shadow an input
            if rows.emit(op, get, derived, name, f"v{i}"):
                continue
            args = [get(o) for o in op.operands]
            fixed = [o in derived for o in op.operands]
            env[op.results[0]] = _op(op, args, name, f"v{i}", fixed)
            if tuple(env[op.results[0]].shape) != tuple(values[op.results[0]].shape):
                raise EmitError(f"{name}: op {op.id} ({op.kind}) emits shape {tuple(env[op.results[0]].shape)}, the "
                                f"IR declares {tuple(values[op.results[0]].shape)}")
            if all(fixed):
                derived.update(op.results)
        outputs = []
        for p, n in zip(f.results, output_names(f), strict=True):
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
    """The op's value when every operand is a constant (a NumPy array), else None. EmitError for a fold that
    overflows its dtype from finite operands (P8b's 2^K·exp(A_log) for a model whose decay rate is that large, say):
    the program would hold an infinity where the IR holds a number."""
    if not all(isinstance(x, np.ndarray) for x in args):
        return None
    k, a = op.kind, op.attrs
    dtype = args[0].dtype
    if k in FOLD:
        with np.errstate(over="ignore"):
            out = np.asarray(FOLD[k](*(x.astype(np.float32) for x in args))).astype(dtype)
        if np.issubdtype(dtype, np.floating) and not np.isfinite(out).all() and \
                all(np.isfinite(x).all() for x in args if np.issubdtype(x.dtype, np.floating)):
            raise EmitError(f"op {op.id} ({k}) folds its constants to a value {np.dtype(dtype).name} cannot hold "
                            f"(largest {float(np.nanmax(np.abs(FOLD[k](*(x.astype(np.float64) for x in args))))):g})")
        return out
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


def _transposed(x, name):
    """x with its last two axes swapped: here for an array, else by a transpose MIL folds when x is constant."""
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(np.swapaxes(x, -1, -2))
    perm = list(range(len(x.shape)))
    perm[-2:] = perm[-1], perm[-2]
    return mb.transpose(x=x, perm=perm, name=name)


def _attention(args, scale, name):
    """`ne.attention` over (1, H, S, D) values, the IR's (1, H, D, S) transposed, as MIL's operation."""
    q, k, v = args[:3]
    _, _, rows, dims = q.shape
    if scale * dims ** 0.5 != 1.0:
        q = mb.mul(x=q, y=(np.float32 if q.dtype == types.fp32 else np.float16)(scale * dims ** 0.5), name=f"{name}_qs")
    mask = {}
    if len(args) > 3:
        given = args[3].shape[2]
        mask = {"attn_mask": args[3] if given == rows else mb.tile(x=args[3], reps=[1, 1, rows, 1],
                                                                  name=f"{name}_mask")}
    return mb.scaled_dot_product_attention(query=q, key=k, value=v, **mask, name=name)


class ByRows:
    """A function of the GPU's as programs over rows of channels: `held` maps a value to a permutation of its axes and
    the MIL value in that order, C (1, C, 1, S) as (1, 1, S, C) and D (1, H, D, S) as (1, H, S, D). A conv makes the
    first and attention the second; a reshape between channels and heads goes from one to the other, and an elementwise
    op, a reduction, a slice or a concat of such a value stays in its order. Anything else reads the value in the IR's
    order (`columns`), transposed once. Of a function of the Neural Engine's, nothing, nor of one with grouped convs
    (exact codes, whose biases go with their groups' sums): on macOS 27.3.1 Core ML computes a sum over groups that lies
    between two transposes wrong, on any device, where the function has summed over the same axis before."""
    C, D = (0, 2, 3, 1), (0, 1, 3, 2)

    def __init__(self, module, f, values):
        self.values, self.held = values, {}
        self.on = module.metadata.get("lowering", {}).get("compute_policy", "ne") == "gpu" and \
            all(op.kind != "ne.grouped_conv1x1" for op in f.ops)
        others = {o for op in f.ops for i, o in enumerate(op.operands) if op.kind != "ne.conv1x1" or i != 1}
        # the weights read as (O, I) matrices: those that 1x1 convs alone read, as their weights
        self.matrices = {op.operands[1] for op in f.ops if self.on and op.kind == "ne.conv1x1" and
                         values[op.operands[1]].weight is not None and len(values[op.operands[1]].shape) == 4} - \
            others - {p.value for p in f.results}

    def columns(self, vid):
        """A held value in the IR's order."""
        perm, x = self.held[vid]
        return mb.transpose(x=x, perm=list(np.argsort(perm)), name=f"{x.name}_columns")

    def _in(self, vid, perm, get):
        """Value `vid` in the order `perm`: a constant's data, a held value, or the value transposed (and then held);
        None where it has no such order (another rank, a compressed constant)."""
        if vid in self.held and self.held[vid][0] == perm:
            return self.held[vid][1]
        x = get(vid)
        if isinstance(x, np.ndarray):
            return x if x.ndim == 0 else np.ascontiguousarray(np.transpose(x, perm)) if x.ndim == 4 else None
        if self.values[vid].const is not None or len(x.shape) != 4:
            return None
        y = mb.transpose(x=x, perm=list(perm), name=f"{x.name}_rows_{''.join(map(str, perm))}")
        if vid not in self.held:
            self.held[vid] = (perm, y)
        return y

    def emit(self, op, get, derived, where, name):
        """Whether the op is written over rows here, its result held."""
        if not self.on or all(o in derived for o in op.operands):
            return False
        out = self._rows(op, get, where, name)
        if out is None:
            return False
        perm, x = out
        want = tuple(self.values[op.results[0]].shape[a] for a in perm)
        if tuple(x.shape) != want:
            raise EmitError(f"{where}: op {op.id} ({op.kind}) emits rows of shape {tuple(x.shape)}, the IR declares "
                            f"{want}")
        self.held[op.results[0]] = out
        return True

    def _rows(self, op, get, where, name):
        k, a, xs = op.kind, op.attrs, op.operands
        if k == "ne.conv1x1" and xs[1] in self.matrices:
            bias = {"bias": np.asarray(get(xs[2])).reshape(-1)} if len(xs) > 2 else {}
            return self.C, mb.linear(x=self._in(xs[0], self.C, get), weight=get(xs[1]), **bias, name=name)
        if k == "ne.attention":
            mask = [get(xs[3])] if len(xs) > 3 else []
            return self.D, _attention([self._in(x, self.D, get) for x in xs[:3]] + mask, a["scale"], name)
        order = next((self.held[x][0] for x in xs if x in self.held), None)
        if order is None:
            return None
        if k == "ne.reshape":
            return self._reshaped(xs[0], tuple(a["shape"]), name)
        if k in BINARY or k in UNARY or k == "ne.rsqrt":
            attrs = a
        elif k in REDUCE and a.get("keep_dims", True):
            attrs = {**a, "axes": [order.index(x % 4) for x in a["axes"]]}
        elif k == "ne.concat":
            attrs = {**a, "axis": order.index(a["axis"] % 4)}
        elif k == "ne.slice":
            attrs = {**a, **{n: [a[n][x] for x in order] for n in ("begin", "end", "stride") if a.get(n)}}
        else:
            return None
        args = [self._in(x, order, get) for x in xs]
        if any(x is None for x in args):
            return None
        return order, _op(replace(op, attrs=attrs), args, where, name)

    def _reshaped(self, vid, shape, name):
        """Channels split into heads, or heads joined into channels; None for any other reshape."""
        order, x = self.held[vid]
        source = tuple(self.values[vid].shape)
        if len(shape) != 4 or source[0] != 1 or shape[0] != 1 or source[3] != shape[3]:
            return None
        if order == self.C and source[2] == 1:
            _, heads, dims, rows = shape
            split = mb.reshape(x=x, shape=[1, rows, heads, dims], name=f"{name}_split")
            return self.D, mb.transpose(x=split, perm=[0, 2, 1, 3], name=name)
        if order == self.D and shape[2] == 1:
            joined = mb.transpose(x=x, perm=[0, 2, 1, 3], name=f"{name}_joined")
            return self.C, mb.reshape(x=joined, shape=[1, 1, shape[3], shape[1]], name=name)
        return None


def _op(op, args, where, name, fixed=None):
    """One IR op as MIL; `fixed` tells which operands derive from constants alone."""
    k, a = op.kind, op.attrs
    fixed = fixed or [isinstance(x, np.ndarray) for x in args]
    folded = _fold(op, args)
    if folded is not None:
        return folded
    if k == "ne.matmul":                            # a constant operand comes transposed already, however it is made
        (x, y), tx, ty = args, bool(a.get("transpose_x")), bool(a.get("transpose_y"))
        if fixed[0] and tx:
            x, tx = _transposed(x, f"{name}_xt"), False
        if fixed[1] and ty:
            y, ty = _transposed(y, f"{name}_yt"), False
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
        bias = args[2] if len(args) > 2 else None
        if isinstance(bias, np.ndarray):
            bias = bias.reshape(-1)                 # MIL takes a conv's bias as (Cout,)
        return mb.conv(x=args[0], weight=args[1], groups=a.get("groups", 1), name=name,
                       **({"bias": bias} if bias is not None else {}))
    if k == "ne.attention":
        turned = [_transposed(x, f"{name}_{n}") for x, n in zip(args[:3], "qkv", strict=True)]
        return _transposed(_attention([*turned, *args[3:]], a["scale"], f"{name}_rows"), name)
    if k == "ne.softmax":
        return mb.softmax(x=args[0], axis=a["axis"], name=name)
    if k == "ne.reshape":
        return mb.reshape(x=args[0], shape=list(a["shape"]), name=name)
    if k == "ne.transpose":
        return mb.transpose(x=args[0], perm=list(a["perm"]), name=name)
    if k == "ne.concat":
        return mb.concat(values=args, axis=a["axis"], name=name)
    if k == "ne.slice":                     # the IR's bounds are Python's: emitted as the indices they take
        stride = a.get("stride")
        shape = list(args[0].shape)
        bounds = [slice(b, e, s).indices(n) for b, e, s, n in
                  zip(a["begin"], a["end"], stride or [1] * len(shape), shape, strict=True)]
        if any(s < 0 for *_, s in bounds):
            raise EmitError(f"{where}: op {op.id} slices in reverse, whose bounds Core ML reads otherwise than Python")
        if all(range(*b) == range(n) for b, n in zip(bounds, shape, strict=True)):
            return args[0]                  # the whole input: Core ML's CPU runtime crashes on such a slice
        return mb.slice_by_index(x=args[0], begin=[b[0] for b in bounds], end=[b[1] for b in bounds], name=name,
                                 **({"stride": [b[2] for b in bounds]} if stride else {}))
    raise EmitError(f"{where}: no Core ML emitter for {k} (op {op.id})")


def convert(program, precision="fp16", units="cpu_only", load=True, path=None):
    """The program as an ML Program model: fp16 or fp32 compute, on the given compute units; `load=False` only builds
    it (to save or package it); `path` (….mlpackage) is where it is written, else a temporary package."""
    compute = {"fp16": ct.precision.FLOAT16, "fp32": ct.precision.FLOAT32}[precision]
    unit = {"cpu_only": ct.ComputeUnit.CPU_ONLY, "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE}[units]
    return ct.convert(program, convert_to="mlprogram", minimum_deployment_target=OPSET, compute_precision=compute,
                      compute_units=unit, skip_model_load=not load, **({"package_dir": str(path)} if path else {}))
