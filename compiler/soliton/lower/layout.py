"""P6 `layout_bc1s` (05-ir-and-passes.md, Layout rules): the semantic ops rewritten as Neural Engine ops (`ne.*`) over
BC1S values, converting each function's layout once, at its boundary.

| Standard (traced) value | BC1S value (`layout`) | form |
|---|---|---|
| rows (B, S, C) | (B, C, 1, S), `bc1s` | rows |
| per-head (B, S, H, D) | (B, H, D, S), `bc1s_heads`: a channel split, so no data moves | rows |
| per-head (B, H, S, D) | the same (B, H, D, S) | heads |

Both per-head standard layouts map to one BC1S value, so the transposes between them vanish; a reshape between rows
and per-head values is a channel reshape, a split on the last axis a channel or head-dimension slice, and a join on
the last axis a concat over the same (the mtp drafter joins its two normed inputs, ADR-045; a rotary embedding written
out joins a head's turned parts). The mean of each n neighbouring rows (`soliton.mean_rows`) is one over an axis of n
that the rows are split into. Projections
become 1×1 convs whose weights are declared (O, I, 1, 1), a palettized weight's uint4 indices and a scaled weight's
int8 codes among them (one compressed kernel each); an MLX affine weight that `exact` keeps as stored takes M0's
grouped-conv decomposition (EXP-0006),
its signed codes and scales one compressed kernel and b + 2^(bits − 1)·s another; norms reduce over channels or a
head's dimension in M0's fp16-safe form; RoPE rotates a head's dimension with the host's (1, 1, dims, S) tables as
they come; sigmoid, SiLU and GELU take their composed forms
(activations.py). Constants are stated at full precision and are
weak in the ne rules.

Ops a later pass lowers (attention P7, KV writes P8, the recurrence and the causal conv P8b) and anything this pass
does not know keep their standard values, behind explicit bridges (`ne.transpose`, `ne.reshape`) that those passes
absorb; a lowered op bridges a standard operand in when its layout is unambiguous (rows, or the form another operand
gives). The hidden argument and result become `bc1s` ports, as do the other rows the host makes (`embeddings`, token
rows beside the hidden ones; `layer_embeddings`, a block's own; `position_rows`, a picture's), and the tables it makes
for a head's dimension, `cos` and `sin`, `bc1s_heads` ports; so do the rows a drafter gives the host to pick a token by
(`cluster_scores`, `cluster_rows`); every other port keeps its layout. The check is fp32
tolerance (the norms scale before they square)."""
import math

from soliton import ir
from soliton.ir import views

from . import activations
from .rewrite import Graph, consistent, logits_of, stamp, substitute

PASS = "P6"
BC1S, HEADS = "bc1s", "bc1s_heads"
MAX_PRESCALE = 64.0          # a norm's input may reach 65504 / 64 = 1023 before its prescale overflows fp16
ROWS, HEADS_FIRST = "rows", "heads"
ROW_PORTS = ("hidden", "embeddings", "layer_embeddings", "position_rows")     # rows that the host makes in BC1S
ROW_RESULTS = ("hidden_out", "cluster_scores", "cluster_rows")                # rows that the host takes in BC1S
HEAD_PORTS = ("cos", "sin")                                   # and tables (B, S, 1, D) for the values of a head
BINARY = {"mlx.Add": "ne.add", "mlx.Subtract": "ne.sub", "mlx.Multiply": "ne.mul", "mlx.Divide": "ne.real_div",
          "mlx.Maximum": "ne.maximum", "mlx.Minimum": "ne.minimum", "soliton.residual_add": "ne.add"}
UNARY = {"mlx.Sigmoid": "composed", "mlx.Exp": "ne.exp", "mlx.Log": "ne.log", "mlx.Sqrt": "ne.sqrt",
         "mlx.Rsqrt": "ne.rsqrt", "mlx.Tanh": "ne.tanh", "mlx.Negative": "negated"}
TO_BC = {(BC1S, ROWS): [0, 2, 1], (HEADS, ROWS): [0, 2, 3, 1], (HEADS, HEADS_FIRST): [0, 1, 3, 2]}
TO_STD = {(BC1S, ROWS): [0, 2, 1], (HEADS, ROWS): [0, 3, 1, 2], (HEADS, HEADS_FIRST): [0, 1, 3, 2]}


def bc_shape(shape, kind, form=ROWS):
    """The BC1S shape of a standard shape."""
    if kind == BC1S:
        b, s, c = shape
        return (b, c, 1, s)
    if form == ROWS:
        b, s, h, d = shape
    else:
        b, h, s, d = shape
    return (b, h, d, s)


class Lowering:
    def __init__(self, f, head_shards=1, tables=None, scaled=()):
        self.f, self.values = f, {v.id: v for v in f.values}
        self.ops, self.bc, self.pending, self.n = [], {}, set(), 0
        self.shards, self.logits = head_shards, {p.value for p in f.results if p.role == "logits"}
        self.tails = {op.results[0]: tail for op, tail in logits_of(Graph(f))} if head_shards > 1 else {}
        self.tables = tables or {}          # weight id: output channels per table of a palettized weight
        self.scaled = scaled                # the palettized weights with a scale per output channel
        self.did_shard, self.done = False, set()         # done: ops lowered with the projection they follow

    # -- values and ops
    def new(self, shape, dtype, layout, hint):
        self.n += 1
        v = ir.Value(f"{hint}.p6.{self.n}", tuple(shape), dtype, layout)
        self.values[v.id] = v
        return v.id

    def one(self, kind, operands, attrs, origin, layout=BC1S):
        """One ne op over `operands`, its result typed by the rule; returns the result id."""
        ((shape, dtype),) = ir.infer(kind, [self.values[o] for o in operands], attrs)
        out = self.new(shape, dtype, layout, origin.id)
        self.ops.append(stamp(ir.Op(f"{origin.id}.p6.{self.n}", kind, list(operands), [out], attrs,
                                    {"params": origin.provenance.get("params", []),
                                     "passes": list(origin.provenance.get("passes", [])),
                                     **({"primitive": origin.provenance["primitive"]}
                                        if "primitive" in origin.provenance else {})}), PASS))
        return out

    def const(self, x, origin):
        """A scalar constant at full precision (fp32): weak in the ne rules, so it keeps the other operand's dtype."""
        self.n += 1
        v = ir.Value(f"{origin.id}.p6c.{self.n}", (), "fp32", const={"inline": float(x)})
        self.values[v.id] = v
        return v.id

    def emitter(self, origin, layout):
        """(emit, const) for the composed activations: ops in `layout`, full-precision constants."""
        return (lambda kind, operands, attrs: self.one(kind, operands, attrs, origin, layout),
                lambda x: self.const(x, origin))

    def weight_as(self, vid, shape, dtype=None, **view):
        """Weight constant vid declared in `shape`, its consumer's layout of the stored array (or, with `view`, a
        part of its decomposition)."""
        v = self.values[vid]
        self.n += 1
        out = ir.Value(f"{vid}.p6w.{self.n}", tuple(shape), dtype or v.dtype, BC1S, v.role, {**v.const, **view})
        self.values[out.id] = out
        return out.id

    def project(self, x, w, op):
        """W·x for x (1, I, 1, S): a 1×1 conv over a dense weight, or over the table entries of a palettized one with a
        scale per output channel, whose rows are then multiplied by the scales (the Neural Engine runs a kernel of
        scaled entries several times slower); or the `exact` decomposition of an MLX affine weight (EXP-0006). With
        signed codes q' = q − 2^(bits − 1) and the I/G input groups g,
        W·x = Σ_g s_g·(q'_g·x_g) + Σ_g (b_g + 2^(bits − 1)·s_g)·Σ x_g: a grouped 1×1 conv whose per-output-channel
        scales are s, a sum over the groups, and a 1×1 conv of the group sums."""
        v = self.values[w]
        if v.dtype != "uint32":
            o, i = v.shape
            if v.weight not in self.scaled:
                return self.one("ne.conv1x1", [x, self.weight_as(w, (o, i, 1, 1))], {}, op)
            y = self.one("ne.conv1x1", [x, self.weight_as(w, (o, i, 1, 1), palette=views.ENTRIES)], {}, op)
            return self.one("ne.mul", [y, self.weight_as(w, (1, o, 1, 1), self.values[y].dtype,
                                                         palette=views.SCALES)], {}, op)
        bits, g = op.attrs["bits"], op.attrs["group_size"]
        o, words = v.shape
        n, s = words * 32 // bits // g, self.values[x].shape[3]
        codes = self.weight_as(w, (n * o, g, 1, 1), f"int{max(4, bits)}", exact="codes")
        bias = self.weight_as(w, (o, n, 1, 1), "fp32", exact="bias")
        groups = self.one("ne.grouped_conv1x1", [x, codes], {"groups": n}, op)                # (1, I/G · O, 1, S)
        main = self.one("ne.reduce_sum", [self.one("ne.reshape", [groups], {"shape": [1, n, o, s]}, op)],
                        {"axes": [1], "keep_dims": True}, op)
        sums = self.one("ne.reduce_sum", [self.one("ne.reshape", [x], {"shape": [1, n, g, s]}, op)],
                        {"axes": [2], "keep_dims": True}, op)                                 # (1, I/G, 1, S)
        return self.one("ne.add", [self.one("ne.reshape", [main], {"shape": [1, o, 1, s]}, op),
                                   self.one("ne.conv1x1", [sums, bias], {}, op)], {}, op)

    def sharded(self, x, w, op):
        """The head's projection as `shards` projections over row ranges of its weight (within any rows it already
        takes), concatenated over channels; P10 makes each one a function (09-partitioning.md, the LM head's shards).
        A palettized weight's shards hold whole tables; any other's, a scaled one's among them (a scale per row), are
        cut anywhere. What the function does to every logit alone after it (a softcap) is done in each shard. Returns
        the value they make and its lowered form."""
        v = self.values[w]
        rows, cols = v.shape
        if "perm" in v.const:
            raise ValueError(f"{op.id}: the logits' weight {w} is declared transposed; its rows cannot be sharded")
        step = self.tables.get(v.weight, 1)
        if self.shards > rows // step:
            raise ValueError(f"{op.id}: {self.shards} head shards for {rows} rows of logits"
                             + (f" in tables of {step}" if step > 1 else ""))
        base = v.const.get("rows", [0, rows])[0]
        bounds = [rows // step * i // self.shards * step for i in range(self.shards)] + [rows]
        parts = [self.project(x, self.weight_as(w, (hi - lo, cols), rows=[base + lo, base + hi]), op)
                 for lo, hi in zip(bounds, bounds[1:], strict=False)]
        self.did_shard, out = True, op.results[0]
        for step in self.tails[out]:
            parts = [self.pointwise(step, [o if self.scalar(o) else part for o in step.operands], BC1S)
                     for part in parts]
            self.done.add(step.id)
            out = step.results[0]
        return out, self.one("ne.concat", parts, {"axis": 1}, op)

    def projects(self, op, weights):
        """Whether project() takes each weight: dense, or affine with the op's 2-, 4- or 8-bit format."""
        return all(self.values[w].dtype != "uint32" or (op.attrs.get("bits") in (2, 4, 8) and "group_size" in op.attrs)
                   for w in weights)

    # -- layouts
    def get(self, vid, kind, form=None):
        """vid's BC1S value in `kind` (and `form`), bridged from its standard value when that is unambiguous: rows of
        rank 3, or a per-head value whose form is given. None otherwise."""
        if vid in self.bc:
            bc, k, f = self.bc[vid]
            return bc if k == kind and (form is None or f == form) else None
        v = self.values[vid]
        rank = {BC1S: 3, HEADS: 4}[kind]
        if v.const is not None or len(v.shape) != rank or (kind == HEADS and form is None):
            return None
        form = form or ROWS
        origin = ir.Op(f"{vid}.in", "", [], [], {}, {"params": [], "passes": []})
        moved = self.one("ne.transpose", [vid], {"perm": TO_BC[kind, form]}, origin, "std" if kind == BC1S else HEADS)
        out = self.one("ne.reshape", [moved], {"shape": list(bc_shape(v.shape, BC1S))}, origin) if kind == BC1S \
            else moved
        self.bc[vid] = (out, kind, form)
        return out

    def define(self, vid, bc, kind, form=ROWS):
        """vid, a standard value, is computed as bc (cast to vid's dtype where the ne ops' promotion gave another, as
        float32 RoPE tables do to bfloat16 rows: P4 sets the device's dtypes); a reader that needs vid itself gets a
        bridge back."""
        want = self.values[vid].dtype
        if self.values[bc].dtype != want:
            bc = self.one("soliton.cast", [bc], {"dtype": want},
                          ir.Op(f"{vid}.cast", "", [], [], {}, {"params": [], "passes": []}), kind)
        self.bc[vid] = (bc, kind, form)
        self.pending.add(vid)

    def back(self, vid):
        """Define the standard value vid from its BC1S value."""
        bc, kind, form = self.bc[vid]
        v = self.values[vid]
        if kind == BC1S:
            b, s, c = v.shape
            origin = ir.Op(f"{vid}.out", "", [], [], {}, {"params": [], "passes": []})
            bc = self.one("ne.reshape", [bc], {"shape": [b, c, s]}, origin, "std")
        self.ops.append(stamp(ir.Op(f"{vid}.std", "ne.transpose", [bc], [vid], {"perm": TO_STD[kind, form]},
                                    {"params": [], "passes": []}), PASS))
        self.pending.discard(vid)

    def standard(self, vids):
        for v in vids:
            if v in self.pending:
                self.back(v)

    # -- the rules
    def lower(self, op):
        k, ops, values = op.kind, op.operands, self.values
        if k == "soliton.linear" and len(ops) == 2 and values[ops[1]].weight is not None and \
                self.projects(op, ops[1:]):
            x = self.get(ops[0], BC1S)
            if x is None:
                return False
            out, y = self.sharded(x, ops[1], op) if op.results[0] in self.tails else \
                (op.results[0], self.project(x, ops[1], op))
            self.define(out, y, BC1S)
            return True
        if k == "soliton.glu_mlp" and all(values[w].weight is not None for w in ops[1:]) and self.projects(op, ops[1:]):
            x = self.get(ops[0], BC1S)
            if x is None:
                return False
            gate, up, down = ops[1:]
            act = activations.silu(*self.emitter(op, BC1S), self.project(x, gate, op))
            product = self.one("ne.mul", [act, self.project(x, up, op)], {}, op)
            self.define(op.results[0], self.project(product, down, op), BC1S)
            return True
        if k == "soliton.gelu_approx":
            kind = BC1S if len(values[ops[0]].shape) == 3 else HEADS
            form = self.bc[ops[0]][2] if ops[0] in self.bc else None
            x = self.get(ops[0], kind, form)
            if x is None:
                return False
            y = activations.gelu_approx(*self.emitter(op, kind), x, op.attrs["scale"], op.attrs["cubic"])
            self.define(op.results[0], y, kind, form or ROWS)
            return True
        if k in ("soliton.rms_norm", "soliton.l2_norm"):
            rank = len(values[ops[0]].shape)
            kind = BC1S if rank == 3 else HEADS
            form = self.bc[ops[0]][2] if ops[0] in self.bc else None
            x = self.get(ops[0], kind, form)
            if x is None:
                return False
            axis = 1 if kind == BC1S else 2
            y = self.norm(x, axis, op.attrs["eps"], op, mean=k == "soliton.rms_norm", layout=kind)
            if k == "soliton.rms_norm" and len(ops) == 2:
                d = values[ops[1]].shape[0]
                y = self.one("ne.mul", [y, self.weight_as(ops[1], (1, d, 1, 1) if kind == BC1S else (1, 1, d, 1))],
                             {}, op, kind)
            if k == "soliton.l2_norm" and op.attrs.get("scale", 1.0) != 1.0:
                y = self.one("ne.mul", [y, self.const(op.attrs["scale"], op)], {}, op, kind)
            self.define(op.results[0], y, kind, form or ROWS)
            return True
        if k == "soliton.gated_rms_norm":
            form = next((self.bc[o][2] for o in ops[:2] if o in self.bc and self.bc[o][1] == HEADS), None)
            y, z = (self.get(o, HEADS, form) for o in ops[:2])
            if y is None or z is None:
                return False
            d = values[ops[2]].shape[0]
            normed = self.one("ne.mul", [self.norm(y, 2, op.attrs["eps"], op, mean=True, layout=HEADS),
                                         self.weight_as(ops[2], (1, 1, d, 1))], {}, op, HEADS)
            gate = activations.silu(*self.emitter(op, HEADS), z)
            self.define(op.results[0], self.one("ne.mul", [normed, gate], {}, op, HEADS), HEADS, form)
            return True
        if k == "soliton.rotate":
            x = self.get(ops[0], HEADS, HEADS_FIRST)
            if x is None:
                return False
            self.define(op.results[0], self.rotate(x, ops[1], ops[2], op.attrs["dims"], op), HEADS, HEADS_FIRST)
            return True
        if k in BINARY or k in UNARY:
            return self.elementwise(op)
        if k == "mlx.Reshape":
            return self.reshape(op)
        if k == "mlx.Transpose" and ops[0] in self.bc and self.bc[ops[0]][1] == HEADS and \
                list(op.attrs["axes"]) == [0, 2, 1, 3]:
            bc, _, form = self.bc[ops[0]]
            self.define(op.results[0], bc, HEADS, HEADS_FIRST if form == ROWS else ROWS)
            return True
        if k == "mlx.Concatenate" and op.attrs["axis"] in (-1, len(values[ops[0]].shape) - 1):
            return self.concat(op)
        if k == "soliton.mean_rows":
            x = self.get(ops[0], BC1S)
            if x is None:
                return False
            b, c, _, s = self.values[x].shape
            n = op.attrs["rows"]
            grouped = self.one("ne.reshape", [x], {"shape": [b, c, s // n, n]}, op)
            mean = self.one("ne.reduce_mean", [grouped], {"axes": [3], "keep_dims": True}, op)
            self.define(op.results[0], self.one("ne.reshape", [mean], {"shape": [b, c, 1, s // n]}, op), BC1S)
            return True
        if k == "mlx.Split" and op.attrs["axis"] in (-1, len(values[ops[0]].shape) - 1):
            rank = len(values[ops[0]].shape)
            kind = BC1S if rank == 3 else HEADS
            form = self.bc[ops[0]][2] if ops[0] in self.bc else None
            x = self.get(ops[0], kind, form)
            if x is None:
                return False
            form = self.bc[ops[0]][2]
            axis = 1 if kind == BC1S else 2
            bounds = [0, *op.attrs["indices"], values[ops[0]].shape[-1]]
            full = list(self.values[x].shape)
            for r, lo, hi in zip(op.results, bounds, bounds[1:], strict=False):
                begin, end = [0, 0, 0, 0], list(full)
                begin[axis], end[axis] = lo, hi
                self.define(r, self.one("ne.slice", [x], {"begin": begin, "end": end}, op, kind), kind, form)
            return True
        return False

    def concat(self, op):
        """A join on the last axis: of rows, their channels (the mtp drafter's two normed inputs), or of per-head
        values, a head's dimension. Other joins keep their standard values."""
        rows = all(len(self.values[o].shape) == 3 for o in op.operands)
        known = next((self.bc[o] for o in op.operands if o in self.bc), None)
        kind, form = (BC1S, None) if rows else (HEADS, known[2]) if known is not None and known[1] == HEADS else \
            (None, None)
        parts = [self.get(o, kind, form) for o in op.operands] if kind is not None else [None]
        if any(p is None for p in parts):
            return False
        self.define(op.results[0], self.one("ne.concat", parts, {"axis": 1 if rows else 2}, op, kind), kind,
                    form or ROWS)
        return True

    def norm(self, x, axis, eps, op, mean, layout):
        """M0's fp16-safe norm (EXP-0017 `sblib.norm`): RMSNorm (`mean`) or the L2 norm along `axis` are both
        A·x / √(Σx² + E) (A = √n and E = n·ε for RMSNorm, A = 1 and E = ε for L2). It is computed on x/m with E as an
        extra element, m = max(max|K·x|, c) and c = K·√E ≥ 1e-2 (K a power of two), so every square and every
        constant stays a normal fp16 number: ε itself is subnormal in fp16, and squares of |x| > 256 overflow."""
        n = self.values[x].shape[axis]
        scale, extra = (math.sqrt(n), n * eps) if mean else (1.0, eps)
        if extra <= 0:
            raise ValueError(f"{op.id}: a norm without ε has no fp16-safe form (M0's form needs E = {extra} > 0)")
        k = 2.0 ** max(0, math.ceil(math.log2(math.sqrt(1e-4 / extra))))
        if k > MAX_PRESCALE:
            raise ValueError(f"{op.id}: ε = {eps} needs a prescale of {k:g}, which overflows fp16 for |x| > "
                             f"{65504 / k:g}")
        c = k * math.sqrt(extra)
        xk = self.one("ne.mul", [x, self.const(k, op)], {}, op, layout) if k > 1 else x
        magnitude = self.one("ne.maximum", [xk, self.one("ne.mul", [xk, self.const(-1.0, op)], {}, op, layout)], {},
                             op, layout)
        top = self.one("ne.reduce_max", [magnitude], {"axes": [axis], "keep_dims": True}, op, layout)
        inverse = self.one("ne.real_div", [self.const(1.0, op), self.one("ne.maximum", [top, self.const(c, op)], {},
                                                                         op, layout)], {}, op, layout)
        xs = self.one("ne.mul", [xk, inverse], {}, op, layout)
        ci = self.one("ne.mul", [inverse, self.const(c, op)], {}, op, layout)
        total = self.one("ne.add", [self.one("ne.reduce_sum", [self.one("ne.mul", [xs, xs], {}, op, layout)],
                                             {"axes": [axis], "keep_dims": True}, op, layout),
                                    self.one("ne.mul", [ci, ci], {}, op, layout)], {}, op, layout)
        y = self.one("ne.mul", [xs, self.one("ne.rsqrt", [total], {}, op, layout)], {}, op, layout)
        return self.one("ne.mul", [y, self.const(scale, op)], {}, op, layout) if scale != 1.0 else y

    def rotate(self, x, cos, sin, dims, op):
        """M0's rotate-half RoPE on axis 2 of (B, H, D, S), with the host's (1, 1, dims, S) tables."""
        b, h, d, s = self.values[x].shape
        half = dims // 2

        def part(lo, hi):
            return self.one("ne.slice", [x], {"begin": [0, 0, lo, 0], "end": [b, h, hi, s]}, op, HEADS)
        x1, x2 = part(0, half), part(half, dims)
        minus = self.one("ne.mul", [x2, self.const(-1.0, op)], {}, op, HEADS)
        turned = self.one("ne.concat", [minus, x1], {"axis": 2}, op, HEADS)
        head = x if dims == d else self.one("ne.concat", [x1, x2], {"axis": 2}, op, HEADS)
        out = self.one("ne.add", [self.one("ne.mul", [head, cos], {}, op, HEADS),
                                  self.one("ne.mul", [turned, sin], {}, op, HEADS)], {}, op, HEADS)
        return out if dims == d else self.one("ne.concat", [out, part(dims, d)], {"axis": 2}, op, HEADS)

    def scalar(self, vid):
        v = self.values[vid]
        return v.const is not None and not v.shape

    def pointwise(self, op, operands, kind):
        target = BINARY.get(op.kind) or UNARY[op.kind]
        if target == "negated":
            return self.one("ne.mul", [operands[0], self.const(-1.0, op)], {}, op, kind)
        return activations.sigmoid(*self.emitter(op, kind), operands[0]) if target == "composed" else \
            self.one(target, operands, {}, op, kind)

    def elementwise(self, op):
        """An elementwise op over values of one rank, kind and form (scalar constants aside), broadcasting as their
        standard forms do; a standard operand joins in the others' layout, a weight of one axis on their features."""
        values, out_shape = self.values, tuple(self.values[op.results[0]].shape)
        known = [self.bc[o] for o in op.operands if o in self.bc]
        if not known or len({(k, f) for _, k, f in known}) != 1:
            return False
        _, kind, form = known[0]
        operands = []
        for o in op.operands:
            v = values[o]
            if self.scalar(o):
                operands.append(o)
                continue
            if v.weight is not None and len(v.shape) == 1:
                d = v.shape[0]
                operands.append(self.weight_as(o, (1, d, 1, 1) if kind == BC1S else (1, 1, d, 1)))
                continue
            if len(v.shape) != len(out_shape):
                return False
            bc = self.get(o, kind, form)
            if bc is None:
                return False
            operands.append(bc)
        self.define(op.results[0], self.pointwise(op, operands, kind), kind, form)
        return True

    def reshape(self, op):
        src, dst = tuple(self.values[op.operands[0]].shape), tuple(self.values[op.results[0]].shape)
        if len(src) == 3 and len(dst) == 4 and src[:2] == dst[:2] and src[2] == dst[2] * dst[3]:
            x = self.get(op.operands[0], BC1S)
            if x is None:
                return False
            self.define(op.results[0], self.one("ne.reshape", [x], {"shape": list(bc_shape(dst, HEADS))}, op, HEADS),
                        HEADS, ROWS)
            return True
        if len(src) == 4 and len(dst) == 3 and src[:2] == dst[:2] and dst[2] == src[2] * src[3]:
            x = self.get(op.operands[0], HEADS, ROWS)
            if x is None:
                return False
            self.define(op.results[0], self.one("ne.reshape", [x], {"shape": list(bc_shape(dst, BC1S))}, op), BC1S)
            return True
        return False

    def run(self):
        f, args = self.f, []
        for p in f.args:
            v = self.values[p.value]
            if p.role in ROW_PORTS and len(v.shape) == 3:
                bc = self.new(bc_shape(v.shape, BC1S), v.dtype, BC1S, p.value)
                args.append(ir.Port(bc, p.role, p.state))
                self.define(p.value, bc, BC1S)
            elif p.role in HEAD_PORTS and len(v.shape) == 4:
                bc = self.new(bc_shape(v.shape, HEADS), v.dtype, HEADS, p.value)
                args.append(ir.Port(bc, p.role, p.state))
                self.define(p.value, bc, HEADS)
            else:
                args.append(p)
        for op in f.ops:
            if op.id not in self.done and not self.lower(op):
                self.standard(op.operands)
                self.ops.append(op)
        results = []
        for p in f.results:
            if p.role in ROW_RESULTS and p.value in self.bc and self.bc[p.value][1] == BC1S:
                results.append(ir.Port(self.bc[p.value][0], p.role, p.state))
            else:
                self.standard([p.value])
                results.append(p)
        if self.shards > 1 and self.logits and not self.did_shard:
            made = {r: op.kind for op in f.ops for r in op.results}
            sources = ", ".join(sorted({made.get(v, "an argument") for v in self.logits}))
            raise ValueError(f"{f.name}: {self.shards} head shards were asked for, but no projection P6 lowers makes "
                             f"the logits (they come from {sources}); ask for one shard")
        lowered = ir.Function(f.name, f.entry, args, results, f.states, list(self.values.values()), self.ops,
                              f.regions)
        return substitute(lowered, lowered.ops, {})


def run(module, head_shards=1):
    """P6 over every function of the module but the composites' reference functions; the projection that makes the
    logits in `head_shards` row shards."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    tables = {w.id: lut[1] for w in module.weights if (lut := views.lut_encoding(w.target_encoding))}
    scaled = {w.id for w in module.weights if views.lut_scaled(w.target_encoding)}
    out = consistent(module, [f if f.name in references else Lowering(f, head_shards, tables, scaled).run()
                              for f in module.functions])
    out.stage = "lowered"
    return out
