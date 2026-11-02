"""P3 `hoist_host` (05-ir-and-passes.md): the position- and length-dependent work moves into host ops, so that what
remains for the Neural Engine is float math on host-built inputs (06-state.md; integers and booleans are host-side,
EXP-0003). The host ops stay in the function, where the partition pass (P10) assigns them to the host's step
program, so the interpreter checks this pass on the function's own inputs.

| Before (after P2) | After |
|---|---|
| `soliton.rope(x, offset)` | positions offset + 0 … S − 1 → `host.rope_tables` → `soliton.rotate(x, cos, sin)` |
| `soliton.causal_conv1d(x, window, w, lengths)` | the conv with `host.conv_select(lengths)` over [window ; x] |
| `Select(rows < lengths, x, 0)` (mlx-lm's padded rows) | `x · host.row_mask(lengths)` |

The tables are float32, as RoPE computes its angles (P4 chooses the device's precision), and a function's q and k
share them. The row
mask's pattern is checked by running its index arithmetic for lengths around the chunk's ends, as P2's conv window
is. The composite's own mask stays: P8b lowers the recurrence with the row mask. The check is exact."""
from soliton import interp, ir

from .rewrite import Graph, consistent, stamp, subgraph, substitute

PASS = "P3"


class Hoister:
    def __init__(self, f):
        self.g, self.ops, self.values = Graph(f), [], list(f.values)
        self.tables, self.positions, self.selects, self.row_masks = {}, {}, {}, {}

    def value(self, vid, shape, dtype):
        self.values.append(ir.Value(vid, tuple(shape), dtype))
        return vid

    def emit(self, op_id, kind, operands, results, attrs, origin):
        op = stamp(ir.Op(op_id, kind, list(operands), list(results), attrs,
                         {"params": [], "passes": [], **({"source": origin} if origin else {})}), PASS)
        self.ops.append(op)
        return op

    def positions_of(self, offset, S, origin):
        """offset + 0 … S − 1 (int32), on the host."""
        if (offset, S) not in self.positions:
            base = f"{offset}:positions{S}"
            steps = self.value(f"{base}.steps", (S,), "int32")
            self.emit(f"{base}.arange", "mlx.Arange", [], [steps], {"start": 0.0, "stop": float(S), "step": 1.0,
                                                                     "dtype": "int32"}, origin)
            out = self.value(base, (S,), "int32")
            self.emit(f"{base}.add", "mlx.Add", [offset, steps], [out], {}, origin)
            self.positions[offset, S] = out
        return self.positions[offset, S]

    def rope(self, op):
        x, offset = op.operands
        v = self.g.values[x]
        if op.attrs.get("traditional") or self.g.values[offset].shape not in ((), (1,)):
            return op
        S, dims = v.shape[-2], op.attrs["dims"]
        attrs = {"dims": dims, "base": op.attrs["base"], "scale": op.attrs.get("scale", 1.0), "dtype": "fp32"}
        key = (offset, S, *attrs.values())
        if key not in self.tables:
            positions = self.positions_of(offset, S, op.id)
            base = f"{op.id}:rope"
            cos, sin = (self.value(f"{base}.{t}", (1, 1, dims, S), "fp32") for t in ("cos", "sin"))
            self.emit(f"{base}.tables", "host.rope_tables", [positions], [cos, sin], attrs, op.id)
            self.tables[key] = (cos, sin)
        cos, sin = self.tables[key]
        return stamp(ir.Op(op.id, "soliton.rotate", [x, cos, sin], op.results,
                           {"dims": dims, "traditional": False, "base": attrs["base"], "scale": attrs["scale"]},
                           op.provenance), PASS)

    def conv(self, op):
        x, window, w, lengths = op.operands
        if self.g.values[lengths].dtype not in ("int32", "int16", "int8", "uint8", "uint32"):
            return op
        S, k, dtype = self.g.values[x].shape[1], self.g.values[window].shape[1], self.g.values[x].dtype
        if (lengths, S, k) not in self.selects:
            out = self.value(f"{op.id}:select", (1, 1, k + S, k), dtype)
            self.emit(f"{op.id}:select.op", "host.conv_select", [lengths], [out],
                      {"window": k, "chunk": S, "dtype": dtype}, op.id)
            self.selects[lengths, S, k] = out
        return stamp(ir.Op(op.id, op.kind, [x, window, w, self.selects[lengths, S, k]], op.results, op.attrs,
                           op.provenance), PASS)

    def row_masked(self, op):
        """`Select(rows < lengths, x, 0)` → x · row mask, when the condition is that row mask."""
        cond, x, zero = op.operands
        lengths = next((p.value for p in self.g.f.args if p.role == "lengths"), None)
        shape = self.g.values[cond].shape
        if lengths is None or self.g.scalar(zero) != 0.0 or len(shape) != 3 or shape[0] != 1 or shape[2] != 1 or \
                not _is_row_mask(self.g, cond, lengths, shape[1]):
            return op
        S, dtype = shape[1], self.g.values[x].dtype
        if (lengths, S, dtype) not in self.row_masks:
            mask = self.value(f"{op.id}:row_mask", (1, 1, 1, S), dtype)
            self.emit(f"{op.id}:row_mask.op", "host.row_mask", [lengths], [mask], {"chunk": S, "dtype": dtype},
                      op.id)
            rows = self.value(f"{op.id}:row_mask.rows", (1, S, 1), dtype)
            self.emit(f"{op.id}:row_mask.reshape", "mlx.Reshape", [mask], [rows], {"shape": [1, S, 1]}, op.id)
            self.row_masks[lengths, S, dtype] = rows
        return stamp(ir.Op(op.id, "mlx.Multiply", [x, self.row_masks[lengths, S, dtype]], op.results, {},
                           op.provenance), PASS)

    def run(self):
        for op in self.g.f.ops:
            if op.kind == "soliton.rope":
                op = self.rope(op)
            elif op.kind == "soliton.causal_conv1d" and len(op.operands) == 4:
                op = self.conv(op)
            elif op.kind == "mlx.Select":
                op = self.row_masked(op)
            self.ops.append(op)
        f = self.g.f
        return substitute(ir.Function(f.name, f.entry, f.args, f.results, f.states, self.values, f.ops, f.regions),
                          self.ops, {})


def _is_row_mask(g, cond, lengths, rows):
    """Whether cond (1, rows, 1) holds row < n for every real length n: run its subgraph for lengths around the
    chunk's ends and below them; anything that fails to run declines."""
    f = subgraph(g, cond, [lengths])
    if f is None or g.values[lengths].shape != (1,):
        return False
    module = ir.Module("traced", {}, [f])
    for n in sorted({-1, 0, 1, rows // 2, rows - 1, rows, rows + 2}):
        try:
            got = interp.run(module, f.name, {lengths: interp.cast([n], "int32")})[cond]
        except (interp.InterpError, ValueError, IndexError, KeyError):
            return False
        if got.shape != (1, rows, 1) or not (got[0, :, 0] == (interp.cast(list(range(rows)), "int32") < n)).all():
            return False
    return True


def run(module):
    """P3 over every function of the module but the composites' reference functions."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    return consistent(module, [f if f.name in references else Hoister(f).run() for f in module.functions])
