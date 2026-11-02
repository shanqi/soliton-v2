"""P4 `numerics`, the device's precision (05-ir-and-passes.md; ADR-032): after P10 the functions a step program calls
run on the Neural Engine, so they compute in fp16: every float value, state, port and constant they hold becomes fp16,
their casts between float dtypes go, and each is one `ne` region. In the programs, the host ops whose results a call
reads emit fp16, and every float state is fp16; each program is one `host` region. A device function that holds
anything but `ne.*` ops is refused, naming the ops.

Calibration's part of P4 (residual-range checks, scales that keep fast-decaying heads out of fp16's subnormal band,
ADR-026) is to come. The check is a budget: the interpreter rounding every value to its declared dtype, fp16 with
subnormals flushed as the Neural Engine flushes them, against the float32 module."""
from soliton import ir

from .rewrite import stamp, substitute

PASS = "P4"
FLOATS = frozenset({"fp32", "bf16", "fp16"})
CASTS = frozenset({"soliton.cast", "mlx.AsType"})


def _fp16(v):
    return v if v.dtype not in FLOATS or v.dtype == "fp16" else ir.Value(v.id, v.shape, "fp16", v.layout, v.role,
                                                                          v.const)


def device(f):
    """f in fp16, its float casts gone, as one `ne` region; ValueError for ops the Neural Engine cannot run."""
    values = {v.id: v for v in f.values}
    replaced, ops = {}, []
    for op in f.ops:
        if op.kind in CASTS and values[op.operands[0]].dtype in FLOATS and op.attrs.get("dtype") in FLOATS:
            replaced[op.results[0]] = op.operands[0]
        else:
            ops.append(op)
    left = sorted({op.kind for op in ops if not op.kind.startswith("ne.")})
    if left:
        raise ValueError(f"{f.name}: the Neural Engine runs only ne.* ops; {', '.join(left)} remain")
    g = substitute(ir.Function(f.name, f.entry, f.args, f.results, f.states, [_fp16(v) for v in f.values], ops), ops,
                   replaced)
    return ir.Function(g.name, g.entry, g.args, g.results, g.states, g.values, [stamp(op, PASS) for op in g.ops],
                       [ir.Region("ne", [op.id for op in g.ops])])


def program(f, callees):
    """A step program with fp16 host inputs and states, its call ports as its callees', as one `host` region."""
    values = f.value_map()
    feeds = {o for op in f.ops if op.kind == "host.predict" for o in op.operands}
    states = {p.value for p in (*f.args, *f.results) if p.state is not None}
    hidden = {p.value for p in (*f.args, *f.results) if p.role in ("hidden", "hidden_out")}
    to16 = set()
    ops = []
    for op in f.ops:
        if op.kind == "host.predict":
            callee = callees[op.attrs["function"]]
            cv = callee.value_map()
            to16.update(r for r, q in zip(op.results, callee.results, strict=True) if cv[q.value].dtype == "fp16")
            ops.append(op)
            continue
        if op.kind.startswith("host.") and set(op.results) & (feeds | states):    # it feeds a call, or is a state
            to16.update(r for r in op.results if values[r].dtype in FLOATS)
            if op.attrs.get("dtype") in FLOATS:
                op = ir.Op(op.id, op.kind, op.operands, op.results, {**op.attrs, "dtype": "fp16"}, op.provenance)
        ops.append(stamp(op, PASS))
    to16 |= {v for v in feeds | states | hidden if values[v].dtype in FLOATS}
    out = [_fp16(v) if v.id in to16 else v for v in f.values]
    return ir.Function(f.name, f.entry, f.args, f.results, f.states, out, ops,
                       [ir.Region("host", [op.id for op in ops], "the step program: host work and calls")])


def run(module):
    """P4's device precision over a partitioned module (P10): its called functions in fp16 on the Neural Engine, its
    programs on the host, every float state in fp16."""
    called = {op.attrs["function"] for f in module.functions for op in f.ops if op.kind == "host.predict"}
    if not called:
        raise ValueError("the device's precision follows the partition: run P10 first")
    callees = {f.name: device(f) for f in module.functions if f.name in called}
    functions = [callees.get(f.name) or (program(f, callees) if any(op.kind == "host.predict" for op in f.ops) else f)
                 for f in module.functions]
    states = [ir.StateDecl(s.name, s.kind, s.shape, "fp16" if s.dtype in FLOATS else s.dtype, s.capacity, s.update)
              for s in module.states]
    return ir.Module(module.stage, module.metadata, functions, module.weights, states, module.templates)
