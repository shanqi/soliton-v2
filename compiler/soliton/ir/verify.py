"""Invariants of a module (05-ir-and-passes.md, "Verifier invariants"): verify() returns the problems as messages,
check() raises on any. Every op's results must agree with its type rule (typerules.py), and a composite's signature
with its reference function's. The Neural Engine rules apply to ops in `ne` regions, once partitioning has assigned
them."""
import numpy as np

from .module import DEVICES, DTYPES, ENTRIES, NAMESPACES, STAGES, STATE_KINDS
from .typerules import TypeRuleError, infer, matches

NE_DTYPES = frozenset({"fp16", "int8", "int16"})
NE_MAX_RANK = 5
RUNTIME_INDEXED_WRITES = frozenset({"mlx.DynamicSliceUpdate", "mlx.Scatter", "mlx.ScatterAxis"})
SMALL_CONSTANT = 64          # up to this many elements a constant acts like a folded scalar, such as a norm's eps
FP16_MIN_NORMAL = 2.0 ** -14


class VerifyError(ValueError):
    def __init__(self, problems):
        super().__init__("\n".join(problems))
        self.problems = problems


def _static(shape):
    return all((isinstance(d, int) and d >= 1) or (isinstance(d, str) and d[:1].isupper()) for d in shape)


def _duplicates(names):
    seen, dup = set(), []
    for n in names:
        if n in seen and n not in dup:
            dup.append(n)
        seen.add(n)
    return dup


def _unsafe_constant(v):
    """Why an inline constant is unsafe on the Neural Engine, or None: non-finite values, or, in a small constant,
    nonzero values below fp16's smallest normal, which the Neural Engine flushes to zero or computes wrongly."""
    data = np.asarray(v.const["inline"], dtype=np.float64)
    if not np.isfinite(data).all():
        return "holds non-finite values"
    mag = np.abs(data)
    if data.size <= SMALL_CONSTANT and ((mag > 0) & (mag < FP16_MIN_NORMAL)).any():
        return "holds values below fp16's smallest normal (2^-14)"
    return None


def _regions(f, values, problems):
    where = f"function {f.name}"
    op_ids = {op.id for op in f.ops}
    owner = {}
    for r in f.regions:
        if r.device not in DEVICES:
            problems.append(f"{where}: region on unknown device {r.device!r}")
        if r.device != "ne" and not r.declaration:
            problems.append(f"{where}: {r.device} region without the declaration that placed it")
        for op_id in r.ops:
            if op_id not in op_ids:
                problems.append(f"{where}: region lists unknown op {op_id}")
            elif op_id in owner:
                problems.append(f"{where}: op {op_id} is in more than one region")
            owner[op_id] = r.device
    for op in f.ops:
        if op.id not in owner:
            problems.append(f"{where}: op {op.id} is in no region")
        elif owner[op.id] == "ne":
            if op.kind in RUNTIME_INDEXED_WRITES:
                problems.append(f"{where}: op {op.id} ({op.kind}) writes at a run-time index on the Neural Engine")
            for vid in (*op.operands, *op.results):
                v = values.get(vid)
                if v is None:
                    continue
                if v.const is not None:
                    if "inline" in v.const and v.dtype in ("fp16", "bf16", "fp32") and (why := _unsafe_constant(v)):
                        problems.append(f"{where}: constant {vid} read by op {op.id} on the Neural Engine {why}")
                    continue
                if v.dtype not in NE_DTYPES:
                    problems.append(f"{where}: value {vid} of op {op.id} is {v.dtype} on the Neural Engine "
                                    f"(only {', '.join(sorted(NE_DTYPES))})")
                if len(v.shape) > NE_MAX_RANK:
                    problems.append(f"{where}: value {vid} of op {op.id} has rank {len(v.shape)} on the Neural Engine "
                                    f"(at most {NE_MAX_RANK})")


def _types(op, values, functions, where, problems):
    """The op's declared results against its type rule, and a composite's operands and results against its reference
    function's arguments and results. Ops with undeclared values are reported elsewhere."""
    if any(v not in values for v in (*op.operands, *op.results)):
        return
    what = f"{where}: op {op.id} ({op.kind})"
    try:
        inferred = infer(op.kind, [values[v] for v in op.operands], op.attrs)
    except TypeRuleError as e:
        problems.append(f"{what}: {e}")
        return
    except KeyError as e:
        problems.append(f"{what} lacks attr {e}")
        return
    if len(inferred) != len(op.results):
        problems.append(f"{what} gives {len(inferred)} results, declares {len(op.results)}")
    for vid, (shape, dtype) in zip(op.results, inferred, strict=False):
        v = values[vid]
        if not matches(v.shape, shape) or v.dtype != dtype:
            problems.append(f"{what} gives {vid} as {dtype} {list(shape)}, declared {v.dtype} {list(v.shape)}")
    ref = functions.get((op.composite or {}).get("reference"))
    if ref is not None:
        rv = ref.value_map()
        for side, ours, theirs in (("operands", op.operands, ref.args), ("results", op.results, ref.results)):
            mine = [(tuple(values[v].shape), values[v].dtype) for v in ours]
            refs = [(tuple(rv[p.value].shape), rv[p.value].dtype) if p.value in rv else None for p in theirs]
            if mine != refs:
                problems.append(f"{what}: its {side} {mine} differ from reference function {ref.name}'s {refs}")


def _function(f, module_weights, module_states, functions, problems):
    where = f"function {f.name}"
    if f.entry not in ENTRIES:
        problems.append(f"{where}: unknown entry kind {f.entry!r}")
    for kind, dup in (("value", _duplicates(v.id for v in f.values)), ("op", _duplicates(op.id for op in f.ops))):
        problems.extend(f"{where}: {kind} {d} is declared twice" for d in dup)
    values = f.value_map()
    for v in f.values:
        if v.dtype not in DTYPES:
            problems.append(f"{where}: value {v.id} has unknown dtype {v.dtype!r}")
        if not _static(v.shape):
            problems.append(f"{where}: value {v.id} has a shape that is not static: {list(v.shape)}")
        if v.weight is not None and v.weight not in module_weights:
            problems.append(f"{where}: constant {v.id} is bound to unknown weight {v.weight}")
    defined = {v.id for v in f.values if v.const is not None}
    for p in f.args:
        if p.value not in values:
            problems.append(f"{where}: argument {p.value} is not a declared value")
        elif p.value in defined:
            problems.append(f"{where}: argument {p.value} is also a constant")
        defined.add(p.value)
    for op in f.ops:
        if op.namespace not in NAMESPACES or "." not in op.kind:
            problems.append(f"{where}: op {op.id} has kind {op.kind!r} outside the mlx, soliton, ne and host "
                            "namespaces")
        for vid in op.operands:
            if vid not in values:
                problems.append(f"{where}: op {op.id} reads undeclared value {vid}")
            elif vid not in defined:
                problems.append(f"{where}: op {op.id} reads {vid} before it is defined")
        for vid in op.results:
            if vid not in values:
                problems.append(f"{where}: op {op.id} defines undeclared value {vid}")
            elif vid in defined:
                problems.append(f"{where}: op {op.id} defines {vid}, which is already defined")
            defined.add(vid)
        if op.composite is not None:
            ref = functions.get(op.composite.get("reference"))
            if ref is None or ref.entry != "reference":
                problems.append(f"{where}: composite op {op.id} names no reference function "
                                f"({op.composite.get('reference')!r})")
        _types(op, values, functions, where, problems)
    for p in f.results:
        if p.value not in defined:
            problems.append(f"{where}: result {p.value} is never defined")
    problems.extend(f"{where}: uses undeclared state {s}" for s in f.states if s not in module_states)
    for p in (port for port in (*f.args, *f.results) if port.state is not None):
        decl = module_states.get(p.state)
        if p.state not in f.states:
            problems.append(f"{where}: port {p.value} carries state {p.state}, which the function does not list")
        elif decl is not None and p.value in values and tuple(values[p.value].shape) != tuple(decl.shape):
            problems.append(f"{where}: port {p.value} has shape {list(values[p.value].shape)}, state {p.state} "
                            f"{list(decl.shape)}")
    if f.regions is not None:
        _regions(f, values, problems)


def verify(module):
    """The module's problems, as messages that name the function, op or value concerned; empty when it is sound."""
    problems = []
    if module.stage not in STAGES:
        problems.append(f"unknown stage {module.stage!r}")
    for kind, names in (("function", [f.name for f in module.functions]), ("weight", [w.id for w in module.weights]),
                        ("state", [s.name for s in module.states]), ("template", [t.name for t in module.templates])):
        problems.extend(f"{kind} {d} is declared twice" for d in _duplicates(names))
    for s in module.states:
        if s.kind not in STATE_KINDS or s.dtype not in DTYPES or not _static(s.shape):
            problems.append(f"state {s.name}: kind {s.kind!r}, dtype {s.dtype!r} and shape {list(s.shape)} must be "
                            "a known kind and dtype and a static shape")
    weights = {w.id for w in module.weights}
    states = {s.name: s for s in module.states}
    functions = {f.name: f for f in module.functions}
    for f in module.functions:
        _function(f, weights, states, functions, problems)
    for t in module.templates:
        if t.function not in functions:
            problems.append(f"template {t.name}: unknown function {t.function}")
        slots = set(t.weight_slots)
        for inst in t.instances:
            if set(inst.bindings) != slots:
                problems.append(f"template {t.name}: instance {inst.name} binds {sorted(inst.bindings)} "
                                f"instead of the slots {sorted(slots)}")
            problems.extend(f"template {t.name}: instance {inst.name} binds slot {slot} to unknown weight {w}"
                            for slot, w in inst.bindings.items() if w not in weights)
    return problems


def check(module):
    problems = verify(module)
    if problems:
        raise VerifyError(problems)
    return module
