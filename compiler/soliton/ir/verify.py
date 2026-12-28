"""Invariants of a module (05-ir-and-passes.md, "Verifier invariants"): verify() returns the problems as messages,
check() raises on any. Every op's results must agree with its type rule (typerules.py), and a composite's signature
with its reference function's. The Neural Engine rules apply to ops in `ne` regions, once partitioning has assigned
them, and to the ports of a function that runs there whole; the state rules of EXP-0012 apply to lowered functions.
The limit on states per function and the last-axis warning need the device profile and run in P12."""
import numpy as np

from .module import DEVICES, DTYPES, ENTRIES, NAMESPACES, STAGES, STATE_KINDS
from .typerules import TypeRuleError, infer, matches
from .views import SCALED, SCALES, lut_encoding, lut_scaled

NE_VALUES = frozenset({"fp16"})
NE_MAX_RANK = 5
COMPRESSED = frozenset({"int4", "uint2", "uint4", "int8", "uint8"})     # the storage dtypes of compressed constants
CONSTANT_CONSUMERS = {"ne.conv1x1": (1,), "ne.grouped_conv1x1": (1,)}   # ops that read them, at these operands
FLOATS = frozenset({"fp16", "bf16", "fp32"})
RUNTIME_INDEXED_WRITES = frozenset({"mlx.DynamicSliceUpdate", "mlx.Scatter", "mlx.ScatterAxis"})
# P12's transpose census (05-ir-and-passes.md): after P6 a region holds no transpose but these, each by its operand's
# layout and its permutation, made by the pass named, with the reason it stays; a transpose of a transpose's result,
# through reshapes or not, is a pair the layout pass should have cancelled, never one of them
TRANSPOSES = {("bc1s_heads", (0, 2, 1, 3)): ("P7", "grouped-query attention moves its heads between axes"),
              ("taps", (0, 3, 2, 1)): ("P8b", "prefill's conv window, viewed as its taps")}
STATE_RULES = {"kv": ("bucketed", "positional"), "conv": ("fixed", "overwrite"), "recurrent": ("fixed", "overwrite")}
SMALL_CONSTANT = 64          # up to this many elements a constant acts like a folded scalar, such as a norm's eps
FP16_MIN_NORMAL = 2.0 ** -14
FP16_MAX = 65504.0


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


def unsafe_constant(v):
    """Why an inline constant is unsafe on the Neural Engine, or None: non-finite values, values beyond fp16's range,
    or, in a small constant, nonzero values below fp16's smallest normal, which the Neural Engine flushes to zero or
    computes wrongly."""
    try:
        data = np.asarray(v.const["inline"], dtype=np.float64)
    except ValueError:
        return "holds ragged data"
    if not np.isfinite(data).all():
        return "holds non-finite values"
    mag = np.abs(data)
    if (mag > FP16_MAX).any():
        return f"holds values beyond fp16's range ({FP16_MAX:g})"
    if data.size <= SMALL_CONSTANT and ((mag > 0) & (mag < FP16_MIN_NORMAL)).any():
        return "holds values below fp16's smallest normal (2^-14)"
    return None


def _maker(vid, producer):
    """The op that makes value vid, seen through reshapes (views that move no data)."""
    op = producer.get(vid)
    while op is not None and op.kind == "ne.reshape":
        op = producer.get(op.operands[0])
    return op


def _exception(op, values, producer):
    """The reason a transpose stays inside a region (TRANSPOSES), or None."""
    source = values.get(op.operands[0]) if op.operands else None
    perm = op.attrs.get("perm")
    maker = _maker(op.operands[0], producer) if op.operands else None
    if source is None or not isinstance(perm, list) or getattr(maker, "kind", None) == op.kind:
        return None
    made_by, reason = TRANSPOSES.get((source.layout, tuple(perm)), (None, None))
    return reason if made_by in op.provenance.get("passes", []) else None


def transposes(module):
    """The transpose census: (function, op id, reason) for each transpose in an `ne` region, reason None for one that
    is no recorded exception."""
    out = []
    for f in module.functions:
        values, in_ne = f.value_map(), {i for r in f.regions or [] if r.device == "ne" for i in r.ops}
        producer = {r: op for op in f.ops for r in op.results}
        out.extend((f.name, op.id, _exception(op, values, producer)) for op in f.ops
                   if op.kind == "ne.transpose" and op.id in in_ne)
    return out


def _ne_op(op, values, where, problems, producer):
    """An op in an `ne` region: an `ne.*` op over fp16 values, whose integers are compressed-constant data read
    directly by a conv (no run-time op between a compressed constant and its consumer); a transpose only as a recorded
    exception (the census)."""
    what = f"{where}: op {op.id} ({op.kind})"
    if op.kind in RUNTIME_INDEXED_WRITES:
        problems.append(f"{where}: op {op.id} ({op.kind}) writes at a run-time index on the Neural Engine")
    elif op.namespace != "ne":
        problems.append(f"{what} is in an ne region, where only ne.* ops run")
    elif op.kind == "ne.transpose" and _exception(op, values, producer) is None:
        layout = getattr(values.get(op.operands[0]) if op.operands else None, "layout", None)
        problems.append(f"{what} transposes a {layout} value by {op.attrs.get('perm')} inside an ne region, which "
                        "the transpose census does not record as an exception")
    for position, vid in [*enumerate(op.operands), *((None, r) for r in op.results)]:
        v = values.get(vid)
        if v is None:
            continue
        if v.const is not None:
            if v.dtype in COMPRESSED:
                if position not in CONSTANT_CONSUMERS.get(op.kind, ()):
                    problems.append(f"{what} reads compressed constant {vid} ({v.dtype}): it must feed a conv's "
                                    "weight directly, with no run-time op between it and its consumer")
            elif v.dtype not in FLOATS:
                problems.append(f"{what}: constant {vid} is {v.dtype} on the Neural Engine (float data or compressed "
                                "weights only)")
            elif "inline" in v.const and (why := unsafe_constant(v)):
                problems.append(f"{where}: constant {vid} read by op {op.id} on the Neural Engine {why}")
            continue
        if v.dtype not in NE_VALUES:
            problems.append(f"{where}: value {vid} of op {op.id} is {v.dtype} on the Neural Engine (fp16 only; "
                            "integers appear only as compressed-constant data)")
        if len(v.shape) > NE_MAX_RANK:
            problems.append(f"{where}: value {vid} of op {op.id} has rank {len(v.shape)} on the Neural Engine "
                            f"(at most {NE_MAX_RANK})")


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
    producer = {r: op for op in f.ops for r in op.results}
    for op in f.ops:
        if op.id not in owner:
            problems.append(f"{where}: op {op.id} is in no region")
        elif owner[op.id] == "ne":
            _ne_op(op, values, where, problems, producer)
    if f.regions and all(r.device == "ne" for r in f.regions):    # its ports are the Neural Engine's too
        touched = {v for op in f.ops for v in (*op.operands, *op.results)}
        for kind, ports in (("argument", f.args), ("result", f.results)):
            for p in ports:
                v = values.get(p.value)
                if v is not None and p.value not in touched and (v.dtype not in NE_VALUES or
                                                                 len(v.shape) > NE_MAX_RANK):
                    problems.append(f"{where}: {kind} {p.role} ({p.value}) is {v.dtype} of rank {len(v.shape)} on "
                                    f"the Neural Engine (fp16 only, rank at most {NE_MAX_RANK})")


def _types(op, values, functions, where, problems):
    """The op's declared results against its type rule, and a composite's operands and results against its reference
    function's arguments and results. Ops with undeclared values are reported elsewhere."""
    if any(v not in values for v in (*op.operands, *op.results)):
        return
    what = f"{where}: op {op.id} ({op.kind})"
    if op.kind == "host.predict":                       # a call: its ports are its callee's (ADR-033)
        callee = functions.get(op.attrs.get("function"))
        if callee is None or callee.entry == "reference":
            problems.append(f"{what} calls no function {op.attrs.get('function')!r}")
            return
        cv = callee.value_map()
        for side, ours, theirs in (("operands", op.operands, callee.args), ("results", op.results, callee.results)):
            mine = [(tuple(values[v].shape), values[v].dtype) for v in ours]
            refs = [(tuple(cv[p.value].shape), cv[p.value].dtype) if p.value in cv else None for p in theirs]
            if mine != refs:
                problems.append(f"{what}: its {side} {mine} differ from {callee.name}'s ports {refs}")
        return
    try:
        inferred = infer(op.kind, [values[v] for v in op.operands], op.attrs)
    except TypeRuleError as e:
        problems.append(f"{what}: {e}")
        return
    except KeyError as e:
        problems.append(f"{what} lacks attr {e}")
        return
    except Exception as e:          # operands a rule cannot even read are a problem of the op, never a crash
        problems.append(f"{what}: its operands do not fit the op ({type(e).__name__}: {e})")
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


def _view_problem(v, ref):
    """Why constant v's declared shape and dtype are not what its views make of its weight's stored array, or None:
    `rows` within the stored rows (whole tables of a palettized weight), then the whole affine codes (uint32), an
    `exact` part, a palettized weight's indices (uint<bits>) or a scaled weight's codes (int8), each read whole with
    unit axes, or a dense array transposed by `perm` and given unit axes."""
    stored = list(ref.shape)
    fmt = ref.source_format
    lut = lut_encoding(ref.target_encoding)
    if "rows" in v.const:
        lo, hi = v.const["rows"]
        if not 0 <= lo < hi <= stored[0]:
            return f"takes rows [{lo}, {hi}) of {ref.id}, which has {stored[0]}"
        if lut and (lo % lut[1] or hi % lut[1]):
            return f"takes rows [{lo}, {hi}) of {ref.id}, whose tables ({ref.target_encoding}) span {lut[1]} rows each"
        stored[0] = hi - lo
    affine = fmt.get("kind") == "affine"
    coded = lut or ref.target_encoding == SCALED            # read whole as compressed data in the stored layout
    part = v.const.get("palette")
    if part and not lut_scaled(ref.target_encoding):
        return f"reads the {part} of {ref.id}, which is encoded {ref.target_encoding}"
    if part == SCALES:
        if v.dtype not in ("fp16", "bf16", "fp32"):
            return f"is declared {v.dtype}; {ref.id}'s scales are float"
        if [d for d in v.shape if d != 1] != [d for d in stored[:1] if d != 1]:
            return f"is declared {list(v.shape)}, which no unit axes make of {ref.id}'s {stored[0]} scales"
        return None
    if coded and "exact" in v.const:
        return f"is an exact {v.const['exact']} view of {ref.id}, which is encoded {ref.target_encoding}"
    if coded:
        dtype, what = (f"uint{lut[0]}", "indices") if lut else ("int8", "codes")
        if v.dtype != dtype:
            return f"is declared {v.dtype}; {ref.id} is encoded {ref.target_encoding}, whose constants are {dtype} " \
                   f"{what}"
        if "perm" in v.const:
            return f"declares a perm; {'palettized' if lut else 'scaled'} {ref.id} is read in its stored layout"
        decoded = [stored[0], stored[1] * 32 // fmt["bits"]] if affine else stored
        if not v.shape or v.shape[0] != decoded[0] or [d for d in decoded if d != 1] != [d for d in v.shape if d != 1]:
            return f"is declared {list(v.shape)}, which no unit axes make of {ref.id}'s {what} {decoded}"
        return None
    if v.dtype in ("uint2", "uint4") and ref.target_encoding in ("fp16", "exact"):
        return f"is {v.dtype}, which reads palettized indices, but {ref.id} is encoded {ref.target_encoding}"
    if v.dtype == "int8" and "exact" not in v.const and ref.target_encoding in ("fp16", "exact"):
        return f"is int8, which reads codes scaled per row, but {ref.id} is encoded {ref.target_encoding}"
    if "exact" in v.const:
        if not affine:
            return f"is an exact {v.const['exact']} view of {ref.id}, which is not an MLX affine weight"
        bits, g = fmt["bits"], fmt["group_size"]
        groups = stored[1] * 32 // bits // g
        if v.const["exact"] == "codes":
            want, dtype = (groups * stored[0], g, 1, 1), f"int{max(4, bits)}"
        else:
            want, dtype = (stored[0], groups, 1, 1), None
        if tuple(v.shape) != want or (dtype and v.dtype != dtype):
            return f"is declared {v.dtype} {list(v.shape)}; the exact {v.const['exact']} view of {ref.id} is " \
                   f"{dtype or 'float'} {list(want)}"
        return None
    if affine and v.dtype == "uint32":
        return None if list(v.shape) == stored else f"reads {ref.id}'s codes as {list(v.shape)}; they are {stored}"
    if affine:                                          # decoded to the dense matrix it stands for (P5's fp16 mode)
        stored = [stored[0], stored[1] * 32 // fmt["bits"]]
    if "perm" in v.const:
        if sorted(v.const["perm"]) != list(range(len(stored))):
            return f"declares perm {v.const['perm']} for {ref.id}'s {len(stored)} axes"
        stored = [stored[a] for a in v.const["perm"]]
    if [d for d in stored if d != 1] != [d for d in v.shape if d != 1]:
        return f"is declared {list(v.shape)}, which no unit axes make of {ref.id}'s {stored}"
    return None


def _calls(module, functions, problems):
    """A step program's calls name a function, and an instance exactly when the function is a template's; a step
    program holds host ops and calls alone, the vocabulary the runtime executes (09-partitioning.md)."""
    templates = {t.function: {i.name for i in t.instances} for t in module.templates}
    for f in module.functions:
        if any(op.kind == "host.predict" for op in f.ops):
            problems.extend(f"function {f.name}: op {op.id} ({op.kind}) is in a step program, which holds host ops "
                            "and calls alone" for op in f.ops if not op.kind.startswith("host."))
        for op in f.ops:
            if op.kind != "host.predict":
                continue
            callee, instance = op.attrs.get("function"), op.attrs.get("instance")
            if callee in templates and instance not in templates[callee]:
                problems.append(f"function {f.name}: op {op.id} calls template function {callee} for "
                                f"{'no instance' if instance is None else f'unknown instance {instance!r}'}")
            elif callee not in templates and instance is not None:
                problems.append(f"function {f.name}: op {op.id} calls {callee}, which no template has, for instance "
                                f"{instance!r}")


def _formats(op, values, weights, where, problems):
    """An op that reads MLX affine weights with its own bits and group size attrs must read them as they are stored."""
    if "bits" not in op.attrs and "group_size" not in op.attrs:
        return
    for vid in op.operands:
        v = values.get(vid)
        ref = weights.get(v.weight) if v is not None and v.weight is not None else None
        if ref is not None and ref.source_format.get("kind") == "affine" and any(
                op.attrs.get(k, ref.source_format[k]) != ref.source_format[k] for k in ("bits", "group_size")):
            problems.append(f"{where}: op {op.id} ({op.kind}) reads {ref.id} as {op.attrs.get('bits')}-bit, group "
                            f"{op.attrs.get('group_size')}; it is stored {ref.source_format['bits']}-bit, group "
                            f"{ref.source_format['group_size']}")


def _downstream(f, values, start=0):
    """Every value computed from `values` by ops number `start` onward (ops are in definition order)."""
    live = set(values)
    for op in f.ops[start:]:
        if live.intersection(op.operands):
            live.update(op.results)
    return live


def _state_flow(f, where, problems):
    """EXP-0012's rules for a state that a Neural Engine region writes (a Core ML state; a KV cache the host writes,
    as `readonly_io` does, is plain I/O): its next value also feeds a result that is not a state, and every read of
    its current value is an ancestor of the next value."""
    in_ne = {op_id for r in f.regions or [] if r.device == "ne" for op_id in r.ops}
    producer = {vid: op.id for op in f.ops for vid in op.results}
    current = {p.state: p.value for p in f.args if p.state is not None}
    following = {p.state: p.value for p in f.results if p.state is not None}
    outputs = {p.value for p in f.results if p.state is None}
    for state in sorted(current.keys() & following.keys()):
        old, new = current[state], following[state]
        if producer.get(new) not in in_ne:
            continue
        if not _downstream(f, [new]) & outputs:
            problems.append(f"{where}: the next value of state {state} ({new}) feeds no result besides its state "
                            "write")
        for i, op in enumerate(f.ops):
            if old in op.operands and new not in _downstream(f, op.results, i + 1):
                problems.append(f"{where}: op {op.id} reads state {state} but the next value does not depend on it")


def _function(f, module_weights, module_states, functions, stage, problems):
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
        elif v.weight is not None and (why := _view_problem(v, module_weights[v.weight])):
            problems.append(f"{where}: constant {v.id} {why}")
        if (v.const or {}).get("inline") is not None and all(isinstance(d, int) for d in v.shape):
            try:
                data_shape = np.shape(v.const["inline"])
            except ValueError:
                problems.append(f"{where}: constant {v.id} holds ragged data")
            else:
                if data_shape != tuple(v.shape):
                    problems.append(f"{where}: constant {v.id} holds data of shape {list(data_shape)}, declared "
                                    f"{list(v.shape)}")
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
        _formats(op, values, module_weights, where, problems)
    for p in f.results:
        if p.value not in defined:
            problems.append(f"{where}: result {p.value} is never defined")
    problems.extend(f"{where}: uses undeclared state {s}" for s in f.states if s not in module_states)
    problems.extend(f"{where}: writes state {p.state}, which component {module_states[p.state].owner} holds"
                    for p in f.results if getattr(module_states.get(p.state), "owner", None) is not None)
    for p in (port for port in (*f.args, *f.results) if port.state is not None):
        decl = module_states.get(p.state)
        if p.state not in f.states:
            problems.append(f"{where}: port {p.value} carries state {p.state}, which the function does not list")
        elif decl is not None and p.value in values and tuple(values[p.value].shape) != tuple(decl.shape):
            problems.append(f"{where}: port {p.value} has shape {list(values[p.value].shape)}, state {p.state} "
                            f"{list(decl.shape)}")
    if stage == "lowered":
        _state_flow(f, where, problems)
    if f.regions is not None:
        _regions(f, values, problems)


def _templates(module, functions, weights, problems):
    """A template function is written with its first instance's weights: each of its weight constants is a slot of
    that instance, and every instance binds each slot to a weight of the same shape, source format and target
    encoding (the function's constants are declared in it)."""
    for t in module.templates:
        where = f"template {t.name}"
        slots = set(t.weight_slots)
        for inst in t.instances:
            if set(inst.bindings) != slots:
                problems.append(f"{where}: instance {inst.name} binds {sorted(inst.bindings)} instead of the slots "
                                f"{sorted(slots)}")
            problems.extend(f"{where}: instance {inst.name} binds slot {slot} to unknown weight {w}"
                            for slot, w in inst.bindings.items() if w not in weights)
        f = functions.get(t.function)
        if f is None:
            problems.append(f"{where}: unknown function {t.function}")
            continue
        if not t.instances:
            continue
        first = t.instances[0]
        slot_of = {w: slot for slot, w in first.bindings.items()}
        constants = [v for v in f.values if v.weight is not None]
        problems.extend(f"{where}: constant {v.id} of {f.name} is bound to weight {v.weight}, which no slot of the "
                        f"first instance {first.name} binds" for v in constants if v.weight not in slot_of)
        unused = slots - {slot_of[v.weight] for v in constants if v.weight in slot_of}
        if unused:
            problems.append(f"{where}: slots {sorted(unused)} stand for no weight constant of {f.name}")
        for inst in t.instances[1:]:
            for slot in sorted(slots & set(inst.bindings) & set(first.bindings)):
                mine, ref = weights.get(inst.bindings[slot]), weights.get(first.bindings[slot])
                if mine is not None and ref is not None and (tuple(mine.shape), mine.source_format) != (
                        tuple(ref.shape), ref.source_format):
                    problems.append(f"{where}: instance {inst.name} binds slot {slot} to {mine.id} "
                                    f"{list(mine.shape)} {mine.source_format}; the slot holds {list(ref.shape)} "
                                    f"{ref.source_format}")
                elif mine is not None and ref is not None and mine.target_encoding != ref.target_encoding:
                    problems.append(f"{where}: instance {inst.name} binds slot {slot} to {mine.id}, encoded "
                                    f"{mine.target_encoding}; the slot is encoded {ref.target_encoding}")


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
        elif (s.capacity, s.update) != STATE_RULES[s.kind]:
            capacity, update = STATE_RULES[s.kind]
            problems.append(f"state {s.name}: a {s.kind} state is {capacity} with {update} updates, not {s.capacity} "
                            f"with {s.update}")
    weights = {w.id: w for w in module.weights}
    states = {s.name: s for s in module.states}
    functions = {f.name: f for f in module.functions}
    for f in module.functions:
        _function(f, weights, states, functions, module.stage, problems)
    _templates(module, functions, weights, problems)
    _calls(module, functions, problems)
    return problems


def check(module):
    problems = verify(module)
    if problems:
        raise VerifyError(problems)
    return module
