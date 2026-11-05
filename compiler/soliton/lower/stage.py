"""Stage 3's IR half (02-workflow.md): each module of the workspace's traced/ through the passes into lowered/text/,
under the same file name (and a verify module's `states` variant beside it, when asked for). A module takes PIPELINE
in the fidelity mode, then P10 (a stack's segments and step program, the head's vocabulary shards and its program) and
the device's precision, and must then pass the verifier, whose Neural Engine rules apply to it; the entry points must
declare every state they share alike. The back end's half (P11's packages) is the caller's, as this package may not
import a back end. lowered/ is built aside and replaces the old one only when the whole stage succeeds."""
import pathlib
import shutil
from collections import Counter

from soliton import ir

from . import PIPELINE, layout, linear_attention, partition, precision
from . import weights as P5

COMPONENT = "text"


CASTS = frozenset({"soliton.cast", "mlx.AsType"})


def unlowered(module):
    """The ops the passes left that neither the Neural Engine nor the host runs, by kind: [(kind, count, examples)],
    each example an op id and the parameters it reads."""
    left = {}
    for f in module.functions:
        if f.entry == "reference":
            continue
        for op in f.ops:
            if not op.kind.startswith(("ne.", "host.")) and op.kind not in CASTS:
                params = ", ".join(op.provenance.get("params", [])) or "no parameters"
                left.setdefault(op.kind, []).append(f"{op.id} ({params})")
    return [(k, len(v), v[:2]) for k, v in sorted(left.items())]


def lower_module(module, mode, head_shards=1, periods=1, int8=(), variant=None):
    """One traced module lowered: the passes (P5 in `mode`, the weights the `int8` selectors choose int8-pc), the
    partition and the device's precision. `variant` "states" lowers a verify module so that it also returns each row's
    DeltaNet states (P8b's `positions`; ADR-042's S-3), recorded in its metadata's `lowering`. ValueError for a module
    traced on the CPU, a variant of another entry point, ops the passes leave that no device runs (named with the
    parameters they read), or a module that fails the verifier."""
    trace = module.metadata.get("trace", {})
    if trace.get("device") == "cpu":
        raise ValueError("traced on the CPU, where MLX decomposes its fused ops (RMSNorm, RoPE, attention) into "
                         "primitives the passes do not raise; trace on the GPU to lower")
    if variant not in (None, "states"):
        raise ValueError(f"no variant {variant!r}: a verify module's variant is `states`")
    if variant and trace.get("entry") != "verify":
        raise ValueError(f"the {variant} variant is a verify module's, not {trace.get('entry')}'s")
    for pid, run in PIPELINE:
        module = P5.run(module, mode, int8) if pid == "P5" else layout.run(module, head_shards=head_shards) \
            if run is layout.run else linear_attention.run(module, positions=variant == "states") \
            if run is linear_attention.run else run(module)
    if variant:
        module = ir.Module(module.stage, {**module.metadata, "lowering": {"variant": variant}}, module.functions,
                           module.weights, module.states, module.templates)
    left = unlowered(module)
    if left:
        raise ValueError("the passes left ops no device runs: " + "; ".join(
            f"{kind} × {n} (e.g. {', '.join(examples)})" for kind, n, examples in left))
    module = precision.run(partition.run(module, periods))
    problems = ir.verify(module)
    if problems:
        raise ValueError(f"the lowered module fails the verifier: {'; '.join(problems[:3])}"
                         + (f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""))
    return module


def summary(module):
    """What a lowered module holds: its program's calls and each called function's instances and ops."""
    program = next(f for f in module.functions if any(op.kind == "host.predict" for op in f.ops))
    calls = Counter(op.attrs["function"] for op in program.ops if op.kind == "host.predict")
    parts = [f"{name} × {n}, {len(module.function(name).ops)} ops" for name, n in calls.items()]
    return f"program {program.name}: {sum(calls.values())} calls ({'; '.join(parts)})"


def shared_states(modules):
    """ValueError unless the modules (by name) declare each state they share alike: entry points share its buffer, so
    its shape, dtype and scale must agree. A bucketed state has a buffer per KV capacity, its last axis (P7's layout),
    and a bucket migration copies it into the next bucket's (06-state.md): that axis is each module's capacity, and the
    rest agrees across capacities."""
    seen, problems = {}, []
    for name, module in modules.items():
        T = module.metadata.get("trace", {}).get("capacity")
        for s in module.states:
            shape = tuple(s.shape)
            if s.capacity == "bucketed" and T is not None:
                if shape[-1:] != (T,):
                    problems.append(f"state {s.name}: {name} declares {shape}, whose last axis is not its KV capacity "
                                    f"{T}")
                shape = (*shape[:-1], "T")
            mine = (shape, s.dtype, s.scale)
            if s.name in seen and seen[s.name][1] != mine:
                problems.append(f"state {s.name}: {seen[s.name][0]} declares {seen[s.name][1]}, {name} {mine}")
            seen.setdefault(s.name, (name, mine))
    if problems:
        raise ValueError("entry points disagree on the states they share: " + "; ".join(problems[:3]))


def variant_file(name, variant):
    """The lowered file of a traced module's variant: `verify@S8,T8192.ir.json` → `verify@S8,T8192.states.ir.json`."""
    return f"{name.removesuffix('.ir.json')}.{variant}.ir.json"


def lower(work, mode="exact", head_shards=4, periods=1, log=print, backend=None, int8=(), verify_states=False):
    """Stage 3 for the workspace `work` in fidelity mode `mode`, the weights the `int8` selectors choose int8-pc (P5):
    the head in `head_shards` vocabulary shards, the stack in segments of `periods` schedule periods; with
    `verify_states`, each verify module a second time as its `states` variant (variant_file); then
    `backend(directory, modules)`, if given, writes the back end's output for the lowered modules (by file name) into
    the new lowered/ before it replaces the old. Returns the IR files written. ValueError, before the back end runs,
    for a selector that chooses no weight in any module, or `verify_states` without a traced verify module."""
    work = pathlib.Path(work)
    traced = work / "traced" / COMPONENT
    files = sorted(traced.glob("*.ir.json")) if traced.is_dir() else []
    if not files:
        raise FileNotFoundError(f"{traced} holds no IR modules: run soliton trace first")
    modules = [(path, ir.loads(path.read_text())) for path in files]
    if verify_states and not any(m.metadata.get("trace", {}).get("entry") == "verify" for _, m in modules):
        raise ValueError(f"{traced} holds no verify module for --verify-states: trace the verify entry point")
    out, partial = work / "lowered", work / "lowered.partial"
    shutil.rmtree(partial, ignore_errors=True)
    written, lowered, chose = [], {}, set()
    try:
        (partial / COMPONENT).mkdir(parents=True)
        for path, traced_module in modules:
            entry = traced_module.metadata.get("trace", {}).get("entry")
            chose.update(P5.selected(traced_module, int8).values())
            for variant, name in [(None, path.name)] + ([("states", variant_file(path.name, "states"))]
                                                        if verify_states and entry == "verify" else []):
                try:
                    module = lower_module(traced_module, mode, head_shards if entry == "head" else 1, periods, int8,
                                          variant)
                except ValueError as e:
                    raise ValueError(f"{name}: {e}") from None
                (partial / COMPONENT / name).write_text(ir.dumps(module))
                written.append(out / COMPONENT / name)
                lowered[name] = module
                log(f"{name.removesuffix('.ir.json')}: {summary(module)}")
        idle = [s for s in dict.fromkeys(int8) if s not in chose]
        if idle:
            raise ValueError(f"the int8 selector {idle[0]} chooses no weight in {traced}")
        shared_states(lowered)
        if backend is not None:
            backend(partial, lowered)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    old = work / "lowered.old"
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    partial.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    return written
