"""Stage 3's IR half (02-workflow.md): each module of the workspace's traced/ through the passes into lowered/text/,
under the same file name. A module takes PIPELINE in the fidelity mode, then P10 (a stack's segments and step program,
the head's vocabulary shards and its program) and the device's precision, and must then pass the verifier, whose
Neural Engine rules apply to it. lowered/ is built aside and replaces the old one only when the whole stage succeeds.
The back end's packages (P11) are to come."""
import pathlib
import shutil
from collections import Counter

from soliton import ir

from . import PIPELINE, layout, partition, precision
from . import weights as P5

COMPONENT = "text"


def lower_module(module, mode, head_shards=1, periods=1):
    """One traced module lowered: the passes, the partition and the device's precision; ValueError if it fails the
    verifier."""
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else layout.run(module, head_shards=head_shards) \
            if run is layout.run else run(module)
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


def lower(work, mode="exact", head_shards=8, periods=1, log=print):
    """Stage 3's IR half for the workspace `work` in fidelity mode `mode`: the head in `head_shards` vocabulary
    shards, the stack in segments of `periods` schedule periods. Returns the IR files written."""
    work = pathlib.Path(work)
    traced = work / "traced" / COMPONENT
    files = sorted(traced.glob("*.ir.json")) if traced.is_dir() else []
    if not files:
        raise FileNotFoundError(f"{traced} holds no IR modules: run soliton trace first")
    out, partial = work / "lowered", work / "lowered.partial"
    shutil.rmtree(partial, ignore_errors=True)
    written = []
    try:
        (partial / COMPONENT).mkdir(parents=True)
        for path in files:
            module = ir.loads(path.read_text())
            head = module.metadata.get("trace", {}).get("entry") == "head"
            try:
                module = lower_module(module, mode, head_shards if head else 1, periods)
            except ValueError as e:
                raise ValueError(f"{path.name}: {e}") from None
            (partial / COMPONENT / path.name).write_text(ir.dumps(module))
            written.append(out / COMPONENT / path.name)
            log(f"{path.name.removesuffix('.ir.json')}: {summary(module)}")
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
