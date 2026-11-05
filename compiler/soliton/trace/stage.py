"""The trace stage (02-workflow.md stage 2, 04-tracing.md): the authored model loaded lazily by mlx-lm's own loader,
traced block by block per entry point and shape with the package's overrides and markers installed, imported into
IR, grouped into templates and checked against the spec's schedule; the head traced alone. Writes traced/: one IR
module per entry point and shape, the weight index and the goldens."""
import json
import pathlib
import shutil

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model

from soliton import ir
from soliton.authoring import author, resolve
from soliton.authoring.registry import read_config

from . import replay
from .capture import capture, run
from .importer import TraceError, import_capture
from .templates import check_schedule, group, state_kind, structural_hash

COMPONENT = "text"


class References:
    """The reference function of each marked call, by composite and operand types: the stock function's own trace
    (markers not recording, so the package's overrides give its pure-ops form)."""

    def __init__(self, device):
        self.device, self.functions, self.names = device, [], {}

    def __call__(self, marker, operands):
        key = (marker.composite, marker.version, tuple((tuple(v.shape), v.dtype) for v in operands))
        if key not in self.names:
            name = f"{marker.composite.removeprefix('soliton.')}_v{marker.version}_ref{len(self.functions)}"
            examples = [mx.zeros(v.shape, replay.DTYPES[v.dtype]) for v in operands]
            stock = getattr(marker.module, marker.attribute)
            imported = import_capture(capture(stock, examples, {}, self.device, record=False), name, "reference",
                                      [(None, None)] * len(operands), [(None, None)] * len(marker.outputs),
                                      where=f"the reference of {marker.kernel_name}")
            self.functions.append(imported.function)
            self.names[key] = name
        return self.names[key]


class Weights:
    """WeightRefs by parameter path, from the checkpoint's weight store; a parameter is named by its path, which is
    mlx-lm's own (the checkpoint must be in mlx-lm's saved layout)."""

    def __init__(self, store):
        self.store, self.refs = store, {}

    def ref(self, path):
        if path not in self.refs:
            if path not in self.store.tensors:
                raise TraceError(f"the model's parameter {path} is not a tensor of the checkpoint: it is not in "
                                 "mlx-lm's saved layout (convert it with mlx_lm.convert)")
            self.refs[path] = self.store.ref(path, path)
        return self.refs[path]

    def index(self):
        """weights.index.json: each parameter's source format, content hash and stored tensors (an affine weight's
        codes, scales and biases), each with its checkpoint file, dtype, shape and byte offsets."""
        out = {}
        for path, ref in sorted(self.refs.items()):
            parts = [path] + [f"{path.removesuffix('.weight')}{s}" for s in (".scales", ".biases")
                              if ref.source_format["kind"] == "affine"]
            tensors = {}
            for name in parts:
                file, dtype, shape, start, end = self.store.tensors[name]
                tensors[name] = {"file": file.name, "dtype": dtype, "shape": list(shape), "offsets": [start, end]}
            out[path] = {"format": ref.source_format, "content_hash": ref.content_hash, "tensors": tensors}
        return out


def _states(functions, spec_states):
    """The module's StateDecls, one per state port, with the spec's capacity and update rules."""
    rules = {s.kind: s for s in spec_states}
    decls = {}
    for f in functions:
        values = f.value_map()
        for p in f.args:
            if p.state is not None:
                kind = state_kind(p.state).split("_")[0]
                v = values[p.value]
                decls[p.state] = ir.StateDecl(p.state, kind, tuple(v.shape), v.dtype, rules[kind].capacity,
                                              rules[kind].update)
    return [decls[k] for k in sorted(decls)]


def check_states(decls, spec_states, T):
    """Each traced state against the spec's shape for it, with capacity T for the bucketed dimension."""
    rules = {s.kind: s for s in spec_states}
    for d in decls:
        expected = tuple(T if dim == "T" else dim for dim in rules[d.kind].shape_per_layer)
        if d.shape != expected:
            raise TraceError(f"state {d.name} traces as {list(d.shape)}; the spec declares {list(expected)}")


def metadata(spec, device, entry, S, T):
    """The module's metadata: the source and toolchain, and how it was traced (the device MLX traced on, the entry
    point, its new tokens per call and its KV capacity)."""
    return {"family": spec.family, "model_package": spec.family,
            "source": {"repo": spec.source["repo"], "revision": spec.source["revision"]},
            "mlx": spec.toolchain["mlx"], "mlx_lm": spec.toolchain["mlx_lm"], "device_profile": None,
            "trace": {"device": device, "entry": entry, "seq_len": S, "capacity": T}}


def capture_step(step, device, record, where):
    """The step's capture; MLX's own refusals (an unexportable primitive, say) are named by `where`."""
    try:
        return capture(step.fn, [a for *_, a in step.args], step.params, device, record)
    except (RuntimeError, ValueError) as e:
        raise TraceError(f"{where}: {e}") from None


def trace_stack(model, family, spec, S, T, weights, types, device="gpu", record=True, entry=None):
    """The block stack at S new tokens and capacity T: a module of block templates (each function written with its
    first instance's weights), their instances, the composites' reference functions, the weights and every block's
    states. Without `record`, marked calls trace as their stock functions. Returns (module, {template: primitive
    histogram})."""
    plan, refs, traced = family.tracing, References(device), []
    for block in plan.blocks(model):
        where = f"{family.name} block {block.index} ({block.prefix.rstrip('.')})"
        step = plan.block_step(block, S, T, types)
        imported = import_capture(capture_step(step, device, record, where), f"layer{block.index}", "block",
                                  [(r, s) for r, s, _ in step.args], step.results, markers=family.markers,
                                  reference=refs, where=where)
        traced.append((block, imported, {w: p.removeprefix(block.prefix) for w, p in imported.weights.items()}))
    references = ir.Module("traced", {}, refs.functions)
    templates, functions, schedule = group([(block, imp.function, structural_hash(references, imp.function,
                                                                                  slots.__getitem__), slots)
                                            for block, imp, slots in traced])
    histograms = {}
    for block, imp, _ in traced:
        histograms.setdefault(schedule[block.index], dict(sorted(imp.histogram.items())))
    component = spec.component(COMPONENT)
    check_schedule(component.block_schedule, [block for block, _, _ in traced], schedule)
    used = sorted({w for t in templates for inst in t.instances for w in inst.bindings.values()})
    module = ir.Module("traced", metadata(spec, device, entry or ("decode" if S == 1 else "prefill"), S, T),
                       [*functions, *refs.functions], [weights.ref(w) for w in used],
                       _states([imp.function for _, imp, _ in traced], component.states), templates)
    check_states(module.states, component.states, T)
    ir.check(module)
    return module, histograms


def trace_head(model, family, spec, S, weights, types, device="gpu"):
    """The head at S positions: one function, its weights."""
    step, where = family.tracing.head_step(model, S, types), f"{family.name} head"
    imported = import_capture(capture_step(step, device, True, where), "head", "head",
                              [(r, s) for r, s, _ in step.args], step.results, markers=family.markers, where=where)
    module = ir.Module("traced", metadata(spec, device, "head", S, None), [imported.function],
                       [weights.ref(w) for w in sorted(imported.weights)])
    ir.check(module)
    return module, {"head": dict(sorted(imported.histogram.items()))}


def trace_whole(model, family, spec, S, T, weights, types, device="gpu"):
    """The whole forward pass, embeddings to logits, as one function `stack` (a tiny config's composition check; a
    large model is never traced whole)."""
    step, refs, where = family.tracing.stack_step(model, S, T, types), References(device), f"{family.name} stack"
    entry = "decode" if S == 1 else "prefill"
    imported = import_capture(capture_step(step, device, True, where), "stack", entry,
                              [(r, s) for r, s, _ in step.args], step.results, markers=family.markers,
                              reference=refs, where=where)
    module = ir.Module("traced", metadata(spec, device, entry, S, T), [imported.function, *refs.functions],
                       [weights.ref(w) for w in sorted(imported.weights)],
                       _states([imported.function], spec.component(COMPONENT).states))
    ir.check(module)
    return module, step


def head_rows(spec):
    """The rows the head is traced at: its own S, and the S of each verify entry point, whose step program gives
    logits for every row it verifies (ADR-042); [] for a component without a head."""
    entries = spec.component(COMPONENT).entry_points
    head = next((e for e in entries if e.name == "head"), None)
    return [] if head is None else sorted({head.seq_len, *(e.seq_len for e in entries if e.name == "verify")})


def shapes_of(spec):
    """[(entry, S, T)] for every entry point of the spec and each of its buckets (T is None for the head), and the head
    at each of its rows (head_rows)."""
    shapes = [(e.name, e.seq_len, T) for e in spec.component(COMPONENT).entry_points if e.name != "head"
              for T in e.buckets or [None]]
    return shapes + [("head", S, None) for S in head_rows(spec)]


def check_shapes(spec, shapes):
    """Each (entry, S, T) names an entry point of the spec at its own S (the head at one of head_rows); an entry
    point with buckets takes a capacity T ≥ S (a bucket of the spec, or another for a test), one without takes
    none."""
    entries = {e.name: e for e in spec.component(COMPONENT).entry_points}
    for entry, S, T in shapes:
        if entry not in entries:
            raise ValueError(f"{entry} is not an entry point of {spec.family}'s {COMPONENT} component (it has "
                             f"{', '.join(entries)})")
        e = entries[entry]
        if entry == "head" and S not in head_rows(spec):
            raise ValueError(f"the head takes S = {' or '.join(map(str, head_rows(spec)))} rows per call (its own and "
                             f"each verify entry point's), not {S}")
        if entry != "head" and S != e.seq_len:
            raise ValueError(f"{entry} takes S = {e.seq_len} new tokens per call, not {S}")
        if e.buckets and (T is None or T < S):
            raise ValueError(f"{entry} needs a KV capacity T of at least S = {S} (the spec's buckets: "
                             f"{', '.join(map(str, e.buckets))})")
        if not e.buckets and T is not None:
            raise ValueError(f"{entry} has no KV capacity; give it as {entry}={S}")
    if len(set(shapes)) != len(shapes):
        raise ValueError("a shape is given twice")


def file_name(entry, S, T):
    return f"{entry}@S{S}" + (f",T{T}" if T is not None else "") + ".ir.json"


def replay_inputs(step, key, varied):
    """Random float inputs for a step; its integer inputs at their examples (a full chunk at position 0) or, when
    `varied`, at a middle position (in [1, T − S]) and half a chunk of real rows (in [1, S − 1])."""
    roles = {role: a for role, _, a in step.args}
    S = roles["hidden"].shape[1]
    T = roles["mask"].shape[-1] if "mask" in roles else None
    keys = mx.random.split(key, len(step.args))
    out = []
    for (role, _, a), k in zip(step.args, keys, strict=True):
        if mx.issubdtype(a.dtype, mx.floating):
            out.append((mx.random.normal(a.shape, key=k) * 0.5).astype(a.dtype))
        elif varied and role == "position" and T is not None and T > S:
            out.append(mx.array((T - S) // 2 + 1, a.dtype))
        elif varied and role == "lengths" and S > 1:
            out.append(mx.full(a.shape, max(1, S // 2), a.dtype))
        else:
            out.append(a)
    return out


def check_replay(module, step, name, weights, device, key):
    """Function `name` of the module replayed with MLX equals the step's own MLX run bit for bit (values, shapes and
    dtypes), on random float inputs, once at the step's integer examples and once at another position and length."""
    f = module.function(name)
    for varied in (False, True):
        inputs = replay_inputs(step, key, varied)
        expected = run(step.fn, inputs, step.params, device)
        got = replay.run(module, name, {p.value: x for p, x in zip(f.args, inputs, strict=True)}, weights, device)
        for port, e in zip(f.results, expected, strict=True):
            g = got[port.value]
            if g.dtype != e.dtype or g.shape != e.shape or not mx.array_equal(g, e, equal_nan=True).item():
                raise TraceError(f"{name}: result {port.role} replays unlike the MLX run"
                                 + (" at another position and length" if varied else ""))


def model_weights(model, module):
    """The weights of `module` as the model holds them, for the MLX replay: arrays, or (codes, scales, biases)."""
    params = dict(tree_flatten(model.parameters()))
    out = {}
    for w in module.weights:
        if w.source_format["kind"] == "affine":
            base = w.path.removesuffix(".weight")
            out[w.id] = (params[w.path], params[f"{base}.scales"], params[f"{base}.biases"])
        else:
            out[w.id] = params[w.path]
    return out


def trace(directory, work, shapes=None, device="gpu", check=True, log=print):
    """Stage 2 for the checkpoint in `directory` into work/traced/. `shapes` ([(entry, S, T)]) defaults to the spec's
    entry points and buckets; `check` replays each template's first instance and the head against MLX, bit for bit,
    and checks.json records whether it did (a bundle from unchecked traces is degraded). traced/ is built aside and
    replaces the old one only when the whole stage succeeds. Returns the IR files written and the goldens."""
    directory, work = pathlib.Path(directory), pathlib.Path(work)
    family = resolve(read_config(directory)[1])
    spec = author(directory, family)
    authored = work / "authored" / "spec.json"
    if not authored.is_file():
        raise FileNotFoundError(f"{authored} is missing: run soliton author first")
    if authored.read_text() != spec.dumps():
        raise ValueError(f"{authored} differs from the checkpoint's spec now: re-run soliton author")
    plan = family.tracing
    if plan is None:
        raise TraceError(f"the {family.name} model package has no trace plan")
    shapes = list(shapes) if shapes else shapes_of(spec)
    check_shapes(spec, shapes)
    model = load_model(directory, lazy=True)[0]
    weights = Weights(ir.WeightStore(directory, spec.quantization or {}))
    out, partial = work / "traced", work / "traced.partial"
    shutil.rmtree(partial, ignore_errors=True)
    goldens, written, key = {}, [], mx.random.key(0)
    try:
        with family.patched():
            types = plan.types(model)
            blocks = {b.index: b for b in plan.blocks(model)}
            for entry, S, T in shapes:
                if entry == "head":
                    module, histograms = trace_head(model, family, spec, S, weights, types, device)
                    checks = [(plan.head_step(model, S, types), "head")]
                else:
                    module, histograms = trace_stack(model, family, spec, S, T, weights, types, device, entry=entry)
                    checks = [(plan.block_step(blocks[int(t.instances[0].name.removeprefix("layer"))], S, T, types),
                               t.function) for t in module.templates]
                if check:
                    arrays = model_weights(model, module)
                    for step, name in checks:
                        check_replay(module, step, name, arrays, device, key)
                name = file_name(entry, S, T)
                (partial / COMPONENT).mkdir(parents=True, exist_ok=True)
                (partial / COMPONENT / name).write_text(ir.dumps(module))
                written.append(out / COMPONENT / name)
                goldens[name.removesuffix(".ir.json")] = histograms
                parts = [f"{t.name} × {len(t.instances)}" for t in module.templates] or [
                    f"{f.name}, {len(f.ops)} ops" for f in module.functions]
                log(f"{entry} S={S}" + (f" T={T}" if T else "") + f": {', '.join(parts)}")
        (partial / "weights.index.json").write_text(json.dumps(weights.index(), indent=1) + "\n")
        (partial / "goldens").mkdir()
        (partial / "goldens" / "histograms.json").write_text(json.dumps(goldens, indent=1, sort_keys=True) + "\n")
        (partial / "checks.json").write_text(json.dumps({"replay": "passed" if check else "skipped"}) + "\n")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    old = work / "traced.old"
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    partial.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    return written, goldens
