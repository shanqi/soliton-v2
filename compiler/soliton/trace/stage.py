"""The trace stage (02-workflow.md stage 2, 04-tracing.md): the authored model loaded lazily by mlx-lm's own loader,
traced block by block per entry point and shape with the package's overrides and markers installed, imported into
IR, grouped into templates and checked against the spec's schedule; the head traced alone. A component authored from a
checkpoint of its own (ADR-045's `mtp`) is traced the same way through its own trace plan, its model loaded from that
checkpoint beside the main model, its tensors held by the weight store under the component's prefix (`mtp.`). Writes
traced/: one IR module per component, entry point and shape (traced/<component>/), the weight index and the
goldens. Each module records the sha256 of the `authored/spec.json` it was traced from and whether it was replayed
against MLX (`trace.spec_sha256`, `trace.replay`), which the later stages hold it to."""
import dataclasses
import hashlib
import json
import pathlib
import shutil

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model

from soliton import ir
from soliton.authoring import author, resolve, verify_rows
from soliton.authoring.registry import read_config

from . import replay
from .capture import capture, run, settle
from .importer import TraceError, import_capture
from .templates import check_schedule, group, state_kind, structural_hash

COMPONENT = "text"          # the main component; another component's modules name theirs in their metadata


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
    mlx-lm's own (the checkpoint must be in mlx-lm's saved layout), a range of its rows by `<path>[lo:hi]`."""

    def __init__(self, store):
        self.store, self.refs = store, {}

    def ref(self, path):
        if path not in self.refs:
            if ir.row_range(path)[0] not in self.store.tensors:
                raise TraceError(f"the model's parameter {path} is not a tensor of the checkpoint: it is not in "
                                 "mlx-lm's saved layout (convert it with mlx_lm.convert)")
            self.refs[path] = self.store.ref(path, path)
        return self.refs[path]

    def index(self):
        """weights.index.json: each parameter's source format, content hash and stored tensors (an affine weight's
        codes, scales and biases), each with its checkpoint file, dtype, shape and byte offsets; a parameter of a
        component's own checkpoint names that component."""
        out = {}
        for path, ref in sorted(self.refs.items()):
            tensors = {name: {"file": file.name, "dtype": dtype, "shape": list(shape), "offsets": [start, end]}
                       for name, (file, dtype, shape, start, end) in self.store.parts(path)}
            prefix = self.store.component(path)
            out[path] = {"format": ref.source_format, "content_hash": ref.content_hash, "tensors": tensors,
                         **({"component": prefix.rstrip(".")} if prefix else {})}
        return out


def state_rule(name, spec_states, kinds):
    """The spec's StateSpec for state `name` (`kv_k[13]`): the one of its kind whose layers, listed or named by block
    kind (`kinds`, each block's), hold its layer. TraceError when the spec has none."""
    kind, layer = state_kind(name).split("_")[0], int(name.partition("[")[2].rstrip("]"))
    for s in spec_states:
        if s.kind == kind and (layer in s.layers if isinstance(s.layers, list) else s.layers in ("all", kinds[layer])):
            return s
    raise TraceError(f"state {name}: the spec declares no {kind} state for layer {layer}")


def kinds_of(schedule):
    """Each block's kind, from the spec's schedule."""
    return list(schedule["pattern"]) * schedule["repeat"]


def _states(functions, spec_states, kinds):
    """The module's StateDecls, one per state port, with the spec's capacity and update rules and its window."""
    decls = {}
    for f in functions:
        values = f.value_map()
        for p in f.args:
            if p.state is not None:
                rule, v = state_rule(p.state, spec_states, kinds), values[p.value]
                decls[p.state] = ir.StateDecl(p.state, rule.kind, tuple(v.shape), v.dtype, rule.capacity, rule.update,
                                              window=rule.window, owner=rule.owner)
    return [decls[k] for k in sorted(decls)]


def check_states(decls, spec_states, T, kinds):
    """Each traced state against the spec's shape for it, with capacity T for the bucketed dimension."""
    for d in decls:
        expected = tuple(T if dim == "T" else dim for dim in state_rule(d.name, spec_states, kinds).shape_per_layer)
        if d.shape != expected:
            raise TraceError(f"state {d.name} traces as {list(d.shape)}; the spec declares {list(expected)}")


def metadata(spec, device, entry, S, T, component=COMPONENT):
    """The module's metadata: the source and toolchain, and how it was traced (the device MLX traced on, the entry
    point, its new tokens per call, its KV capacity, and its component when it is not the main one). The source is
    the conversion's, the main checkpoint, for every component; the spec and authored/source.json record a component's
    own checkpoint."""
    return {"family": spec.family, "model_package": spec.family,
            "source": {"repo": spec.source["repo"], "revision": spec.source["revision"]},
            "mlx": spec.toolchain["mlx"], "mlx_lm": spec.toolchain["mlx_lm"], "device_profile": None,
            "trace": {"device": device, "entry": entry, "seq_len": S, "capacity": T,
                      **({"component": component} if component != COMPONENT else {})}}


def spec_digest(path):
    """The sha256 of an `authored/spec.json`'s bytes, as modules record it (`trace.spec_sha256`)."""
    return "sha256:" + hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def bound(module, spec_sha256, checked):
    """The traced module recording the authored spec it was traced from and whether it was replayed against MLX
    (`checked`): what binds traced/, and lowered/ after it, to authored/spec.json."""
    trace = {**module.metadata["trace"], "spec_sha256": spec_sha256, "replay": "passed" if checked else "skipped"}
    return dataclasses.replace(module, metadata={**module.metadata, "trace": trace})


def plan_of(family, component=COMPONENT):
    """A component's trace plan: the family's for the main component, its ExtraComponent's for one authored from a
    checkpoint of its own; None for any other (trace refuses it)."""
    if component == COMPONENT:
        return family.tracing
    extra = family.components.get(component)
    return extra.tracing if extra is not None else None


def capture_step(step, device, record, where):
    """The step's capture; MLX's own refusals (an unexportable primitive, say) are named by `where`."""
    try:
        return capture(step.fn, [a for *_, a in step.args], step.params, device, record)
    except (RuntimeError, ValueError) as e:
        raise TraceError(f"{where}: {e}") from None


def slot(path, block):
    """The slot a block's parameter fills in its template: its path within the block, or the whole path of a parameter
    outside it, and for a range of rows, which each block has its own of, the parameter's with `[rows]`."""
    path, rows = ir.row_range(path)
    return path.removeprefix(block.prefix) + ("[rows]" if rows else "")


def trace_stack(model, family, spec, S, T, weights, types, device="gpu", record=True, entry=None,
                component=COMPONENT):
    """The block stack of `component` at S new tokens and capacity T: a module of block templates (each function
    written with its first instance's weights), their instances, the composites' reference functions, the weights and
    every block's states. Without `record`, marked calls trace as their stock functions. Returns (module, {template:
    primitive histogram})."""
    plan, refs, traced = plan_of(family, component), References(device), []
    entry = entry or default_entry(spec, component, S)
    named = family.name if component == COMPONENT else f"{family.name} {component}"
    settle(model)
    for block in plan.blocks(model):
        where = f"{named} block {block.index} ({block.prefix.rstrip('.')})"
        step = plan.block_step(block, S, T, types, entry=entry)
        imported = import_capture(capture_step(step, device, record, where), f"layer{block.index}", "block",
                                  [(r, s) for r, s, _ in step.args], step.results, markers=family.markers,
                                  reference=refs, where=where)
        traced.append((block, imported, {w: slot(p, block) for w, p in imported.weights.items()}))
    references = ir.Module("traced", {}, refs.functions)
    hashes = [structural_hash(references, imp.function, slots.__getitem__, block.index) for block, imp, slots in traced]
    templates, functions, schedule = group([(block, imp.function, digest, slots)
                                            for (block, imp, slots), digest in zip(traced, hashes, strict=True)])
    histograms = {}
    for block, imp, _ in traced:
        histograms.setdefault(schedule[block.index], dict(sorted(imp.histogram.items())))
    declared = spec.component(component)
    check_schedule(declared.block_schedule, [block for block, _, _ in traced], schedule)
    kinds = kinds_of(declared.block_schedule)
    used = sorted({w for t in templates for inst in t.instances for w in inst.bindings.values()})
    module = ir.Module("traced", metadata(spec, device, entry, S, T, component),
                       [*functions, *refs.functions], [weights.ref(w) for w in used],
                       _states([imp.function for _, imp, _ in traced], declared.states, kinds), templates)
    check_states(module.states, declared.states, T, kinds)
    ir.check(module)
    return module, histograms


def trace_head(model, family, spec, S, weights, types, device="gpu", component=COMPONENT):
    """The head of `component` at S positions: one function, its weights."""
    named = family.name if component == COMPONENT else f"{family.name} {component}"
    settle(model)
    step, where = plan_of(family, component).head_step(model, S, types), f"{named} head"
    imported = import_capture(capture_step(step, device, True, where), "head", "head",
                              [(r, s) for r, s, _ in step.args], step.results, markers=family.markers, where=where)
    module = ir.Module("traced", metadata(spec, device, "head", S, None, component), [imported.function],
                       [weights.ref(w) for w in sorted(imported.weights)])
    ir.check(module)
    return module, {"head": dict(sorted(imported.histogram.items()))}


def trace_whole(model, family, spec, S, T, weights, types, device="gpu", component=COMPONENT, entry=None):
    """A component's whole forward pass, embeddings to logits, as one function `stack` (a tiny config's composition
    check; a large model is never traced whole). The entry point defaults to decode or prefill for the main component,
    and to the component's own entry point of S rows for another (the drafter's `draft` at one row)."""
    entry = entry or default_entry(spec, component, S)
    settle(model)
    step = plan_of(family, component).stack_step(model, S, T, types, entry=entry)
    refs, where = References(device), f"{family.name} stack"
    imported = import_capture(capture_step(step, device, True, where), "stack", entry,
                              [(r, s) for r, s, _ in step.args], step.results, markers=family.markers,
                              reference=refs, where=where)
    module = ir.Module("traced", metadata(spec, device, entry, S, T, component), [imported.function, *refs.functions],
                       [weights.ref(w) for w in sorted(imported.weights)],
                       _states([imported.function], spec.component(component).states,
                               kinds_of(spec.component(component).block_schedule)))
    ir.check(module)
    return module, step


def default_entry(spec, component, S):
    """The entry point a block traced at S rows serves: decode or prefill for the main component; for another, its
    one entry point of S rows (ValueError when it has none or several)."""
    if component == COMPONENT:
        return "decode" if S == 1 else "prefill"
    names = [e.name for e in spec.component(component).entry_points if e.name != "head" and e.seq_len == S]
    if len(names) != 1:
        raise ValueError(f"{component} has {len(names)} entry points of S = {S} rows; name the one to trace")
    return names[0]


ROWS = frozenset({"verify", "extend"})   # entry points whose step programs give logits for every row (ADR-042)


def head_rows(spec, component=COMPONENT):
    """The rows a component's head is traced at: its own S, and the S of each entry point whose step program gives
    logits for every row it computes (`verify`, and the mtp drafter's `extend`); [] for a component without a head."""
    entries = spec.component(component).entry_points
    head = next((e for e in entries if e.name == "head"), None)
    return [] if head is None else sorted({head.seq_len, *(e.seq_len for e in entries if e.name in ROWS)})


def split_entry(entry):
    """`mtp.draft` → ("mtp", "draft"); an entry point of the main component has no prefix (`decode`)."""
    component, _, name = entry.rpartition(".")
    return component or COMPONENT, name


def entry_of(component, name):
    return name if component == COMPONENT else f"{component}.{name}"


def shapes_of(spec, buckets=None):
    """[(entry, S, T)] for every entry point of every component of the spec and each of its buckets (T is None for
    the head; `buckets`, sorted and distinct, in place of each bucketed entry point's own when given), and each head
    at each of its rows (head_rows); another component's entry points are prefixed by its name (`mtp.draft`)."""
    shapes = []
    for c in spec.components:
        shapes += [(entry_of(c.name, e.name), e.seq_len, T) for e in c.entry_points if e.name != "head"
                   for T in ((sorted(set(buckets)) if buckets else e.buckets) if e.buckets else [None])]
        shapes += [(entry_of(c.name, "head"), S, None) for S in head_rows(spec, c.name)]
    return shapes


def check_shapes(spec, shapes):
    """Each (entry, S, T) names an entry point of a component of the spec at its own S (a head at one of head_rows);
    an entry point with buckets takes a capacity T ≥ S (a bucket of the spec, or another for a test), one without
    takes none."""
    components = {c.name: c for c in spec.components}
    for full, S, T in shapes:
        component, entry = split_entry(full)
        if component not in components:
            raise ValueError(f"{spec.family}'s spec has no component {component} (it has {', '.join(components)}): "
                             "author it with soliton author --component")
        entries = {e.name: e for e in components[component].entry_points}
        if entry not in entries:
            raise ValueError(f"{entry} is not an entry point of {spec.family}'s {component} component (it has "
                             f"{', '.join(entries)})")
        e = entries[entry]
        rows = head_rows(spec, component)
        if entry == "head" and S not in rows:
            others = " or ".join(sorted({x.name for x in components[component].entry_points if x.name in ROWS}))
            raise ValueError(f"the head takes S = {' or '.join(map(str, rows))} rows per call (its own and each "
                             f"{others} entry point's), not {S}")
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
        path, rows = ir.row_range(w.path)
        names = [path]
        if w.source_format["kind"] == "affine":
            names += [f"{path.removesuffix('.weight')}{s}" for s in (".scales", ".biases")]
        arrays = [params[n] if rows is None else params[n][slice(*rows)] for n in names]
        out[w.id] = tuple(arrays) if len(arrays) > 1 else arrays[0]
    return out


def loaded(directory, family):
    """mlx-lm's model of the checkpoint in `directory`, its weights not read yet, as the family prepares it."""
    model = load_model(directory, lazy=True)[0]
    if family.prepare is None:
        return model
    files = sorted(pathlib.Path(directory).glob("model*.safetensors"))
    return family.prepare(model, {name: a for f in files for name, a in mx.load(str(f)).items()})


def weight_store(directory, spec, components):
    """The store of the main checkpoint in `directory`, holding each component checkpoint's tensors under the
    component's prefix (`mtp.`), each in the quantization its spec records."""
    own = {f"{c.name}.": ir.WeightStore(components[c.name], c.quantization or {}) for c in spec.components
           if c.source is not None}
    return ir.WeightStore(directory, spec.quantization or {}, own)


def trace(directory, work, shapes=None, device="gpu", check=True, log=print, components=None, buckets=None):
    """Stage 2 for the checkpoint in `directory` into work/traced/; `components` gives the checkpoint directory of
    each component authored from a checkpoint of its own ({name: directory}, as soliton author took them). `shapes`
    ([(entry, S, T)], another component's entries prefixed by its name: `mtp.draft`) defaults to every component's
    entry points and buckets (`buckets`, when given, in place of every bucketed entry point's own); `check` replays
    each template's first instance and each head against MLX, bit for
    bit, and each module records whether it did, as checks.json does for the stage (a bundle from unchecked traces
    is degraded), beside the sha256 of the authored spec it was traced from. traced/ is built aside and replaces the
    old one only when the whole stage succeeds. Returns the IR files written and the goldens."""
    directory, work = pathlib.Path(directory), pathlib.Path(work)
    components = {name: pathlib.Path(d) for name, d in (components or {}).items()}
    family = resolve(read_config(directory)[1])
    authored = work / "authored" / "spec.json"
    if not authored.is_file():
        raise FileNotFoundError(f"{authored} is missing: run soliton author first")
    spec = author(directory, family, components, verify_rows(authored))
    if authored.read_text() != spec.dumps():
        raise ValueError(f"{authored} differs from the checkpoint's spec now (with the components given: "
                         f"{', '.join(components) or 'none'}): re-run soliton author")
    digest = spec_digest(authored)
    missing = [c.name for c in spec.components if plan_of(family, c.name) is None]
    if missing:
        raise TraceError(f"the {family.name} model package has no trace plan for {', '.join(missing)}")
    if shapes and buckets:
        raise ValueError("give the shapes or the buckets to trace at, not both")
    shapes = list(shapes) if shapes else shapes_of(spec, buckets)
    check_shapes(spec, shapes)
    main = loaded(directory, family)
    models = {COMPONENT: main, **{name: plan_of(family, name).load_model(d, main) for name, d in components.items()}}
    weights = Weights(weight_store(directory, spec, components))
    out, partial = work / "traced", work / "traced.partial"
    shutil.rmtree(partial, ignore_errors=True)
    goldens, written, key, plans = {}, [], mx.random.key(0), {}
    try:
        with family.patched():
            for full, S, T in shapes:
                component, entry = split_entry(full)
                if component not in plans:
                    plan, model = plan_of(family, component), models[component]
                    plans[component] = (plan, model, plan.types(model), {b.index: b for b in plan.blocks(model)})
                plan, model, types, blocks = plans[component]
                if entry == "head":
                    module, histograms = trace_head(model, family, spec, S, weights, types, device, component)
                    checks = [(plan.head_step(model, S, types), "head")]
                else:
                    module, histograms = trace_stack(model, family, spec, S, T, weights, types, device, entry=entry,
                                                     component=component)
                    checks = [(plan.block_step(blocks[int(t.instances[0].name.removeprefix("layer"))], S, T, types,
                                               entry=entry), t.function) for t in module.templates]
                if check:
                    arrays = model_weights(model, module)
                    for step, name in checks:
                        check_replay(module, step, name, arrays, device, key)
                name = file_name(entry, S, T)
                (partial / component).mkdir(parents=True, exist_ok=True)
                (partial / component / name).write_text(ir.dumps(bound(module, digest, check)))
                written.append(out / component / name)
                goldens[entry_of(component, name.removesuffix(".ir.json"))] = histograms
                parts = [f"{t.name} × {len(t.instances)}" for t in module.templates] or [
                    f"{f.name}, {len(f.ops)} ops" for f in module.functions]
                log(f"{full} S={S}" + (f" T={T}" if T else "") + f": {', '.join(parts)}")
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
