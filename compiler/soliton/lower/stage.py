"""Stage 3's IR half (02-workflow.md): each module of the workspace's traced/<component>/ through the passes into
lowered/<component>/, under the same file name (and a verify module's `states` variant beside it, when asked for). A
module takes PIPELINE in the fidelity mode, then P10 (a stack's segments and step program, the head's vocabulary
shards and its program), P10b when asked for (a call's cache ports joined) and the device's precision, and must then
pass the verifier, whose Neural Engine rules apply to it; a component's entry points must declare every state they
share alike. A drafter's modules (a component of kind
`draft` in the authored spec: the mtp head, ADR-045) take the stage's mode, without its int8 selectors, and its bare
head DRAFT_HEAD in every mode: a draft's encodings change how many drafts are accepted, never the text. An encoder's
modules (a component of kind `encoder`: a picture encoder) take 8 bits a weight where the stage's mode compresses the
weights, or 4 when asked (encoding_of), and record that their component runs on the GPU (POLICIES), where attention
over thousands of rows at once is an order of magnitude faster than on the Neural Engine; the verifier holds them to
the Neural Engine's rules all the same, so either can run them. The back end's half (P11's packages) is the caller's,
as this package may not import a back end; it takes the modules by key, a main component's file name or
`<component>/<file name>`. lowered/ is built aside and replaces the old one only when the whole stage succeeds. The
traced modules must be the authored spec's: each records the sha256 of the `authored/spec.json` it was traced from
(`trace.spec_sha256`), which must be the workspace's now, and the lowered modules keep it, with whether the trace
replayed them (`trace.replay`), for the package stage."""
import hashlib
import json
import pathlib
import shutil
from collections import Counter

from soliton import ir

from . import PIPELINE, joining, layout, linear_attention, partition, precision
from . import weights as P5

COMPONENT = "text"           # the main component; the others' modules name theirs in their metadata
DRAFT = "draft"              # the spec's kind for a drafter component
DRAFT_HEAD = "lut4-g32"      # a drafter's bare head, in every mode (ADR-045)
ENCODER = "encoder"          # the spec's kind for a picture encoder
POLICIES = {ENCODER: "gpu"}  # the compute policy of a component's kind; the Neural Engine for any other
ENCODER_BITS = (8, 4)        # the bits an encoder's weights may take, the default first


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


def lower_module(module, mode, head_shards=1, periods=1, int8=(), variant=None, decay="plain", most=8, policy="ne",
                 join_caches=False):
    """One traced module lowered: the passes (P5 in `mode`, the weights the `int8` selectors choose int8-pc, in at
    most `most` bits; P8b's DeltaNet states decaying as `decay` says, ADR-052), the partition and the device's
    precision. Its metadata's `lowering` records a compute `policy` other than the Neural Engine's. `variant`
    "states" lowers a verify module so that it also returns each row's DeltaNet states (P8b's `positions`;
    ADR-042's S-3), recorded in its metadata's `lowering`, beside a decay other than plain; `join_caches` hands each
    call its KV cache windows, and takes its new cache rows, joined (P10b). ValueError for a
    module traced on the CPU, a variant of another entry point, ops the passes leave that no device runs (named
    with the parameters they read), or a module that fails the verifier."""
    trace = module.metadata.get("trace", {})
    if trace.get("device") == "cpu":
        raise ValueError("traced on the CPU, where MLX decomposes its fused ops (RMSNorm, RoPE, attention) into "
                         "primitives the passes do not raise; trace on the GPU to lower")
    if variant not in (None, "states"):
        raise ValueError(f"no variant {variant!r}: a verify module's variant is `states`")
    if variant and trace.get("entry") != "verify":
        raise ValueError(f"the {variant} variant is a verify module's, not {trace.get('entry')}'s")
    for pid, run in PIPELINE:
        module = P5.run(module, mode, int8, most) if pid == "P5" else layout.run(module, head_shards=head_shards) \
            if run is layout.run else linear_attention.run(module, positions=variant == "states", decay=decay) \
            if run is linear_attention.run else run(module)
    recorded = {**({"variant": variant} if variant else {}), **({"compute_policy": policy} if policy != "ne" else {})}
    if recorded:
        module = ir.Module(module.stage, {**module.metadata, "lowering": {**module.metadata.get("lowering", {}),
                                                                          **recorded}},
                           module.functions, module.weights, module.states, module.templates)
    left = unlowered(module)
    if left:
        raise ValueError("the passes left ops no device runs: " + "; ".join(
            f"{kind} × {n} (e.g. {', '.join(examples)})" for kind, n, examples in left))
    module = partition.run(module, periods)
    module = precision.run(joining.run(module) if join_caches else module)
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


def module_key(component, name):
    """A lowered module's key for the back end: its file name, prefixed by its component's when not the main one."""
    return name if component == COMPONENT else f"{component}/{name}"


def component_of(module):
    """The spec component a traced or lowered module belongs to (its metadata names any but the main one)."""
    return module.metadata.get("trace", {}).get("component", COMPONENT)


def components_of(traced):
    """{component: its traced module files} for each directory of traced/ that holds IR modules (not goldens/): the
    main component first, then the others by name."""
    found = {d.name: sorted(d.glob("*.ir.json")) for d in traced.iterdir() if d.is_dir()} if traced.is_dir() else {}
    return {c: found[c] for c in sorted(found, key=lambda n: (n != COMPONENT, n)) if found[c]}


def kinds_of(work, components):
    """{component: its kind} from the workspace's authored spec; the main component alone needs no spec. ValueError
    for a component the spec does not declare (traced before the checkpoint was authored without it)."""
    if list(components) == [COMPONENT]:
        return {COMPONENT: "decoder"}
    authored = pathlib.Path(work) / "authored" / "spec.json"
    if not authored.is_file():
        raise FileNotFoundError(f"{authored} is missing: run soliton author (traced/ holds {', '.join(components)})")
    kinds = {c["name"]: c["kind"] for c in json.loads(authored.read_text())["components"]}
    stale = sorted(set(components) - set(kinds))
    if stale:
        raise ValueError(f"the workspace holds modules of component {', '.join(stale)}, which {authored} does not "
                         "declare: re-run soliton trace")
    return kinds


def spec_digest(work):
    """The sha256 of the workspace's `authored/spec.json`, as traced modules record it; None without the file."""
    authored = pathlib.Path(work) / "authored" / "spec.json"
    return "sha256:" + hashlib.sha256(authored.read_bytes()).hexdigest() if authored.is_file() else None


def check_spec(work, modules, log=print):
    """ValueError unless every traced module (as (component, path, module)) that records the authored spec it was
    traced from records the workspace's `authored/spec.json` as it is now: a spec authored again since the trace (a
    changed config, say) would otherwise be packaged with the old spec's IR. Modules that record none (traced before
    modules did) are named through `log` and lowered: nothing says which spec they are."""
    current = spec_digest(work)
    unbound = [path.name for _, path, m in modules if "spec_sha256" not in m.metadata.get("trace", {})]
    for component, path, module in modules:
        recorded = module.metadata.get("trace", {}).get("spec_sha256")
        if recorded is not None and recorded != current:
            authored = pathlib.Path(work) / "authored" / "spec.json"
            what = f"{authored} is missing: run soliton author, then" if current is None else \
                f"{authored} has changed since ({current}):"
            raise ValueError(f"{module_key(component, path.name)} was traced from the authored spec {recorded}, and "
                             f"{what} re-run soliton trace")
    if unbound:
        log(f"warning: {len(unbound)} traced modules ({unbound[0]}, …) do not record the authored spec they were "
            "traced from, so nothing holds them to authored/spec.json and a bundle of them is degraded: re-run "
            "soliton trace")


def encoding_of(kind, entry, mode, int8, encoder_bits=None):
    """(mode, int8 selectors, most bits a weight) a module of a component of `kind` lowers in: the stage's, but for a
    drafter the stage's mode without the selectors, and DRAFT_HEAD for its head; and for an encoder, whose rows are
    read whole and never checked against the full weights', int8-pc in the modes that compress the weights, or, with
    `encoder_bits`, that many bits in any mode: int8-pc, or 4-bit tables with a scale per output channel."""
    if kind == ENCODER:
        if encoder_bits is None and mode in ("exact", "fp16"):
            return mode, (), 8
        return ("lut4-g16-pc" if encoder_bits == 4 else P5.SCALED), (), encoder_bits or 8
    if kind != DRAFT:
        return mode, int8, 8
    return (DRAFT_HEAD if entry == "head" else mode), (), 8


def left_plain(module):
    """A sentence on a traced encoder most of whose matrices the checkpoint stores unquantized, which P5 leaves in fp16
    in every mode as it re-encodes MLX affine weights alone; None for one it compresses. Matrices of fewer than
    P5.MIN_ROWS rows, which stay fp16 anyway, do not count."""
    size = Counter()
    count = Counter()
    for w in module.weights:
        if len(w.shape) == 2 and w.shape[0] >= P5.MIN_ROWS:
            affine = w.source_format["kind"] == "affine"
            size[affine] += w.shape[0] * w.shape[1] * (32 // w.source_format["bits"] if affine else 1)
            count[affine] += 1
    if size[False] <= size[True]:
        return None
    return (f"the checkpoint stores {count[False]} of the encoder's {count.total()} matrices unquantized, and they "
            "stay fp16: Soliton re-encodes quantized weights, so quantize the encoder's checkpoint first")


def lower(work, mode="exact", head_shards=4, periods=1, log=print, backend=None, int8=(), verify_states=False,
          decay="plain", encoder_bits=None, join_caches=False):
    """Stage 3 for the workspace `work` in fidelity mode `mode`, the weights the `int8` selectors choose int8-pc (P5),
    the DeltaNet states decaying as `decay` says (P8b; ADR-052), an encoder's weights in `encoder_bits` bits
    (encoding_of):
    each head in `head_shards` vocabulary shards, each stack in segments of `periods` schedule periods, their calls'
    KV cache windows and new rows joined with `join_caches` (P10b); with
    `verify_states`, each verify module a second time as its `states` variant (variant_file); then
    `backend(directory, modules)`, if given, writes the back end's output for the lowered modules (by key,
    module_key) into the new lowered/ before it replaces the old. Returns the IR files written. ValueError, before the
    back end runs, for traced modules of another authored spec than the workspace's (check_spec), a selector that
    chooses no weight in any of the main component's modules, `verify_states` without a traced verify module, or
    `encoder_bits` without an encoder or for one whose checkpoint stores it unquantized (left_plain), which a mode that
    compresses weights only logs."""
    work = pathlib.Path(work)
    main = work / "traced" / COMPONENT
    found = components_of(work / "traced")
    if not found.get(COMPONENT):
        raise FileNotFoundError(f"{main} holds no IR modules: run soliton trace first")
    kinds = kinds_of(work, found)
    modules = [(c, path, ir.loads(path.read_text())) for c, files in found.items() for path in files]
    check_spec(work, modules, log)
    if verify_states and not any(m.metadata.get("trace", {}).get("entry") == "verify" for _, _, m in modules):
        raise ValueError(f"{main} holds no verify module for --verify-states: trace the verify entry point")
    if encoder_bits is not None and (encoder_bits not in ENCODER_BITS or ENCODER not in kinds.values()):
        raise ValueError(f"{encoder_bits} bits for an encoder's weights: " + (
            f"Soliton has {' and '.join(map(str, ENCODER_BITS))}" if encoder_bits not in ENCODER_BITS else
            f"{work / 'traced'} holds no component of kind {ENCODER}"))
    out, partial = work / "lowered", work / "lowered.partial"
    shutil.rmtree(partial, ignore_errors=True)
    written, lowered, chose = [], {}, set()
    try:
        for component, path, traced_module in modules:
            (partial / component).mkdir(parents=True, exist_ok=True)
            entry = traced_module.metadata.get("trace", {}).get("entry")
            own_mode, own_int8, most = encoding_of(kinds[component], entry, mode, int8, encoder_bits)
            chose.update(P5.selected(traced_module, own_int8).values())
            compressed = kinds[component] == ENCODER and own_mode not in ("exact", "fp16")
            plain = left_plain(traced_module) if compressed else None
            if plain and encoder_bits is not None:
                raise ValueError(f"{encoder_bits} bits for an encoder's weights: {plain}")
            if plain:
                log(f"{component}: {plain}")
            for variant, name in [(None, path.name)] + ([("states", variant_file(path.name, "states"))]
                                                        if verify_states and entry == "verify" else []):
                key = module_key(component, name)
                try:
                    module = lower_module(traced_module, own_mode, head_shards if entry == "head" else 1, periods,
                                          own_int8, variant, decay, most, POLICIES.get(kinds[component], "ne"),
                                          join_caches)
                except ValueError as e:
                    raise ValueError(f"{key}: {e}") from None
                (partial / component / name).write_text(ir.dumps(module))
                written.append(out / component / name)
                lowered[key] = module
                log(f"{key.removesuffix('.ir.json')}: {summary(module)}")
        idle = [s for s in dict.fromkeys(int8) if s not in chose]
        if idle:
            raise ValueError(f"the int8 selector {idle[0]} chooses no weight in {main}")
        for component in found:
            shared_states({k: m for k, m in lowered.items() if component_of(m) == component})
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
