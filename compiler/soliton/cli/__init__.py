"""The compiler's `soliton` subcommands, registered under the `soliton.commands` entry points (compiler/pyproject.toml):
`soliton author`, `soliton trace`, `soliton lower` and `soliton package` (the stages of 02-workflow.md) and `soliton
convert` (all of them in turn), `soliton inspect`, `soliton verify` and `soliton run` (a bundle), and `soliton
models`."""
import argparse
import dataclasses
import importlib.metadata
import json
import os
import pathlib
import platform
import re
import subprocess
import sys

REVISION = re.compile(r"[0-9a-f]{40}")
# the device a component's compute policy means: its name in a planned residency, and to people
DEVICES = {"ne": ("neural_engine", "Neural Engine"), "gpu": ("gpu", "GPU"), "cpu": ("cpu", "CPU")}


def hub_cache():
    """The Hugging Face hub cache, as huggingface_hub finds it: HF_HUB_CACHE (or its older name), else HF_HOME/hub,
    else $XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub."""
    if cache := os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return pathlib.Path(cache).expanduser()
    home = os.environ.get("HF_HOME") or pathlib.Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    return pathlib.Path(home).expanduser() / "hub"


def checkpoint_directory(ref):
    """A checkpoint reference as a directory: a path, or a Hugging Face repo id in the local cache, optionally as
    repo@revision (a commit, or a branch or tag the cache has a ref for). Without a revision: the main ref, or the
    cache's only snapshot."""
    path = pathlib.Path(ref).expanduser()
    if path.is_dir():
        return path
    repo_id, _, revision = ref.partition("@")
    repo = hub_cache() / f"models--{repo_id.replace('/', '--')}"
    snapshots = sorted(p.name for p in (repo / "snapshots").iterdir()) if (repo / "snapshots").is_dir() else []
    if "/" not in repo_id or not snapshots:
        raise FileNotFoundError(f"{ref} is neither a directory nor a repo in the Hugging Face cache ({hub_cache()}); "
                                "download the checkpoint first")
    if revision and not REVISION.fullmatch(revision):
        named = repo / "refs" / revision
        revision = named.read_text().strip() if named.is_file() else revision
    elif not revision:
        main = repo / "refs" / "main"
        if main.is_file():
            revision = main.read_text().strip()
        elif len(snapshots) == 1:
            revision = snapshots[0]
        else:
            raise FileNotFoundError(f"{repo_id}: the cache holds snapshots {', '.join(snapshots)} and no main ref; "
                                    f"name one as {repo_id}@<revision>")
    if revision not in snapshots:
        raise FileNotFoundError(f"{repo_id}: no snapshot {revision} in the cache (it has {', '.join(snapshots)})")
    return repo / "snapshots" / revision


def add_author(subparsers):
    p = subparsers.add_parser("author", help="check a checkpoint against its model package and write authored/")
    p.add_argument("checkpoint", help="a checkpoint directory, or a Hugging Face repo id (repo or repo@revision) in "
                                      "the local cache")
    p.add_argument("-w", "--work", type=pathlib.Path, required=True, help="the conversion's workspace directory")
    p.add_argument("--component", type=component, action="append", metavar="NAME=CHECKPOINT",
                   help="also author component NAME from a checkpoint of its own (a directory or a cached repo id), "
                        "such as mtp=mlx-community/Qwen3.8-27B-MTP-4bit@<revision> for the MTP drafter; repeatable")
    verify_rows_option(p)
    p.set_defaults(handler=author)


def verify_rows_option(p):
    """The option of `soliton author` that `soliton convert` shares."""
    p.add_argument("--verify-rows", type=int, metavar="S",
                   help="rows a verify call takes, the last accepted token and up to S - 1 drafts, instead of the "
                        "model package's number (8): fewer cost each call less, and allow a shorter draft")


def component(text):
    """NAME=CHECKPOINT as (name, checkpoint reference)."""
    name, _, ref = text.partition("=")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not ref:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=CHECKPOINT")
    return name, ref


def author(args):
    from soliton import authoring, models  # noqa: F401  (importing models registers every family)

    names = [name for name, _ in args.component or []]
    if len(set(names)) != len(names):
        print("soliton author: a component is given twice", file=sys.stderr)
        return 2
    try:
        components = {name: checkpoint_directory(ref) for name, ref in args.component or []}
        spec = authoring.write_authored(checkpoint_directory(args.checkpoint), args.work, components=components,
                                        verify=args.verify_rows)
    except (OSError, ValueError, authoring.UnknownFamily, authoring.GuardError) as e:
        print(f"soliton author: {e}", file=sys.stderr)
        return 1
    for c in spec.components:
        entries = ", ".join(f"{e.name}(S={e.seq_len})" for e in c.entry_points)
        own = f" from {c.source['repo']}" + (f"@{c.source['revision'][:8]}" if c.source["revision"] else "") \
            if c.source else ""
        layers = f"{c.dims['layers']} layer" + ("s" if c.dims["layers"] != 1 else "")
        print(f"{spec.family}: component {c.name}{own}, {layers}, {entries}; "
              + (f"states {', '.join(s.kind for s in c.states)}" if c.states else "no states"))
    print(f"guards passed: {', '.join(spec.guards)}")
    for c in spec.components:
        if c.guards:
            print(f"{c.name} guards passed: {', '.join(c.guards)}")
    print(f"overrides: {', '.join(o['name'] for o in spec.overrides) or 'none'}; markers: "
          f"{', '.join(m['composite'] for m in spec.markers) or 'none'}; modes: {', '.join(spec.fidelity_modes)}")
    print(f"wrote {args.work / 'authored'}")
    return 0


def shape(text):
    """ENTRY=S or ENTRY=S,T (for example decode=1,8192 or head=1) as (entry, S, T)."""
    entry, _, dims = text.partition("=")
    try:
        numbers = [int(d) for d in dims.split(",")]
    except ValueError:
        numbers = []
    if not entry or len(numbers) not in (1, 2) or min(numbers) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not ENTRY=S or ENTRY=S,T")
    return entry, numbers[0], numbers[1] if len(numbers) == 2 else None


def add_trace(subparsers):
    p = subparsers.add_parser("trace", help="trace the authored model into traced/: block templates per entry point "
                                            "and shape, the head, the weight index and goldens")
    p.add_argument("checkpoint", help="the checkpoint authored into the workspace (a directory or a cached repo id)")
    p.add_argument("-w", "--work", type=pathlib.Path, required=True, help="the conversion's workspace directory")
    p.add_argument("--shape", type=shape, action="append", metavar="ENTRY=S[,T]",
                   help="trace this entry point at this shape instead of the spec's (repeatable; another component's "
                        "entry points by its name, mtp.draft=1,8192)")
    p.add_argument("--buckets", type=capacities, metavar="T[,T…]",
                   help="trace every entry point that has a KV capacity at each of these instead of the spec's "
                        "buckets, each head at its rows (not with --shape)")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="the device MLX traces on")
    p.add_argument("--no-check", action="store_true", help="skip replaying each template and the head against MLX")
    p.set_defaults(handler=trace)


def authored_components(work):
    """{name: directory} of each component the workspace's spec authored from a checkpoint of its own, found as its
    source names it (a Hugging Face cache repo at its revision, or a directory). {} without a spec."""
    authored = pathlib.Path(work) / "authored" / "spec.json"
    if not authored.is_file():
        return {}
    return {c["name"]: checkpoint_directory(f"{c['source']['repo']}@{c['source']['revision']}"
                                            if c["source"].get("revision") else c["source"]["repo"])
            for c in json.loads(authored.read_text())["components"] if "source" in c}


def trace(args):
    from soliton import models  # noqa: F401
    from soliton.trace import stage

    try:
        stage.trace(checkpoint_directory(args.checkpoint), args.work, args.shape, args.device, not args.no_check,
                    components=authored_components(args.work), buckets=args.buckets)
    except (OSError, ValueError, LookupError, RuntimeError) as e:
        print(f"soliton trace: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.work / 'traced'}")
    return 0


def add_lower(subparsers):
    p = subparsers.add_parser("lower", help="lower the traced modules into lowered/: the passes, the partition into "
                                            "segments, head shards and step programs, the device's precision, and "
                                            "the back end's packages")
    p.add_argument("work", type=pathlib.Path, help="the conversion's workspace directory")
    lower_options(p)
    p.add_argument("--backend", choices=["coreml", "none"], default="coreml",
                   help="the back end whose packages and compiled models lowered/ holds (default coreml; none: the "
                        "IR alone)")
    p.add_argument("--checkpoint", help="the checkpoint the workspace was authored from, whose weights the back end "
                                        "reads (default: the source authored/spec.json names)")
    p.set_defaults(handler=lower)


def lower_options(p):
    """The options of the lowering that `soliton lower` and `soliton convert` share."""
    p.add_argument("--mode", choices=["exact", "fp16", "lut4-g8", "lut4-g16", "lut4-g32", "lut4-g16-pc", "int8-pc"],
                   default="exact",
                   help="the fidelity mode of the weights (08-weights.md); lut4-g16-pc keeps each weight's own 2, 4 "
                        "or 8 bits: tables of 4 or 16 entries with a scale per row, or int8 codes with one")
    p.add_argument("--int8", action="append", choices=["lm_head"], metavar="WEIGHTS",
                   help="encode these weights int8-pc (symmetric int8, a scale per row) whatever the mode, which makes "
                        "it mixed: lm_head, the projection that makes the logits (repeatable)")
    p.add_argument("--encoder-bits", type=int, choices=[8, 4],
                   help="the bits of an encoder component's weights (a picture encoder's), whatever the mode: 8, a "
                        "symmetric int8 code with a scale per row, its default in the modes that compress weights; "
                        "or 4, a table of 16 entries per 16 channels with a scale per row, half the size and less "
                        "exact; refused for an encoder whose checkpoint stores it unquantized")
    p.add_argument("--calibration", type=pathlib.Path,
                   help="a lut4 mode's calibration statistics: a safetensors file of each projection's input mean "
                        "squares by weight path (format soliton-calibration), which its tables are weighted by; "
                        "without it they weigh every value alike")
    p.add_argument("--head-shards", type=int, default=4,
                   help="vocabulary shards of the LM head (default 4, the fastest of 4, 8 and 16 on M5: EXP-0022)")
    p.add_argument("--periods", type=int, default=1, help="schedule periods per segment function (default 1)")
    p.add_argument("--join-caches", action="store_true",
                   help="hand each segment its KV cache windows as one input and take its new cache rows as one "
                        "output, which cuts the host's cost of a call of many blocks; the runtime must take host "
                        "steps over several caches, as those after 0.2.0 do")
    p.add_argument("--verify-states", action="store_true",
                   help="also lower each verify module as its `states` variant, which returns every row's DeltaNet "
                        "states for a rollback (verify_states_t<T>; ADR-042's experiment S-3)")
    p.add_argument("--decay", choices=["plain", "two-part"], default="two-part",
                   help="how DeltaNet recurrent states decay: two-part, the default (each state held as two fp16 "
                        "halves, 1 - g taken to fp16's relative precision; ADR-052, the default by ADR-053), or plain "
                        "(one fp16 state, g applied in fp16)")


def lower_problem(args, backend="coreml"):
    """What is wrong with a lowering's options (lower_options()), or None."""
    if args.head_shards < 1 or args.periods < 1:
        return "--head-shards and --periods take a positive number"
    if args.calibration is not None and not args.mode.startswith("lut"):
        return f"--calibration weights a lut4 mode's tables; {args.mode} takes none"
    if args.calibration is not None and backend == "none":
        return "--calibration weights the back end's tables; --backend none writes none"
    return None


def weight_store(work, checkpoint=None):
    """The weight store of the checkpoint the workspace was authored from: `checkpoint`, or the source that
    authored/spec.json names (a Hugging Face cache repo at its revision, or a directory), holding each component
    checkpoint's tensors as the trace stage does (under the component's name). ValueError unless its spec is still the
    authored one, as soliton trace checks."""
    from soliton import authoring, models  # noqa: F401  (importing models registers every family)
    from soliton.trace.stage import weight_store as traced_store

    authored = pathlib.Path(work) / "authored" / "spec.json"
    if not authored.is_file():
        raise FileNotFoundError(f"{authored} is missing: run soliton author first")
    if checkpoint is None:
        source = json.loads(authored.read_text())["source"]
        checkpoint = f"{source['repo']}@{source['revision']}" if source.get("revision") else source["repo"]
    directory, components = checkpoint_directory(checkpoint), authored_components(work)
    spec = authoring.author(directory, components=components, verify=authoring.verify_rows(authored))
    if authored.read_text() != spec.dumps():
        raise ValueError(f"{directory} is not the checkpoint {authored} was authored from, or its spec has changed: "
                         "re-run soliton author and soliton trace")
    return traced_store(directory, spec, components)


def calibration(path):
    """(each weight path's input mean squares, the statistics' record) from a `soliton-calibration` safetensors file:
    one float32 vector per projection weight, its metadata naming the statistic and the dataset; the record adds the
    file's sha256. ValueError for any other file."""
    import hashlib

    import numpy as np
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(path), "numpy") as f:
            meta = f.metadata() or {}
            stats = {k: f.get_tensor(k) for k in f.keys()}
    except (SafetensorError, OSError) as e:
        raise ValueError(f"{path}: not a calibration file ({e})") from None
    if meta.get("format") != "soliton-calibration" or meta.get("statistic") != "mean_square":
        raise ValueError(f"{path}: not soliton-calibration mean squares (its metadata: {meta})")
    bad = [k for k, v in stats.items() if v.ndim != 1 or not np.isfinite(v).all() or (v < 0).any()]
    if bad:
        raise ValueError(f"{path}: {bad[0]} holds no vector of finite, non-negative mean squares")
    digest = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    return stats, {**meta, "file": pathlib.Path(path).name, "sha256": f"sha256:{digest}"}


def packaged_weights(work, module, function, instance, calibration_file=None, checkpoint=None):
    """{weight id: data} of the weights that `function` of the workspace's lowered `module` reads as `instance` (None
    for a head shard's), bound exactly as the workspace's packages hold them, for the interpreter
    (interp.run(module, function, inputs, weights, instance=instance)): by the back end's own encoder(), with the
    calibration statistics that lowered/coreml/functions.json records. The lowered IR does not record them, and
    P5.bind without them fits a palettized weight other tables than its package's (EXP-0064: 9–16% apart per
    projection on the 27B). `calibration_file` is held to the record's sha256, and is needed when the function reads a
    palettized weight that the statistics weigh (weighs()); `checkpoint` as weight_store() takes it. ValueError when
    the file is needed and not given, is another file, or is given where the record names none, and for a function
    and instance that no package runs; FileNotFoundError without functions.json (lowered with --backend none, so no
    package holds the tables)."""
    from soliton.backends import coreml
    from soliton.backends.coreml.build import needed
    from soliton.ir import views
    from soliton.lower import stage

    path = pathlib.Path(work) / "lowered" / "coreml" / "functions.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: lower the workspace with its back end, whose packages the "
                                "weights are bound as")
    index = json.loads(path.read_text())
    component = stage.component_of(module)
    try:
        pkg = coreml.package_name(function, instance, component)
    except coreml.EmitError:            # neither a segment instance nor a head shard: no package runs it
        pkg = None
    described = index["packages"].get(pkg, {}).get("functions", {}).get(module.entry_name)
    if described is None or (described["function"], described["instance"]) != (function, instance):
        raise ValueError(f"no package in {path} runs {function} as {instance} for {module.entry_name}")
    record = index.get("calibration")
    given = calibration(calibration_file) if calibration_file is not None else None
    if given is not None and record is None:
        raise ValueError(f"{path} records no calibration statistics: the packages' tables weigh every value alike, and "
                         f"those of {calibration_file} would fit others; bind without a calibration file")
    if given is not None and given[1]["sha256"] != record["sha256"]:
        raise ValueError(f"{calibration_file} ({given[1]['sha256']}) is not the calibration file the packages' tables "
                         f"were fit with: that is {record['file']} ({record['sha256']})")
    kinds = stage.kinds_of(work, {component, stage.COMPONENT})
    ids = needed(module, function, instance)
    palettized = sorted(w.path for w in module.weights if w.id in ids and views.lut_encoding(w.target_encoding))
    if record is not None and given is None and palettized and weighs(kinds, module):
        more = f" and {len(palettized) - 1} more" if len(palettized) > 1 else ""
        raise ValueError(f"{function} as {instance} reads palettized weights ({palettized[0]}{more}) whose packaged "
                         f"tables were fit with the calibration statistics {record['file']} ({record['sha256']}): "
                         "pass that file, without which they would be fit to other tables")
    return encoder(weight_store(work, checkpoint), given[0] if given else None, kinds)(module, ids)


def reuse(held, wanted, encode):
    """{key: data} for the keys `wanted`: those `held` holds already, the rest from encode(missing keys). `held` keeps
    the wanted keys alone, and drops the others before encoding, so one package's weights are held at a time while a
    package's next entry point finds its weights there."""
    for key in [k for k in held if k not in wanted]:
        del held[key]
    held.update(encode([k for k in wanted if k not in held]))
    return {k: held[k] for k in wanted}


def weighs(kinds, module):
    """Whether calibration statistics weigh a lowered module's palettized tables. They are the main model's own
    inputs, so they weigh no drafter's (a component whose kind in `kinds` is `draft`: its head reads the drafter's
    output) and no encoder's (kind `encoder`: it reads a picture)."""
    from soliton.lower import stage

    return kinds[stage.component_of(module)] not in (stage.DRAFT, stage.ENCODER)


def encoder(store, importance, kinds):
    """The back end's bind(module, weight ids), which gives each package its weights (and packaged_weights the
    interpreter): {weight id: data} in each weight's target encoding (P5.bind), each weight held to the content hash
    the trace recorded (the spec pins the checkpoint's path and config, not its bytes), a palettized weight's tables
    weighted by `importance` (calibration()'s statistics; None: every value alike) in the modules they weigh (weighs(),
    by the components' `kinds`). A package's entry points share their weights, so each is encoded once: a call keeps
    the weights it bound for the next (reuse())."""
    from soliton.lower import weights as P5

    hashes, last = {}, {}

    def bind(module, ids):
        refs = [w for w in module.weights if w.id in ids]
        for w in refs:
            if w.path not in hashes:
                hashes[w.path] = store.content_hash(w.path)
            if hashes[w.path] != w.content_hash:
                raise ValueError(f"{w.path}: the checkpoint's bytes are not the ones traced (its content hash "
                                 "differs); re-run soliton author and soliton trace")
        weighted = importance if weighs(kinds, module) else None
        by_key = {(w.path, w.target_encoding, weighted is not None): w for w in refs}

        def encode(missing):
            made = P5.bind(dataclasses.replace(module, weights=[by_key[k] for k in missing]), store, weighted)
            return {k: made[by_key[k].id] for k in missing}
        data = reuse(last, list(by_key), encode)
        return {w.id: data[w.path, w.target_encoding, weighted is not None] for w in refs}
    return bind


def coreml_backend(work, checkpoint=None, statistics=None, fidelity=None):
    """stage.lower's back end: P11's packages in lowered/coreml/, each package's weights bound from the checkpoint by
    encoder(); a palettized weight has its tables weighted by `statistics` (calibration()'s), which functions.json
    records, as it records `fidelity`, the lowering's mode and int8 selectors. Those statistics are the main model's
    own inputs, so a drafter's or an encoder's palettized weights weigh every value alike (weighs()), and the record
    names such components (`unweighted`)."""
    from soliton.backends import coreml
    from soliton.lower import stage

    importance, record = statistics or (None, None)

    def write(directory, modules):
        store = weight_store(work, checkpoint)
        kinds = stage.kinds_of(work, {stage.component_of(m) for m in modules.values()} | {stage.COMPONENT})
        drafted = sorted({stage.component_of(m) for m in modules.values() if not weighs(kinds, m)})
        unweighted = {**record, "unweighted": drafted} if record is not None and drafted else record
        coreml.build(modules, directory / "coreml", encoder(store, importance, kinds), calibration=unweighted,
                     fidelity=fidelity)
    return write


def lower(args):
    from soliton import authoring
    from soliton.lower import stage

    if problem := lower_problem(args, args.backend):
        print(f"soliton lower: {problem}", file=sys.stderr)
        return 2
    try:
        statistics = calibration(args.calibration) if args.calibration is not None else None
        int8 = tuple(dict.fromkeys(args.int8 or ()))
        decay = args.decay.replace("-", "_")
        fidelity = {"mode": args.mode, "int8": list(int8), "decay": decay,
                    **({"encoder_bits": args.encoder_bits} if args.encoder_bits is not None else {})}
        backend = coreml_backend(args.work, args.checkpoint, statistics, fidelity) if args.backend == "coreml" else None
        stage.lower(args.work, args.mode, args.head_shards, args.periods, backend=backend, int8=int8,
                    verify_states=args.verify_states, decay=decay, encoder_bits=args.encoder_bits,
                    join_caches=args.join_caches)
    except (OSError, ValueError, LookupError, authoring.UnknownFamily, authoring.GuardError) as e:
        print(f"soliton lower: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.work / 'lowered'}")
    return 0


def add_package(subparsers):
    p = subparsers.add_parser("package", help="write the workspace's bundle: manifest, packages, host data, tokenizer, "
                                              "provenance and reports")
    p.add_argument("work", type=pathlib.Path, help="the conversion's workspace directory")
    p.add_argument("-o", "--out", type=pathlib.Path, required=True, help="the bundle directory to write (….soliton)")
    p.add_argument("--residency", type=pathlib.Path, required=True,
                   help="every function's planned residency, as `soliton placement --plan-all` writes it")
    p.add_argument("--checkpoint", help="the checkpoint the workspace was authored from (default: the source "
                                        "authored/spec.json names)")
    p.add_argument("--allow-degraded", action="store_true",
                   help="write the bundle even when it is degraded (a function off the Neural Engine, unchecked "
                        "traces), with the reasons in its manifest")
    p.set_defaults(handler=package)


def toolchain():
    """The versions a bundle's provenance records."""
    found = {}
    for name in ("soliton", "mlx", "mlx-lm", "coremltools", "numpy"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return {**found, "python": platform.python_version(), "macos": platform.mac_ver()[0]}


def device():
    """The machine a bundle was converted on."""
    model = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True).stdout.strip()
    build = subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip()
    return {"model": model or None, "machine": platform.machine(), "os_build": build or None}


def package(args):
    from soliton import authoring, bundle

    try:
        store = weight_store(args.work, args.checkpoint)
        family = next(f for f in authoring.families()
                      if f.name == json.loads((args.work / "authored" / "spec.json").read_text())["family"])
        if family.embedding is None:
            raise ValueError(f"the {family.name} model package names no embedding parameter")
        bundle.write(args.work, args.out, store, family.embedding, json.loads(args.residency.read_text()),
                     toolchain(), device(), allow_degraded=args.allow_degraded)
    except (OSError, ValueError, LookupError, authoring.UnknownFamily, authoring.GuardError) as e:
        print(f"soliton package: {e}", file=sys.stderr)
        return 1
    return 0


def add_inspect(subparsers):
    p = subparsers.add_parser("inspect", help="summarize a bundle: model, functions, states, step programs")
    p.add_argument("bundle", type=pathlib.Path, help="a bundle directory (….soliton)")
    p.set_defaults(handler=inspect)


def inspect(args):
    try:
        m = json.loads((args.bundle / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        print(f"soliton inspect: {e}", file=sys.stderr)
        return 1
    try:
        lines = summary(m)
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        print(f"soliton inspect: {args.bundle}: its manifest is not a bundle manifest ({type(e).__name__}: {e}); "
              "soliton verify names what is wrong with it", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


def summary(m):
    """A bundle manifest's summary, as lines; KeyError, TypeError, AttributeError or ValueError for a manifest that
    is not shaped as one."""
    lines = [f"{m['model']['source']} ({m['model']['family']}, revision {m['model']['revision']}): {m['status']}, "
             f"{m['fidelity']['mode']}, {m['backend']['kind']} for macOS {m['backend']['min_os'].get('macOS')}"]
    f = m["footprint"]
    lines.append(f"footprint: weights {f['weights_bytes'] / 1e9:.2f} GB, host {f['host_bytes'] / 1e9:.2f} GB, states "
                 f"{f['fixed_state_bytes'] / 1e6:.1f} MB fixed + {f['state_bytes_per_token']} B per token")
    for c in m["components"]:
        loads = {}
        for fn in c["functions"]:
            loads.setdefault(fn["load"], []).append(fn)
        device, named = DEVICES[c["compute_policy"]]
        wholly = sum(fn["planned_residency"] == {device: 1.0} for fn in c["functions"])
        counts = ", ".join(f"{len(v)} {k}" for k, v in loads.items())
        lines.append(f"component {c['name']}: {len(c['functions'])} functions ({counts}; {wholly} planned wholly on "
                     f"the {named})")
        for s in c["states"]:
            lines.append(f"  state {s['kind']}: layers {s['layers']}, {s['shape_per_layer']} {s['dtype']}")
        for name, steps in c["step_programs"].items():
            ops = {}
            for step in steps:
                ops[step["op"]] = ops.get(step["op"], 0) + 1
            lines.append(f"  step program {name}: {len(steps)} steps "
                         f"({', '.join(f'{k} × {v}' for k, v in ops.items())})")
    lines.append(f"content hash {m['content_hash']}")
    return lines


def add_verify(subparsers):
    p = subparsers.add_parser("verify", help="check a bundle: its manifest against the schema, its content hash and "
                                             "the paths it names")
    p.add_argument("bundle", type=pathlib.Path, help="a bundle directory (….soliton)")
    p.set_defaults(handler=verify)


def bundle_schema():
    """The bundle manifest's schema file, from $SOLITON_SCHEMAS, else schemas/ of this working copy, as the harness
    finds its schemas. FileNotFoundError that says so when it is not there: the package holds no copy, so an install
    that is not editable finds none beside itself."""
    configured = os.environ.get("SOLITON_SCHEMAS")
    directory = pathlib.Path(configured) if configured else pathlib.Path(__file__).resolve().parents[3] / "schemas"
    path = directory / "soliton-bundle.v1.schema.json"
    if not path.is_file():
        raise FileNotFoundError(f"no bundle schema at {path}: Soliton reads its schemas from $SOLITON_SCHEMAS, else "
                                "from schemas/ of the working copy it is installed from (an editable install, as "
                                "`make env` makes)")
    return path


def verify(args):
    """`soliton verify`: every problem of the manifest against its schema, then of the bundle on disk (its content
    hash, symbolic links, the paths the manifest names); status 1 with any. A manifest too malformed for the second
    half still gets the first half's problems printed."""
    import jsonschema

    from soliton import bundle

    try:
        schema = bundle_schema()
        manifest = json.loads((args.bundle / "manifest.json").read_text())
        problems = [f"manifest: {e.message} (at /{'/'.join(map(str, e.absolute_path))})" for e in
                    jsonschema.Draft202012Validator(json.loads(schema.read_text())).iter_errors(manifest)]
    except (OSError, ValueError) as e:
        print(f"soliton verify: {e}", file=sys.stderr)
        return 1
    try:
        problems += bundle.verify(args.bundle)
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as e:
        problems.append(f"the bundle could not be checked further ({type(e).__name__}: {e})")
    for problem in problems:
        print(f"soliton verify: {problem}", file=sys.stderr)
    if not problems:
        print(f"{args.bundle}: the manifest matches its schema and every path it names exists; the content hash "
              f"matches ({manifest['content_hash']})")
    return 1 if problems else 0


def capacities(text):
    """T[,T…] as the sorted, distinct KV capacities it names."""
    try:
        values = sorted({int(t) for t in text.split(",")})
    except ValueError:
        values = []
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a comma-separated list of positive KV capacities")
    return values


def add_convert(subparsers):
    p = subparsers.add_parser("convert", help="convert a checkpoint into a bundle, every stage in turn: author, trace, "
                                              "lower, every function's planned residency (soliton placement "
                                              "--plan-all, in a process of its own), package and verify")
    p.add_argument("checkpoint", help="a checkpoint directory, or a Hugging Face repo id (repo or repo@revision) in "
                                      "the local cache")
    p.add_argument("-o", "--out", type=pathlib.Path, required=True, help="the bundle directory to write (….soliton)")
    p.add_argument("-w", "--work", type=pathlib.Path,
                   help="the conversion's workspace directory (default: work/<the bundle's name>, which each stage "
                        "rewrites)")
    p.add_argument("--component", type=component, action="append", metavar="NAME=CHECKPOINT",
                   help="also convert component NAME from a checkpoint of its own, as soliton author takes it "
                        "(repeatable)")
    verify_rows_option(p)
    p.add_argument("--buckets", type=capacities, metavar="T[,T…]",
                   help="the KV capacities to trace each entry point that has one at (default: the spec's)")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="the device MLX traces on")
    lower_options(p)
    p.add_argument("--allow-degraded", action="store_true",
                   help="write the bundle even when it is degraded (a function off the Neural Engine), with the "
                        "reasons in its manifest")
    p.set_defaults(handler=convert)


COMPILER = "soliton.cli"            # python -m soliton.cli <command> …: the compiler's own commands (__main__.py)
HARNESS = "soliton_harness.cli"     # python -m soliton_harness.cli <command> …: the `soliton` command itself


def spawn(module, *argv, footprint=None):
    """`python -P -m <module> <argv>` on this interpreter, in a process of its own started by posix_spawn (this
    process is never forked), with this process's environment and output: (its exit status, negative for a signal,
    and its maximum resident set size in bytes). -P keeps the working directory off the child's import path. With
    `footprint` (a path; the compiler's commands only), the child writes its peak footprint there as it exits
    (__main__.py's --peak-footprint)."""
    print(end="", flush=True)
    sys.stderr.flush()
    lead = ["--peak-footprint", str(footprint)] if footprint is not None else []
    pid = os.posix_spawn(sys.executable, [sys.executable, "-P", "-m", module, *lead, *map(str, argv)], os.environ)
    _, status, usage = os.wait4(pid, 0)
    return os.waitstatus_to_exitcode(status), usage.ru_maxrss


def peak_footprint(path):
    """The peak footprint in bytes that a stage wrote to `path` as it exited, or None."""
    try:
        return json.loads(pathlib.Path(path).read_text())["peak_footprint_bytes"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def convert_problem(args):
    """What stops a conversion before any stage runs, or None: the lowering's options, the bundle's path (a .soliton
    path, a bundle if it exists, as packaging requires), a calibration file that is not one, or a planner that cannot
    run here (`soliton placement --ready`, the harness's)."""
    from soliton import bundle

    if problem := lower_problem(args):
        return problem
    try:
        bundle.destination(args.out)
        if args.calibration is not None:
            calibration(args.calibration)
    except (OSError, ValueError) as e:
        return str(e)
    status, _ = spawn(HARNESS, "placement", "--ready")
    if status:
        return (f"the harness's planner cannot run here (soliton placement --ready exited with status {status}), and "
                "every function's planned residency comes from it")
    return None


def convert(args):
    """`soliton convert`: author, trace, lower, plan, package, verify and inspect on one workspace, each stage the
    command line its own command takes, run in a process of its own (so that each frees its memory, as the staged
    commands do), the plan the harness's `soliton placement --plan-all`. Everything that can be checked before the
    first stage is (convert_problem). Each stage's time is printed, with its peak footprint (a compiler stage reads
    its own as it exits) and its maximum resident set. The first stage that fails stops the conversion, with status
    1 (128 + n for a stage stopped by signal n), and the commands that would finish it are printed. Every stage
    writes its output anew: there is no stage cache."""
    import shlex
    import tempfile
    import time

    if problem := convert_problem(args):
        print(f"soliton convert: {problem}", file=sys.stderr)
        return 2
    work = args.work if args.work is not None else pathlib.Path("work") / args.out.stem
    ref, residency = str(args.checkpoint), work / "residency.json"
    lowering = ["--mode", args.mode, "--head-shards", args.head_shards, "--periods", args.periods,
                *(a for w in dict.fromkeys(args.int8 or ()) for a in ("--int8", w)),
                *(("--encoder-bits", args.encoder_bits) if args.encoder_bits is not None else ()),
                *(("--calibration", args.calibration) if args.calibration is not None else ()),
                *(("--join-caches",) if args.join_caches else ()),
                *(("--verify-states",) if args.verify_states else ()),
                "--decay", args.decay]
    steps = [("author", COMPILER, "author", ref, "-w", work,
              *(a for name, target in args.component or [] for a in ("--component", f"{name}={target}")),
              *(("--verify-rows", args.verify_rows) if args.verify_rows is not None else ())),
             ("trace", COMPILER, "trace", ref, "-w", work, "--device", args.device,
              *(("--buckets", ",".join(map(str, args.buckets))) if args.buckets is not None else ())),
             ("lower", COMPILER, "lower", work, *lowering, "--checkpoint", ref),
             ("plan", HARNESS, "placement", "--plan-all", work / "lowered" / "coreml", "--out", residency),
             ("package", COMPILER, "package", work, "-o", args.out, "--residency", residency, "--checkpoint", ref,
              *(("--allow-degraded",) if args.allow_degraded else ())),
             ("verify", COMPILER, "verify", args.out), ("inspect", COMPILER, "inspect", args.out)]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, module, *argv) in enumerate(steps):
            print(f"soliton convert: {name}: soliton {shlex.join(map(str, argv))}", flush=True)
            report = pathlib.Path(tmp) / f"{name}.json" if module == COMPILER else None
            started = time.perf_counter()
            status, rss = spawn(module, *argv, footprint=report)
            peak = peak_footprint(report) if report is not None else None
            print(f"soliton convert: {name} exited with status {status} after {time.perf_counter() - started:.0f} s, "
                  + (f"its peak footprint {peak / 1e9:.2f} GB, " if peak is not None else "")
                  + f"its maximum resident set {rss / 1e9:.2f} GB", flush=True)
            if status:
                rest = "\n".join(f"  soliton {shlex.join(map(str, a))}" for _, _, *a in steps[i:])
                print(f"soliton convert: stopped at {name}; these commands would finish the conversion:\n{rest}",
                      file=sys.stderr)
                return 128 - status if status < 0 else 1
    return 0


def add_run(subparsers):
    p = subparsers.add_parser("run", help="generate text from a bundle with the prototype runtime (its step programs "
                                          "on Core ML)")
    p.add_argument("bundle", type=pathlib.Path, help="a bundle directory (….soliton)")
    p.add_argument("--prompt", required=True, help="the prompt")
    p.add_argument("--chat", action="store_true", help="wrap the prompt in the bundle's chat template")
    p.add_argument("--max-tokens", type=int, default=32, help="tokens to generate at most (default 32)")
    p.add_argument("--units", choices=["cpu_and_ne", "cpu_only"], default="cpu_and_ne",
                   help="Core ML compute units (default cpu_and_ne)")
    p.add_argument("--sample", action="store_true",
                   help="sample with the bundle's defaults (seed 0) instead of greedy decoding")
    p.set_defaults(handler=run_bundle)


def run_bundle(args):
    import time

    from mlx_lm.tokenizer_utils import load as load_tokenizer

    from soliton_runtime import prototype
    from soliton_runtime.bundle import Bundle, BundleError

    if args.max_tokens < 1 or not args.prompt:
        print("soliton run: --max-tokens takes a positive number and --prompt a non-empty prompt", file=sys.stderr)
        return 2
    try:
        bundle = Bundle(args.bundle)                    # refused before anything loads
        if not (args.bundle / "tokenizer").is_dir():
            raise BundleError(f"{args.bundle}: no tokenizer/")
        tokenizer = load_tokenizer(args.bundle / "tokenizer", {"local_files_only": True},    # stops as mlx-lm's load
                                   eos_token_ids=bundle.manifest.get("eos_token_ids"))
        if "eos_token_ids" not in bundle.manifest:
            print(f"soliton run: {args.bundle} was packaged before bundles recorded the checkpoint's end-of-text ids, "
                  "so it stops only at the tokenizer's end token; package it again to stop as mlx-lm does",
                  file=sys.stderr)
        prompt = list(tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                                                    add_generation_prompt=True)
                      if args.chat else tokenizer.encode(args.prompt))
        kv = next((s for s in bundle.component()["states"] if s["kind"] == "kv"), None)
        if not prompt or kv and len(prompt) > max(kv["buckets"]):
            raise BundleError(f"the prompt is {len(prompt)} tokens; the bundle takes 1 to "
                              f"{max(kv['buckets']) if kv else 'any number'}")
        started = time.time()
        runtime = prototype.Runtime(args.bundle, args.units)
        defaults = runtime.bundle.manifest.get("sampling_defaults", {})
        session = prototype.Session(runtime, sampler=prototype.sampler(**defaults) if args.sample else
                                    prototype.greedy)
        loaded = time.time()
        session.prefill(prompt[:-1])
        prefilled = time.time()
        session.prepare(f"decode_t{session.capacity}")
        ready = time.time()
        tokens, token, steps, end = [], prompt[-1], 0, "the token limit"
        while len(tokens) < args.max_tokens:
            if session.capacity is not None and session.position >= session.capacity:
                end = f"the KV capacity ({session.capacity} positions)"
                break
            _, token = session.decode(token)
            steps += 1
            if token in tokenizer.eos_token_ids:
                end = "the end of text"
                break
            tokens.append(token)
        done = time.time()
    except (OSError, ValueError, LookupError, RuntimeError) as e:   # Core ML's own errors are RuntimeErrors
        print(f"soliton run: {e}", file=sys.stderr)
        return 1
    print(tokenizer.decode(tokens))
    print(f"[{len(prompt)} prompt tokens, {len(tokens)} generated, ending at {end}; open {loaded - started:.1f} s, "
          f"prefill {prefilled - loaded:.1f} s, decode functions loaded in {ready - prefilled:.1f} s, decode "
          f"{(done - ready) / max(steps, 1):.2f} s per step on {args.units}; diagnostic times]", file=sys.stderr)
    return 0


def add_models(subparsers):
    p = subparsers.add_parser("models", help="list the model packages and what each supports")
    p.set_defaults(handler=list_models)


def list_models(args):
    from soliton import authoring, models  # noqa: F401

    for f in authoring.families():
        print(f"{f.name}: model_type {', '.join(f.model_types)}; MLX definition {f.mlx_module}; "
              f"{len(f.overrides)} overrides, {len(f.markers)} markers, {len(f.all_guards())} guards")
        for name, extra in sorted(f.components.items()):
            print(f"  component {name}, from a checkpoint of its own (soliton author --component {name}=…): "
                  f"{len(extra.all_guards({}))} guards")
        for checkpoint, entries, modes, status in f.support:
            print(f"  {checkpoint}: {entries}; {modes}; {status}")
    return 0


COMMANDS = (add_author, add_trace, add_lower, add_package, add_convert, add_inspect, add_verify, add_run, add_models)
